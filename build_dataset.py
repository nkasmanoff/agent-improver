#!/usr/bin/env python3
"""Build an SFT dataset from collected traces.

Sources
-------
1. raw/opencode/*.json   — proxy request/response records. Each record's request
   contains the FULL conversation so far (system prompt, tool calls, tool
   results); the response is the assistant's next turn. We keep only the
   maximal trajectory per session (later requests are supersets of earlier
   ones) and append the final response.

2. raw/cursor/**/*.jsonl — Cursor agent transcripts. These contain only text
   turns (no system prompt, no tool calls), so they become text-only
   distillation samples teaching reasoning/explanation style.

Filters (the self-improvement gate)
-----------------------------------
- drop sessions whose final user turn looks like a correction/complaint
- drop trajectories with malformed tool calls (unparseable JSON arguments)
- drop tool-call loops (same call 3+ times in a row)
- drop samples over the token cap (chars/4 approximation)
- dedupe: exact and prefix duplicates collapse to the longest trajectory

Output
------
dataset/sft.jsonl, one record per line:
    {"messages": [...], "tools": [...]|null, "source": "opencode"|"cursor"}

Assistant messages may carry "reasoning_content" (mapped by the trainer onto
the chat template's thinking slot) and "tool_calls".

Sanitization (on by default)
----------------------------
Traces are captured while replaying tasks inside throwaway git worktrees
(``/var/folders/.../T/improver-replay-XXXX``) and the opencode harness bakes the
*teacher* model's name into the system prompt ("You are powered by the model
named anthropic/claude-sonnet-4.6 ..."). Training on those verbatim teaches the
model to think it lives in a temp dir and that it is the teacher. Before
writing, we rewrite the replay-worktree paths to a stable workspace root and
rewrite the model identity to the model we are actually training. Disable with
``--no-sanitize``.

Usage:
    python build_dataset.py --opencode raw/opencode --cursor raw/cursor \
        --out dataset/sft.jsonl [--max-tokens 32000] [--balance 0] \
        [--model-name local-model] [--workspace-path /workspace] \
        [--no-sanitize]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

CORRECTION_RE = re.compile(
    r"\b(no[,.!]|that'?s (wrong|not right|incorrect)|doesn'?t work|not what i"
    r"|undo|revert|stop|wtf|broken|you broke|still (wrong|broken|failing))\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------- helpers


def content_to_text(content: Any) -> str:
    """Flatten OpenAI/Cursor content (str or parts list) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(part.get("text", ""))
            elif isinstance(part, str):
                out.append(part)
        return "\n".join(out)
    return ""


def approx_tokens(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False)) // 4


def session_key(messages: list[dict]) -> str:
    """Identify a session by its system prompt + first user message."""
    parts = []
    for m in messages:
        if m.get("role") == "system":
            parts.append(content_to_text(m.get("content")))
            break
    for m in messages:
        if m.get("role") == "user":
            parts.append(content_to_text(m.get("content")))
            break
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


# ---------------------------------------------------------------- filters


def has_malformed_tool_calls(messages: list[dict]) -> bool:
    for m in messages:
        for tc in m.get("tool_calls") or []:
            args = (tc.get("function") or {}).get("arguments")
            if args is None:
                return True
            if isinstance(args, str):
                try:
                    json.loads(args)
                except json.JSONDecodeError:
                    return True
    return False


def has_tool_loop(messages: list[dict], threshold: int = 3) -> bool:
    prev, streak = None, 0
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            sig = (fn.get("name"), fn.get("arguments"))
            if sig == prev:
                streak += 1
                if streak >= threshold:
                    return True
            else:
                prev, streak = sig, 1
    return False


def ends_in_correction(messages: list[dict]) -> bool:
    for m in reversed(messages):
        if m.get("role") == "user":
            text = content_to_text(m.get("content"))
            return bool(CORRECTION_RE.search(text))
    return False


# ---------------------------------------------------------------- sanitize

# Replay worktrees are mkdtemp dirs named ``improver-replay-XXXX`` under the system
# temp dir; macOS reports them with and without the ``/private`` prefix.
WORKTREE_RE = re.compile(
    r"(?:/private)?/(?:var/folders/[^/\s\"']+/[^/\s\"']+/T|tmp)/"
    r"improver-replay-[A-Za-z0-9_]+"
)
# The bare worktree basename also leaks through directory listings / trees
# (e.g. a printed ``improver-replay-o7konbfz/`` tree root). Our mkdtemp prefix never
# appears in legitimate content, so any leftover occurrence is safe to rewrite.
WORKTREE_NAME_RE = re.compile(r"\bimprover-replay-[A-Za-z0-9_]+")

# The opencode harness identity line, e.g.
#   "You are powered by the model named anthropic/claude-sonnet-4.6. The exact
#    model ID is frontier/anthropic/claude-sonnet-4.6"
# (named) holds a dotted version string so we match up to ". The exact" rather
# than the first period.
POWERED_BY_RE = re.compile(
    r"You are powered by the model named (?P<named>.+?)\. "
    r"The exact model ID is (?P<id>\S+)"
)


def teacher_model_ids(messages: list[dict]) -> set[str]:
    """Model ids the teacher harness embedded in the system prompt."""
    ids: set[str] = set()
    for m in messages:
        c = m.get("content")
        if not isinstance(c, str):
            continue
        for mm in POWERED_BY_RE.finditer(c):
            ids.add(mm.group("named"))
            ids.add(mm.group("id"))
    return ids


def _rewrite_text(text: str, model_name: str, workspace: str,
                  teacher_ids: list[str]) -> str:
    text = WORKTREE_RE.sub(workspace, text)
    text = WORKTREE_NAME_RE.sub(workspace.rstrip("/").rsplit("/", 1)[-1], text)
    if model_name:
        text = POWERED_BY_RE.sub(
            f"You are powered by the model named {model_name}. "
            f"The exact model ID is {model_name}",
            text,
        )
        for tid in teacher_ids:
            text = text.replace(tid, model_name)
    return text


def _rewrite(obj: Any, model_name: str, workspace: str,
             teacher_ids: list[str]) -> Any:
    if isinstance(obj, str):
        return _rewrite_text(obj, model_name, workspace, teacher_ids)
    if isinstance(obj, list):
        return [_rewrite(x, model_name, workspace, teacher_ids) for x in obj]
    if isinstance(obj, dict):
        return {k: _rewrite(v, model_name, workspace, teacher_ids)
                for k, v in obj.items()}
    return obj


def sanitize(samples: list[dict], model_name: str,
             workspace: str) -> list[dict]:
    """Rewrite replay-worktree paths to a stable workspace root and the
    teacher's model identity to the model being trained. Teacher ids are
    detected per-sample (and replaced longest-first so substrings of a longer
    id don't get half-rewritten)."""
    n_paths = n_model = 0
    for s in samples:
        ids = sorted(teacher_model_ids(s["messages"]), key=len, reverse=True)
        if WORKTREE_NAME_RE.search(json.dumps(s["messages"], ensure_ascii=False)):
            n_paths += 1
        if ids:
            n_model += 1
        s["messages"] = _rewrite(s["messages"], model_name, workspace, ids)
        if s.get("tools"):
            s["tools"] = _rewrite(s["tools"], model_name, workspace, ids)
    print(f"  sanitize: rewrote worktree paths in {n_paths} samples, "
          f"model identity in {n_model} samples "
          f"(workspace={workspace!r}, model={model_name!r})")
    return samples


# ---------------------------------------------------------------- opencode


def normalize_message(m: dict) -> dict:
    """Keep only fields the trainer needs, flattening content to text."""
    out: dict[str, Any] = {"role": m.get("role")}
    text = content_to_text(m.get("content"))
    out["content"] = text
    if m.get("reasoning_content"):
        out["reasoning_content"] = m["reasoning_content"]
    if m.get("tool_calls"):
        out["tool_calls"] = m["tool_calls"]
    if m.get("tool_call_id"):
        out["tool_call_id"] = m["tool_call_id"]
    if m.get("name"):
        out["name"] = m["name"]
    return out


def load_opencode(raw_dir: Path,
                  exclude_ids: set[str] | None = None) -> list[dict]:
    """Reconstruct maximal trajectories from proxy records.

    Records annotated by replay.py carry {"replay": {"pass": bool, ...}}:
    failed replays are dropped, passed ones become source="replay".
    Records with upstream="openrouter" are frontier trajectories captured in
    the opencode harness -> source="frontier" (distillation gold).
    Records whose replay.task_id is in exclude_ids (held-out eval tasks) are
    dropped so the model never trains on its test set.
    """
    by_session: dict[str, dict] = {}
    n_records = n_replay_fail = n_holdout = 0
    for path in sorted(raw_dir.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        replay = rec.get("replay")
        if isinstance(replay, dict) and exclude_ids \
                and replay.get("task_id") in exclude_ids:
            n_holdout += 1
            continue
        if isinstance(replay, dict) and not replay.get("pass"):
            n_replay_fail += 1
            continue
        req = rec.get("request") or {}
        resp = rec.get("response") or {}
        messages = req.get("messages")
        message = resp.get("message")
        if not isinstance(messages, list) or not isinstance(message, dict):
            continue
        n_records += 1
        if rec.get("upstream") == "openrouter":
            source = "frontier"
        elif replay:
            source = "replay"
        else:
            source = "opencode"
        convo = [normalize_message(m) for m in messages if isinstance(m, dict)]
        convo.append(normalize_message(message))
        key = session_key(convo)
        prev = by_session.get(key)
        if prev is None or len(convo) > len(prev["messages"]):
            by_session[key] = {
                "messages": convo,
                "tools": req.get("tools") or None,
                "source": source,
                # internal: groups sibling samples (main agent + subagents of
                # one run) for leak-free eval splitting; stripped on write
                "_group": (replay or {}).get("task_id") or key,
            }
    print(f"  opencode: {n_records} records -> {len(by_session)} sessions "
          f"({n_replay_fail} failed-replay, {n_holdout} held-out records "
          f"dropped)")
    return list(by_session.values())


def load_distill(replay_dir: Path,
                 exclude_ids: set[str] | None = None) -> list[dict]:
    """Fallback distillation pairs written by replay.py for failed/ungradable
    knowledge tasks (query -> stronger model's reference answer)."""
    path = replay_dir / "distill.jsonl"
    if not path.is_file():
        return []
    samples, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if exclude_ids and rec.get("task_id") in exclude_ids:
            continue
        rec.pop("task_id", None)
        key = hashlib.sha256(
            json.dumps(rec.get("messages"), sort_keys=True).encode()
        ).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        rec.setdefault("tools", None)
        rec.setdefault("source", "cursor-distill")
        samples.append(rec)
    print(f"  distill: {len(samples)} reference pairs")
    return samples


# ---------------------------------------------------------------- cursor


USER_QUERY_RE = re.compile(r"<user_query>\s*(.*?)\s*</user_query>", re.DOTALL)


def load_cursor(raw_dir: Path, min_answer_chars: int = 200) -> list[dict]:
    """Cursor transcripts -> (query, final answer) distillation pairs per turn.

    Cursor transcripts contain no tool calls or system prompts; the assistant
    text between user turns is narration around tool use we can't see.
    Training on that narration teaches the model to claim work it never did,
    so we keep only the LAST assistant message of each user turn (the
    synthesis/answer) paired with the user query that produced it.
    """
    samples = []
    files = sorted(raw_dir.rglob("*.jsonl"))
    for path in files:
        if path.name == "index.jsonl" or "subagents" in path.parts:
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        query: str | None = None
        last_answer: str | None = None
        pairs: list[tuple[str, str]] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            role = obj.get("role")
            if role not in ("user", "assistant"):
                continue
            text = content_to_text((obj.get("message") or {}).get("content"))
            if not text.strip():
                continue
            if role == "user":
                if query and last_answer:
                    pairs.append((query, last_answer))
                m = USER_QUERY_RE.search(text)
                query = (m.group(1) if m else text).strip()
                last_answer = None
            else:
                last_answer = text.strip()
        if query and last_answer:
            pairs.append((query, last_answer))
        for q, a in pairs:
            if len(a) < min_answer_chars:
                continue
            samples.append({
                "messages": [{"role": "user", "content": q},
                             {"role": "assistant", "content": a}],
                "tools": None,
                "source": "cursor",
            })
    print(f"  cursor: {len(files)} transcripts -> {len(samples)} QA pairs")
    return samples


# ---------------------------------------------------------------- main


def apply_filters(samples: list[dict], max_tokens: int) -> list[dict]:
    kept, dropped = [], {"correction": 0, "malformed": 0, "loop": 0, "long": 0}
    for s in samples:
        msgs = s["messages"]
        if ends_in_correction(msgs):
            dropped["correction"] += 1
            continue
        if has_malformed_tool_calls(msgs):
            dropped["malformed"] += 1
            continue
        if has_tool_loop(msgs):
            dropped["loop"] += 1
            continue
        if approx_tokens(msgs) > max_tokens:
            dropped["long"] += 1
            continue
        kept.append(s)
    print(f"  filters: kept {len(kept)}, dropped {dropped}")
    return kept


def balance(samples: list[dict], max_ratio: float, seed: int = 0) -> list[dict]:
    """Downsample the larger source so larger/smaller <= max_ratio."""
    if max_ratio <= 0:
        return samples
    by_src: dict[str, list[dict]] = {}
    for s in samples:
        by_src.setdefault(s["source"], []).append(s)
    if len(by_src) < 2:
        return samples
    sizes = {k: len(v) for k, v in by_src.items()}
    small = min(sizes.values())
    cap = max(1, int(small * max_ratio))
    rng = random.Random(seed)
    out = []
    for src, group in by_src.items():
        if len(group) > cap:
            group = rng.sample(group, cap)
            print(f"  balance: {src} downsampled {sizes[src]} -> {cap}")
        out.extend(group)
    rng.shuffle(out)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    base = Path(__file__).resolve().parent
    p.add_argument("--opencode", type=Path, default=base / "raw" / "opencode")
    p.add_argument("--cursor", type=Path, default=base / "raw" / "cursor")
    p.add_argument("--out", type=Path, default=base / "dataset" / "sft.jsonl")
    p.add_argument("--max-tokens", type=int, default=64000,
                   help="approximate per-sample token cap (chars/4); keep "
                        "below train.py --max-seq-len")
    p.add_argument("--balance", type=float, default=0,
                   help="max larger:smaller source ratio (0 = disabled)")
    p.add_argument("--sources", default="",
                   help="comma-separated source whitelist (empty = all), "
                        "e.g. 'frontier' or 'frontier,replay'")
    p.add_argument("--exclude-tasks", type=Path, default=None,
                   help="tasks jsonl (e.g. tasks-test.jsonl) whose traces "
                        "must be excluded from training data")
    p.add_argument("--eval-frac", type=float, default=0.0,
                   help="fraction of samples (grouped by task) split into "
                        "<out>-eval.jsonl for training-time eval loss")
    p.add_argument("--model-name", default="local-model",
                   help="model identity written into system prompts in place "
                        "of the teacher's model id")
    p.add_argument("--workspace-path", default="/workspace",
                   help="path that replay-worktree temp dirs are rewritten to")
    p.add_argument("--no-sanitize", action="store_true",
                   help="keep raw temp paths and teacher model identity")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    exclude_ids: set[str] = set()
    if args.exclude_tasks and args.exclude_tasks.is_file():
        exclude_ids = {json.loads(l)["id"]
                       for l in args.exclude_tasks.read_text().splitlines()
                       if l.strip()}
        print(f"excluding traces from {len(exclude_ids)} held-out tasks "
              f"({args.exclude_tasks.name})")

    print("loading traces...")
    samples: list[dict] = []
    if args.opencode.is_dir():
        samples += load_opencode(args.opencode, exclude_ids)
    samples += load_distill(args.opencode.parent / "replay", exclude_ids)
    if args.cursor.is_dir():
        samples += load_cursor(args.cursor)
    if not samples:
        print("no samples found — run the proxy / pull-cursor first",
              file=sys.stderr)
        return 1

    if args.sources:
        allowed = {s.strip() for s in args.sources.split(",") if s.strip()}
        before = len(samples)
        samples = [s for s in samples if s["source"] in allowed]
        print(f"  sources: kept {len(samples)}/{before} ({sorted(allowed)})")

    samples = apply_filters(samples, args.max_tokens)
    samples = balance(samples, args.balance, args.seed)
    if not args.no_sanitize:
        samples = sanitize(samples, args.model_name, args.workspace_path)

    # group-aware eval split: sibling samples (same task) stay together.
    # Rank groups by hash and take the lowest ~eval_frac — unlike a raw
    # hash threshold this always yields a split, even with few groups.
    eval_samples: list[dict] = []
    if args.eval_frac > 0 and samples:
        def group_of(s: dict) -> str:
            return s.get("_group") or hashlib.sha256(
                json.dumps(s["messages"][:1], sort_keys=True).encode()
            ).hexdigest()
        def group_hash(g: str) -> int:
            return int.from_bytes(
                hashlib.sha256(f"{args.seed}:{g}".encode()).digest()[:8], "big")
        groups = sorted({group_of(s) for s in samples}, key=group_hash)
        n_eval = max(1, round(args.eval_frac * len(groups)))
        eval_groups = set(groups[:n_eval])
        eval_samples = [s for s in samples if group_of(s) in eval_groups]
        samples = [s for s in samples if group_of(s) not in eval_groups]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    eval_out = args.out.with_name(args.out.stem + "-eval.jsonl")
    for path, group in ((args.out, samples), (eval_out, eval_samples)):
        if path is eval_out and not eval_samples:
            continue
        with path.open("w", encoding="utf-8") as fh:
            for s in group:
                s = {k: v for k, v in s.items() if not k.startswith("_")}
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    by_src: dict[str, int] = {}
    for s in samples:
        by_src[s["source"]] = by_src.get(s["source"], 0) + 1
    total_tok = sum(approx_tokens(s["messages"]) for s in samples)
    print(f"wrote {len(samples)} samples ({by_src}) "
          f"~{total_tok/1e6:.2f}M tokens -> {args.out}")
    if eval_samples:
        print(f"wrote {len(eval_samples)} eval samples -> {eval_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
