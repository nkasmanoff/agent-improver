#!/usr/bin/env python3
"""Manufacture replay tasks from Cursor transcripts and repo git history.

Two task types are emitted to tasks.jsonl:

  knowledge — a real query you once asked Cursor, paired with the stronger
              model's final answer as a grading reference. Replayed against
              the repo (optionally time-traveled to the chat-era commit).

  code      — synthesized from git history: check out a commit's PARENT,
              prompt with the commit message, verify the attempt against the
              real changed files. Unlimited, automatically verifiable supply.

Usage:
    python collect/make_tasks.py --cursor raw/cursor --out tasks.jsonl \
        [--max-commits-per-repo 20] [--max-knowledge-per-repo 20]
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

CODE_VERBS = re.compile(
    r"\b(add|fix|implement|refactor|create|update|write|build|remove|delete"
    r"|rename|migrate|optimi[sz]e|install|configure|set ?up|make it|change)\b",
    re.IGNORECASE,
)

USER_QUERY_RE = re.compile(r"<user_query>\s*(.*?)\s*</user_query>", re.DOTALL)


# ------------------------------------------------------------- repo resolve


@functools.lru_cache(maxsize=None)
def resolve_project_path(project: str) -> Path | None:
    """Cursor project folders encode the path with '-' for '/'. Directory
    names may themselves contain dashes, so resolve by DFS over split points."""
    segments = project.split("-")

    def dfs(base: Path, idx: int) -> Path | None:
        if idx == len(segments):
            return base
        # greedily try the longest joined component first
        for end in range(len(segments), idx, -1):
            candidate = base / "-".join(segments[idx:end])
            if candidate.is_dir():
                found = dfs(candidate, end)
                if found is not None:
                    return found
        return None

    return dfs(Path("/"), 0)


def is_git_repo(path: Path) -> bool:
    return (path / ".git").exists()


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, timeout=60,
    )
    return out.stdout.strip()


# ------------------------------------------------------------- transcripts


def conversation_turns(path: Path) -> list[dict]:
    """Extract (user query -> final assistant answer) pairs for every human
    turn in a transcript. Each turn's reference is the LAST assistant text
    before the next user query, i.e. the turn's final answer."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    turns: list[dict] = []
    current: dict | None = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        role = obj.get("role")
        texts = [
            p.get("text", "") for p in
            ((obj.get("message") or {}).get("content") or [])
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        text = "\n".join(t for t in texts if t.strip())
        if not text.strip():
            continue
        if role == "user":
            m = USER_QUERY_RE.search(text)
            if m:
                query = m.group(1).strip()
            elif not turns and current is None:
                query = text.strip()  # first message may lack the tag
            else:
                continue  # injected context / reminders, not a human turn
            if current and current.get("reference"):
                turns.append(current)
            current = {"prompt": query, "reference": None}
        elif role == "assistant" and current is not None:
            current["reference"] = text.strip()
    if current and current.get("reference"):
        turns.append(current)
    return turns


MAX_TURNS_PER_TASK = 4


def knowledge_tasks(cursor_dir: Path, per_repo_cap: int) -> list[dict]:
    tasks: list[dict] = []
    per_repo: dict[str, int] = {}
    for project_dir in sorted(p for p in cursor_dir.iterdir() if p.is_dir()):
        repo = resolve_project_path(project_dir.name)
        if repo is None or not is_git_repo(repo):
            continue
        for jsonl in sorted(project_dir.rglob("*.jsonl")):
            if "subagents" in jsonl.parts:
                continue
            if per_repo.get(str(repo), 0) >= per_repo_cap:
                break
            # keep turns in order (replay needs the full conversation), but
            # require at least one substantive reference to grade against
            turns = conversation_turns(jsonl)[:MAX_TURNS_PER_TASK]
            if not turns or not any(len(t["reference"]) >= 200 for t in turns):
                continue
            query = turns[0]["prompt"]
            if CODE_VERBS.search(query[:200]):
                continue  # edit-style asks are covered by code tasks
            chat_date = datetime.fromtimestamp(
                jsonl.stat().st_mtime, tz=timezone.utc
            ).isoformat()
            tid = hashlib.sha256(f"k:{repo}:{query}".encode()).hexdigest()[:12]
            tasks.append({
                "id": tid,
                "type": "knowledge",
                "repo": str(repo),
                "prompt": query,
                "reference": turns[0]["reference"],
                "turns": turns,
                "chat_date": chat_date,
            })
            per_repo[str(repo)] = per_repo.get(str(repo), 0) + 1
    return tasks


# ------------------------------------------------------------- git commits


def code_tasks(repos: list[Path], per_repo_cap: int) -> list[dict]:
    tasks: list[dict] = []
    for repo in repos:
        log = git(repo, "log", "--no-merges", "--pretty=%H\x01%s\x01%b\x02",
                  "-n", "200")
        count = 0
        for entry in log.split("\x02"):
            if count >= per_repo_cap:
                break
            entry = entry.strip()
            if not entry:
                continue
            parts = entry.split("\x01")
            if len(parts) < 2:
                continue
            sha, subject = parts[0], parts[1]
            body = parts[2] if len(parts) > 2 else ""
            message = (subject + "\n" + body).strip()
            if len(subject) < 20 or subject.lower().startswith(
                    ("wip", "merge", "bump", "typo", "fmt", "lint")):
                continue
            # numstat gives untruncated paths (--stat abbreviates long ones
            # to ".../suffix", which silently broke replay grading)
            numstat = git(repo, "show", "--numstat", "--format=", sha)
            files, insertions = [], 0
            for l in numstat.splitlines():
                parts = l.split("\t")
                if len(parts) != 3:
                    continue
                added, _, path = parts
                insertions += int(added) if added.isdigit() else 0
                # renames: "dir/{old.py => new.py}" or "old.py => new.py"
                m = re.match(r"^(.*)\{(.*) => (.*)\}(.*)$", path)
                if m:
                    path = f"{m.group(1)}{m.group(3)}{m.group(4)}"
                elif " => " in path:
                    path = path.split(" => ")[1]
                files.append(path)
            if not (1 <= len(files) <= 10 and 5 <= insertions <= 500):
                continue
            parent = git(repo, "rev-parse", f"{sha}^")
            if not parent:
                continue
            tid = hashlib.sha256(f"c:{repo}:{sha}".encode()).hexdigest()[:12]
            tasks.append({
                "id": tid,
                "type": "code",
                "repo": str(repo),
                "commit": sha,
                "parent": parent,
                "prompt": (
                    "Implement the following change in this repository:\n\n"
                    + message
                ),
                "changed_files": files,
            })
            count += 1
    return tasks


# ------------------------------------------------------------- main


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    base = Path(__file__).resolve().parent.parent
    p.add_argument("--cursor", type=Path, default=base / "raw" / "cursor")
    p.add_argument("--out", type=Path, default=base / "tasks.jsonl")
    p.add_argument("--max-commits-per-repo", type=int, default=20)
    p.add_argument("--max-knowledge-per-repo", type=int, default=20)
    p.add_argument("--extra-repos", type=Path, nargs="*", default=[],
                   help="additional git repos to mine for code tasks")
    args = p.parse_args()

    ktasks = knowledge_tasks(args.cursor, args.max_knowledge_per_repo) \
        if args.cursor.is_dir() else []

    repos: dict[str, Path] = {}
    for t in ktasks:
        repos[t["repo"]] = Path(t["repo"])
    if args.cursor.is_dir():
        # also mine repos whose transcripts were all code-style asks
        for project_dir in sorted(p for p in args.cursor.iterdir() if p.is_dir()):
            r = resolve_project_path(project_dir.name)
            if r and is_git_repo(r):
                repos[str(r)] = r
    for r in args.extra_repos:
        r = r.expanduser().resolve()
        if is_git_repo(r):
            repos[str(r)] = r

    ctasks = code_tasks(list(repos.values()), args.max_commits_per_repo)

    tasks = ktasks + ctasks
    with args.out.open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    by_repo: dict[str, int] = {}
    for t in tasks:
        by_repo[Path(t["repo"]).name] = by_repo.get(Path(t["repo"]).name, 0) + 1
    print(f"wrote {len(tasks)} tasks ({len(ktasks)} knowledge, "
          f"{len(ctasks)} code) across {len(repos)} repos -> {args.out}")
    for repo, n in sorted(by_repo.items(), key=lambda kv: -kv[1]):
        print(f"  {repo}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
