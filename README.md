# Agent Improver Loop

A closed loop that makes a local code model better over time:

1. **Collect** — a logging proxy sits between opencode and llama-server, capturing every
   request/response pair (full conversations, tool calls, tool results). Cursor agent
   transcripts are pulled in as a second, text-only distillation source.
2. **Build** — `build_dataset.py` reconstructs trajectories, filters out failures and
   junk, and emits a chat-format SFT dataset.
3. **Train** — `train/train.py` runs Unsloth QLoRA (with a TRL+PEFT fallback) on a rented
   CUDA GPU (e.g. RunPod H100). See `train/README.md`.
4. **Deploy** — `deploy.sh` converts the merged checkpoint to a Q4_K_M GGUF with
   speedy-llama and swaps it into llama-server.
5. **Gate** — `eval/run_evals.py` scores tool-call validity, small end-to-end opencode
   tasks, and chat sanity. Only keep the new model if it doesn't regress.

```
opencode ──> proxy :8765 ──┬─> llama-server :8080      (local model)
                │          └─> openrouter.ai            (frontier, traced)
                │
                └──> raw/opencode/*.json ─┐
   cursor-traces ──> raw/cursor/ ─────────┤
                                          ▼
                                 build_dataset.py ──> dataset/sft.jsonl
                                          │  (upload)
                                          ▼
                              cloud GPU: train/train.py (QLoRA)
                                          │  (download merged ckpt)
                                          ▼
                           deploy.sh ──> models/improver-vN.gguf
                                          │
                                          ▼
                              eval/run_evals.py (keep or rollback)
```

## Quick start

```bash
# 1. Start the collection proxy (keep running while you work)
make collect

# Point opencode at it once: ~/.config/opencode/opencode.jsonc
#   "baseURL": "http://127.0.0.1:8765/v1"

# 2. Generate verifiable tasks, hold out a test set, and replay the TRAIN
#    split through opencode. tasks-test.jsonl is the model's benchmark —
#    never generate training data from it (make dataset enforces this).
python3 collect/make_tasks.py
make split            # -> tasks-train.jsonl + tasks-test.jsonl (stable split)
#
#    Frontier replay (recommended for round one) captures distillation-grade
#    trajectories in the exact opencode harness format; the proxy injects the
#    key, so start it with OPENROUTER_API_KEY exported.
python3 collect/replay.py --tasks tasks-train.jsonl --model frontier/anthropic/claude-sonnet-4.6
#    Local replay (on-policy rejection sampling, useful once the model improves):
python3 collect/replay.py --tasks tasks-train.jsonl --model llamacpp/local-code-model

# 3. Build the dataset (drops test-task traces, writes 10% eval-loss split)
make pull-cursor      # optional: refresh Cursor transcripts
make dataset          # -> dataset/sft.jsonl + dataset/sft-eval.jsonl

# 4. Train on a rented GPU (see train/README.md for pod setup)
#    rsync dataset/*.jsonl up, then:
#    python train.py --data sft.jsonl --eval-data sft-eval.jsonl --out outputs

# 5. Convert + deploy + evaluate
./deploy.sh /path/to/merged-checkpoint v2
make eval             # deployment gate: tool validity, mini-tasks, chat sanity
make eval-tasks       # benchmark: held-out task pass rate vs previous runs
```

## Data sources and what they teach

| Source | Contents | Teaches |
|---|---|---|
| `frontier` (proxy logs, openrouter upstream) | Frontier-model trajectories in the opencode harness: same system prompt, tools, tool results | Distillation gold — frontier behavior in the exact target format |
| `replay` (proxy logs, verified) | Local-model trajectories that passed task verification | On-policy reinforcement of what already works |
| `opencode` (proxy logs, organic use) | Everyday sessions through the proxy | Real usage distribution |
| `cursor` / `cursor-distill` | Text-only query -> final-answer pairs (no tool calls or system prompts available) | Reasoning style, explanation quality |

## Filtering (the "agent-improver" part)

`build_dataset.py` drops:

- sessions whose last user turn looks like a correction/complaint
- trajectories containing malformed tool calls (unparseable JSON arguments)
- tool-call loops (same call repeated 3+ times consecutively)
- samples over the token cap (default ~32K tokens, approximated)
- exact and prefix duplicates (only the longest trajectory per session is kept)

It also **sanitizes** every kept sample (disable with `--no-sanitize`):

- replay runs happen in throwaway git worktrees (`/var/folders/.../T/improver-replay-XXXX`),
  so those paths — and the bare worktree name that shows up in directory
  listings — are rewritten to a stable workspace root (`--workspace-path`,
  default `/workspace`)
- the opencode harness bakes the *teacher* model's id into the system prompt
  ("You are powered by the model named anthropic/claude-sonnet-4.6 ..."); that
  identity is rewritten to the model actually being trained (`--model-name`,
  default `local-model`)

## Versioning

Deployed models are written as `../models/improver-<version>.gguf` and the
server swap is reversible: re-run `deploy.sh --serve-only <old version>` to roll back.
