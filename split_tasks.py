#!/usr/bin/env python3
"""Carve a held-out test set from tasks.jsonl.

Assignment is hash-based per task id: deterministic given --seed and STABLE
across regenerations — adding new tasks later never moves an existing task
between splits (no train/test contamination as the pool grows). With enough
tasks the split is proportionally representative per type/repo in expectation;
check the printed breakdown.

The discipline this enforces: test tasks must NEVER be used to generate
training trajectories (frontier or local). Point replay.py at
tasks-train.jsonl for data generation and tasks-test.jsonl for evaluation.

Usage:
    python split_tasks.py [--tasks tasks.jsonl] [--test-frac 0.15]
        [--out-train tasks-train.jsonl] [--out-test tasks-test.jsonl]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def assign(task_id: str, seed: int, test_frac: float) -> str:
    h = hashlib.sha256(f"{seed}:{task_id}".encode()).digest()
    return "test" if int.from_bytes(h[:8], "big") / 2**64 < test_frac else "train"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    base = Path(__file__).resolve().parent
    p.add_argument("--tasks", type=Path, default=base / "tasks.jsonl")
    p.add_argument("--out-train", type=Path, default=base / "tasks-train.jsonl")
    p.add_argument("--out-test", type=Path, default=base / "tasks-test.jsonl")
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tasks = [json.loads(l) for l in args.tasks.read_text().splitlines()
             if l.strip()]
    splits = {"train": [], "test": []}
    for t in tasks:
        splits[assign(t["id"], args.seed, args.test_frac)].append(t)

    for name, out in (("train", args.out_train), ("test", args.out_test)):
        with out.open("w", encoding="utf-8") as fh:
            for t in splits[name]:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    for name in ("train", "test"):
        by = {}
        for t in splits[name]:
            by[t["type"]] = by.get(t["type"], 0) + 1
        print(f"{name}: {len(splits[name])} tasks {by}")
    print(f"-> {args.out_train.name}, {args.out_test.name}")
    print("Generate training data ONLY from the train split:")
    print("  python collect/replay.py --tasks tasks-train.jsonl --model frontier/...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
