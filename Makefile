PYTHON ?= python3
UPSTREAM ?= http://127.0.0.1:8080
PROXY_PORT ?= 8765
CURSOR_TRACES ?= $(HOME)/Desktop/cursor-traces
LOCAL_MODEL ?= llamacpp/north-mini-code

.PHONY: collect pull-cursor split dataset eval eval-tasks clean help

help:
	@echo "make collect      - run the logging proxy (opencode -> :$(PROXY_PORT) -> $(UPSTREAM))"
	@echo "make pull-cursor  - sync Cursor agent transcripts into raw/cursor/"
	@echo "make split        - split tasks.jsonl into tasks-train/tasks-test (held-out eval)"
	@echo "make dataset      - build dataset/sft.jsonl (excludes test-task traces, 10% eval split)"
	@echo "make eval         - run the eval gate against the live server"
	@echo "make eval-tasks   - replay held-out tasks-test.jsonl on $(LOCAL_MODEL), report pass rate"
	@echo "make clean        - remove built dataset (raw traces are kept)"

collect:
	$(PYTHON) collect/proxy.py --port $(PROXY_PORT) --upstream $(UPSTREAM)

pull-cursor:
	$(PYTHON) collect/pull_cursor.py --collector $(CURSOR_TRACES)/collect_traces.py --dest raw/cursor

split:
	$(PYTHON) split_tasks.py

dataset:
	$(PYTHON) build_dataset.py --opencode raw/opencode --cursor raw/cursor \
		--out dataset/sft.jsonl --exclude-tasks tasks-test.jsonl --eval-frac 0.1

eval:
	$(PYTHON) eval/run_evals.py --base-url $(UPSTREAM)/v1

EVAL_RESULTS = raw/replay/results-eval-$(shell date +%Y%m%d-%H%M%S).jsonl
eval-tasks:
	$(PYTHON) collect/replay.py --tasks tasks-test.jsonl --model $(LOCAL_MODEL) \
		--no-synth --results $(EVAL_RESULTS)
	@$(PYTHON) -c "import json; \
		rs=[json.loads(l) for l in open('$(EVAL_RESULTS)')]; \
		p=sum(bool(r.get('passed')) for r in rs); \
		print(f'held-out pass rate: {p}/{len(rs)} -> $(EVAL_RESULTS)')"

clean:
	rm -f dataset/sft.jsonl
