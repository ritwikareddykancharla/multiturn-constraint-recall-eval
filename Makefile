# Bedrock targets need AWS credentials with Bedrock access in us-west-2, for example
#   export AWS_PROFILE=<profile> AWS_REGION=us-west-2
.PHONY: setup data test lint bench-pilot bench report serve diagram

setup:            ## install the package and dev tools
	uv sync

data:             ## download LongMemEval-S (cleaned) and MultiChallenge, check SHA-256, rebuild the distractor pool
	uv run python bench/fetch_data.py

test:             ## unit and API tests (offline)
	uv run pytest -q

lint:
	uv run ruff check src tests bench doc
	uv run ruff format --check src tests bench

bench-pilot: data ## 5 scenarios x 3 cells x 1 repeat x 3 models on Bedrock (about $0.20), for the cost estimate
	uv run python bench/run_bench.py --design pilot --repeats 0 --scenarios 5 --out bench/raw/pilot_probes.jsonl

bench: data       ## main run, tool-choice ablation, MultiChallenge, awareness judge, then report
	uv run python bench/run_bench.py --design main --repeats 0 1 2 --scenarios 10 --cap 7.4
	uv run python bench/run_bench.py --design toolchoice --models us.anthropic.claude-haiku-5-5 \
	  --repeats 0 1 2 --scenarios 10 --tool-choice auto --out bench/raw/probes_autotool.jsonl --cap 9.5
	uv run python bench/make_label_sample.py   # then label bench/labels/to_label.jsonl (here: labelled by Claude, see README)
	uv run python bench/run_judge.py --model us.anthropic.claude-haiku-5-5
	uv run python bench/run_multichallenge.py respond
	uv run python bench/run_multichallenge.py judge
	uv run python bench/run_multichallenge.py sample   # then label it into bench/labels/multichallenge_labels.jsonl
	$(MAKE) report
	gzip -kf bench/raw/*.jsonl

report:           ## recompute results, README tables, viewer data and example traces from bench/raw/ (no model calls)
	uv run python bench/analyze.py
	uv run python bench/render_readme.py
	uv run python bench/build_ui_data.py
	uv run python bench/write_traces.py

serve:            ## results viewer and API on http://localhost:8000
	uv run uvicorn constraintrecall.api:app --port 8000

diagram:
	python3 doc/make_architecture.py
	node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg
