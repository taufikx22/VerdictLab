.PHONY: install test generate run demo experiments gate serve report lint clean

install:
	python -m pip install -e ".[dev]"

generate:
	python -m verdictlab generate

run:
	python scripts/run_all.py

demo:
	python scripts/demo.py

experiments:
	python experiments/position_bias/run.py
	python experiments/style_bias/run.py
	python experiments/calibration/run.py
	python experiments/multi_judge/run.py

gate:
	python scripts/ci_eval_gate.py --baseline artifacts/baseline_snapshot.json --candidate artifacts/drift_snapshot.json

serve:
	python -m verdictlab serve --host 127.0.0.1 --port 8000

report:
	python -m verdictlab report

test:
	pytest -v

lint:
	ruff check src tests scripts experiments

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ['artifacts/cache', '.pytest_cache', '.ruff_cache']]"
