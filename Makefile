.PHONY: install test bench bench-quick plots report format lint precommit clean all

all: install test bench plots report

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/ -v

bench:
	python scripts/run_bench.py

bench-quick:
	python scripts/run_bench.py --quick

plots:
	python scripts/make_plots.py

report:
	cd report && pdflatex -interaction=nonstopmode intermediate_report.tex && \
	pdflatex -interaction=nonstopmode intermediate_report.tex

format:
	black src/ scripts/ tests/
	ruff check --fix src/ scripts/ tests/

lint:
	ruff check src/ scripts/ tests/
	black --check src/ scripts/ tests/

precommit:
	pre-commit run --all-files

clean:
	rm -f results/bench_raw.csv results/bench_agg.csv results/bench.csv
	rm -f results/metadata.json
	rm -rf results/plots
	rm -f report/*.aux report/*.log report/*.out report/*.synctex.gz
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
