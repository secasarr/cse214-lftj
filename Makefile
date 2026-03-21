.PHONY: install test bench bench-quick plots report final-report slide-figures format lint precommit clean all

all: install test bench plots final-report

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

final-report:
	cd report && pdflatex -interaction=nonstopmode final_report.tex && \
	pdflatex -interaction=nonstopmode final_report.tex

slide-figures:
	cd slides/figures && \
	for f in *.tex; do pdflatex -interaction=nonstopmode "$$f"; done && \
	rm -f *.aux *.log *.out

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
	rm -f results/*.png
	rm -f report/*.aux report/*.log report/*.out report/*.synctex.gz report/*.fls report/*.fdb_latexmk
	rm -f slides/figures/*.aux slides/figures/*.log slides/figures/*.out
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
