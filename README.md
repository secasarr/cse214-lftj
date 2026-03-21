# Leapfrog Triejoin

Generic worst-case optimal join engine implementing Leapfrog Triejoin
(Veldhuizen 2014), with a binary hash-join baseline, variable ordering
optimizer, and comprehensive benchmarking across five dataset families.

## Quickstart

```bash
pip install -r requirements.txt

make test          # 43 pytest tests
make bench         # full benchmark (3 seeds) -> results/bench_raw.csv, bench_agg.csv
make bench-quick   # fast sanity check (1 seed, small sizes)
make plots         # figures -> results/plots/
make final-report  # LaTeX -> report/final_report.pdf
```

Formatting and linting:

```bash
make format        # auto-format with Black + Ruff --fix
make lint          # check without modifying
make precommit     # run pre-commit hooks on all files
```

## Full Reproduction

To reproduce the complete pipeline from scratch:

```bash
make clean         # remove all generated artifacts
make test          # verify correctness (43 tests)
make bench         # full benchmark with 3 seeds (~10-30 min)
make plots         # regenerate all 12 figures
make final-report  # compile final report PDF
```

## Results Files

| File | Description |
|------|-------------|
| `results/bench_raw.csv` | Every individual run, one row per (config, seed) |
| `results/bench_agg.csv` | Aggregated stats per config: median, mean, stdev, p25, p75 |
| `results/plots/` | All generated figures (PNG) |
| `results/metadata.json` | Run metadata: timestamp, seed count, elapsed time |

## Determinism and Seeds

Every benchmark configuration is run with `--seeds N` independent seeds
(default 3).  Each seed is derived deterministically:

```
seed = seed_base + stable_hash(config_string) + seed_index
```

where `stable_hash` is MD5-based and `config_string` encodes the query,
dataset family, and size parameters.  To change the number of seeds or
the base offset:

```bash
python scripts/run_bench.py --seeds 5 --seed_base 100
```

## Reproduce One Figure

To reproduce the runtime error-bar plot for the 4-cycle query on
adversary data:

```bash
make bench          # generates results/bench_raw.csv + bench_agg.csv
make plots          # generates results/plots/runtime_errorbars.png
open results/plots/runtime_errorbars.png
```

## Project Structure

```
src/
  query.py                 Query model: atoms, variables, orderings
  storage.py               Relation storage with sorted indexing
  trie_iterator.py         Trie iterator API (open/up/key/next/seek/at_end)
  lftj.py                  Generic Leapfrog Triejoin engine
  baseline_binary_join.py  Left-deep binary hash-join + greedy heuristic
  ordering.py              Variable ordering optimizer (3 heuristics + micro)
  datasets.py              5 dataset families
  metrics.py               Timing, metric collection, aggregation

tests/
  test_correctness.py      43 tests: queries, families, galloping seek, higher-arity

scripts/
  run_bench.py             Benchmark runner (multi-seed) -> CSV + metadata
  make_plots.py            Plot generator -> results/plots/

report/
  final_report.tex         LaTeX final report source
  intermediate_report.tex  LaTeX intermediate report (historical)

slides/
  (presentation slides)
```

## Supported Queries

All run through the same generic engine with no per-query special-casing:

| Query    | Atoms                           | Variables     |
|----------|---------------------------------|---------------|
| Triangle | R(a,b), S(b,c), T(a,c)         | (a, b, c)     |
| 4-cycle  | R(a,b), S(b,c), T(c,d), U(a,d) | (a, b, c, d)  |
| Chain    | R(a,b), S(b,c), T(c,d)         | (a, b, c, d)  |

## Dataset Families

| Family         | Purpose                                             |
|----------------|-----------------------------------------------------|
| Random         | Uniform baseline                                    |
| Structured     | Complete graph K_n, worst-case intermediate blowup  |
| Adversary      | Huge binary intermediate, modest LFTJ output        |
| Power-law      | Zipf-distributed degrees (social-graph mimic)       |
| Order-sensitive| Favours one binary join order over another           |

## Variable Ordering Strategies

- **min_width**: maximise early atom participation
- **min_degree**: place low-cardinality variables first
- **max_selectivity**: sample-based selectivity estimation
- **micro**: run LFTJ on a small subsample, pick fastest ordering

## Contributions

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the per-person worklog and ownership split.
