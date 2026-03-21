# Contributions

## Sergio Casarrubias - Algorithms & Engine

**Ownership:** LFTJ core, trie iterators, query model, variable ordering, test suite.

- `src/lftj.py`: generic recursive LFTJ with leapfrog intersection.
- `src/trie_iterator.py`: flat-array trie iterator with binary-search open/seek and
  operation counting.
- `src/query.py`: atom/variable representation, ordering validation, query constructors.
- `src/ordering.py`: three ordering heuristics (min-width, min-degree, max-selectivity)
  plus micro-benchmark selector.
- `tests/test_correctness.py`: 35 tests across all query patterns, dataset families,
  ordering variants, and edge cases.

## Caden Roberts - Experiments & Systems

**Ownership:** storage layer, binary baseline, dataset generators, benchmark pipeline, plots, metrics.

- `src/storage.py`: sorted-column-permutation cache for trie-compatible indexing.
- `src/baseline_binary_join.py`: configurable left-deep hash-join with greedy
  join-order heuristic.
- `src/datasets.py`: five dataset families (random, structured, adversary, power-law,
  order-sensitive).
- `scripts/run_bench.py`: benchmark orchestration with multi-seed support,
  deterministic seed derivation, CSV + metadata output.
- `scripts/make_plots.py`: publication-quality plots including error-bar figures.
- `src/metrics.py`: extended metrics schema with seed tracking and pandas aggregation.
- Reproducibility packaging: Makefile, requirements.txt, README, this file.

## Shared

- **Report writing** (`report/final_report.tex`): jointly authored.
- **Experimental design**: query selection, dataset family design, parameter ranges,
  and ablation study design decided together.
- **Presentation**: jointly prepared and presented.

## Worklog

| Date (approx.) | Who    | Work |
|-----------------|--------|------|
| Feb 1-7        | Sergio | Initial LFTJ engine, trie iterator, query model |
| Feb 1-7        | Caden  | Relation storage, binary hash-join baseline |
| Feb 8-14       | Sergio | Variable ordering heuristics (min-width, min-degree, max-selectivity) |
| Feb 8-14       | Caden  | Random + structured dataset generators, first benchmark script |
| Feb 15-21      | Sergio | Micro-benchmark ordering selector, candidate enumeration |
| Feb 15-21      | Caden  | Adversary + power-law + order-sensitive dataset families |
| Feb 22-28      | Both   | Full benchmark pipeline (792 configs), initial 11 plots |
| Feb 22-28      | Sergio | 35-test pytest suite covering all queries and families |
| Mar 1          | Both   | Multi-seed benchmarking, aggregated statistics, error-bar plots |
| Mar 1          | Both   | Report polish, ablation table, formatting/linting toolchain |
| Mar 2-15       | Both   | Full benchmark run (3 seeds, n up to 22), final report preparation |
| Mar 15-18      | Both   | Presentation slides, reproducibility fixes, final report revisions |
