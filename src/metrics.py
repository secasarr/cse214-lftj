"""Timing, peak intermediate size, and iterator-operation counters.

Provides a context manager for timing and a dataclass for collecting all
metrics from a single benchmark run.  Also includes helpers for aggregating
raw results across multiple seeds into summary statistics.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class RunMetrics:
    """Metrics collected from one join execution."""

    query_name: str = ""
    method: str = ""
    dataset: str = ""
    domain: int = 0
    num_tuples_per_rel: int = 0
    var_order: str = ""
    runtime_s: float = 0.0
    result_size: int = 0
    peak_intermediate: int = 0
    total_intermediate: int = 0
    seed: int = 0
    op_counts: dict[str, int] = field(default_factory=dict)

    _CSV_COLUMNS: list[str] = field(
        default=None,
        init=False,
        repr=False,
    )

    @staticmethod
    def csv_header() -> str:
        return (
            "query,method,dataset,domain,tuples_per_rel,var_order,"
            "runtime_s,result_size,peak_intermediate,total_intermediate,"
            "seed,opens,ups,keys,nexts,seeks,at_ends"
        )

    def csv_row(self) -> str:
        oc = self.op_counts
        return (
            f"{self.query_name},{self.method},{self.dataset},"
            f"{self.domain},{self.num_tuples_per_rel},{self.var_order},"
            f"{self.runtime_s:.6f},{self.result_size},"
            f"{self.peak_intermediate},{self.total_intermediate},"
            f"{self.seed},"
            f"{oc.get('open', 0)},{oc.get('up', 0)},{oc.get('key', 0)},"
            f"{oc.get('next', 0)},{oc.get('seek', 0)},{oc.get('at_end', 0)}"
        )

    @property
    def config_key(self) -> str:
        """All columns that identify a configuration (excluding seed)."""
        return f"{self.query_name}|{self.method}|{self.dataset}|{self.domain}|{self.num_tuples_per_rel}|{self.var_order}"


def aggregate_results(raw_csv_path: str, agg_csv_path: str) -> None:
    """Read raw benchmark CSV, group by config, and write aggregated stats.

    For each numeric metric we compute: median, mean, stdev, p25, p75.
    Requires pandas (imported lazily so the core engine stays lightweight).
    """
    import pandas as pd

    df = pd.read_csv(raw_csv_path)
    df["var_order"] = df["var_order"].fillna("")

    group_cols = [
        "query",
        "method",
        "dataset",
        "domain",
        "tuples_per_rel",
        "var_order",
    ]
    numeric_cols = [
        "runtime_s",
        "result_size",
        "peak_intermediate",
        "total_intermediate",
        "opens",
        "ups",
        "keys",
        "nexts",
        "seeks",
        "at_ends",
    ]

    agg_funcs = {
        col: [
            "median",
            "mean",
            "std",
            lambda x: x.quantile(0.25),
            lambda x: x.quantile(0.75),
        ]
        for col in numeric_cols
    }

    grouped = df.groupby(group_cols, sort=False).agg(agg_funcs)
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]

    rename_map = {}
    for col in numeric_cols:
        rename_map[f"{col}_<lambda_0>"] = f"{col}_p25"
        rename_map[f"{col}_<lambda_1>"] = f"{col}_p75"
    grouped.rename(columns=rename_map, inplace=True)

    grouped = grouped.reset_index()

    # Fill NaN stdev (single-seed groups) with 0
    std_cols = [c for c in grouped.columns if c.endswith("_std")]
    grouped[std_cols] = grouped[std_cols].fillna(0.0)

    grouped.to_csv(agg_csv_path, index=False, float_format="%.6f")


@contextmanager
def timer():
    """Context manager that yields a mutable list ``[elapsed_seconds]``."""
    result = [0.0]
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        result[0] = time.perf_counter() - t0
