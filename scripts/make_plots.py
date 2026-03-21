#!/usr/bin/env python3
"""Generate publication-quality plots from benchmark results.

Reads results/bench_agg.csv (aggregated across seeds) by default, falling
back to results/bench_raw.csv if the aggregated file is missing.

All plots are saved to results/plots/.
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AGG_PATH = "results/bench_agg.csv"
RAW_PATH = "results/bench_raw.csv"
LEGACY_PATH = "results/bench.csv"
OUT_DIR = "results/plots"

QUERY_NAMES = ["triangle", "four_cycle", "chain"]
COLORS = {
    "lftj": "#2196F3",
    "lftj_galloping": "#1565C0",
    "lftj_micro": "#00BCD4",
    "lftj_min_width": "#4CAF50",
    "lftj_min_degree": "#8BC34A",
    "lftj_max_selectivity": "#CDDC39",
    "binary_order_0": "#FF5722",
    "binary_order_1": "#FF9800",
    "binary_greedy": "#F44336",
}


def load_csv(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _pick_source() -> tuple[str, bool]:
    """Return (csv_path, is_aggregated)."""
    if os.path.exists(AGG_PATH):
        return AGG_PATH, True
    if os.path.exists(RAW_PATH):
        return RAW_PATH, False
    if os.path.exists(LEGACY_PATH):
        return LEGACY_PATH, False
    print("Error: no results CSV found. Run scripts/run_bench.py first.")
    sys.exit(1)


def _col(row: dict, name: str, is_agg: bool) -> float:
    """Read a numeric column, preferring the median when aggregated."""
    if is_agg and f"{name}_median" in row:
        return float(row[f"{name}_median"])
    return float(row[name])


def _col_p25(row: dict, name: str) -> float:
    return float(row.get(f"{name}_p25", 0))


def _col_p75(row: dict, name: str) -> float:
    return float(row.get(f"{name}_p75", 0))


def _group(rows, key_fn, val_fn):
    groups: dict[str, list[tuple]] = defaultdict(list)
    for r in rows:
        label = key_fn(r)
        x, y = val_fn(r)
        groups[label].append((x, y))
    result = {}
    for label, pts in groups.items():
        pts.sort()
        result[label] = ([p[0] for p in pts], [p[1] for p in pts])
    return result


def _make_fig(ncols: int, height: float = 4.0):
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, height), squeeze=False)
    return fig, axes[0]


# ======================== 1. runtime by family ==============================


def plot_runtime_by_family(rows: list[dict], is_agg: bool):
    """One figure per dataset family, subplots per query, lines per method."""
    families = sorted(set(r["dataset"] for r in rows))
    for fam in families:
        fig, axes = _make_fig(len(QUERY_NAMES))
        for idx, qname in enumerate(QUERY_NAMES):
            ax = axes[idx]
            sub = [r for r in rows if r["query"] == qname and r["dataset"] == fam]
            methods_here = sorted(set(r["method"] for r in sub))
            show = {
                "lftj",
                "lftj_micro",
                "binary_order_0",
                "binary_order_1",
                "binary_greedy",
            }
            for method in methods_here:
                if method not in show:
                    continue
                pts = [
                    (int(r["domain"]), _col(r, "runtime_s", is_agg))
                    for r in sub
                    if r["method"] == method
                ]
                pts.sort()
                if not pts:
                    continue
                xs, ys = zip(*pts)
                marker = "o" if "lftj" in method else "s"
                color = COLORS.get(method)
                ax.plot(
                    xs,
                    ys,
                    marker=marker,
                    markersize=4,
                    label=method,
                    color=color,
                    linewidth=1.5,
                )
            ax.set_title(qname, fontsize=11)
            ax.set_xlabel("n / domain")
            ax.set_ylabel("Runtime (s)")
            ax.legend(fontsize=7, loc="upper left")
            ax.grid(True, alpha=0.3)
        fig.suptitle(f"Runtime — {fam} datasets", fontsize=13, y=1.02)
        fig.tight_layout()
        fname = f"runtime_{fam}.png"
        fig.savefig(os.path.join(OUT_DIR, fname), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {fname}")


# ======================== 2. intermediate blowup ============================


def plot_intermediate(
    rows: list[dict], family: str, fname: str, title: str, is_agg: bool
):
    fig, axes = _make_fig(len(QUERY_NAMES))
    for idx, qname in enumerate(QUERY_NAMES):
        ax = axes[idx]
        sub = [r for r in rows if r["query"] == qname and r["dataset"] == family]
        show = {"lftj", "binary_order_0", "binary_order_1", "binary_greedy"}
        for method in sorted(show):
            pts = [
                (int(r["domain"]), _col(r, "peak_intermediate", is_agg))
                for r in sub
                if r["method"] == method
            ]
            pts.sort()
            if not pts:
                continue
            xs, ys = zip(*pts)
            color = COLORS.get(method)
            ax.plot(
                xs,
                ys,
                marker="o",
                markersize=4,
                label=method,
                color=color,
                linewidth=1.5,
            )
        lftj_pts = [
            (int(r["domain"]), _col(r, "result_size", is_agg))
            for r in sub
            if r["method"] == "lftj"
        ]
        lftj_pts.sort()
        if lftj_pts:
            xs, ys = zip(*lftj_pts)
            ax.plot(
                xs,
                ys,
                marker="^",
                markersize=4,
                label="output size",
                color="gray",
                linewidth=1.5,
                linestyle="--",
            )
        ax.set_title(qname, fontsize=11)
        ax.set_xlabel("n")
        ax.set_ylabel("Tuples")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


# ======================== 3. ordering comparison ============================


def plot_ordering_comparison(rows: list[dict], is_agg: bool):
    """Compare LFTJ under different variable orderings."""
    fig, axes = _make_fig(len(QUERY_NAMES))
    ordering_methods = {
        "lftj",
        "lftj_min_width",
        "lftj_min_degree",
        "lftj_max_selectivity",
        "lftj_micro",
    }
    for idx, qname in enumerate(QUERY_NAMES):
        ax = axes[idx]
        sub = [r for r in rows if r["query"] == qname and r["dataset"] == "structured"]
        for method in sorted(ordering_methods):
            pts = [
                (int(r["domain"]), _col(r, "runtime_s", is_agg))
                for r in sub
                if r["method"] == method
            ]
            pts.sort()
            if not pts:
                continue
            xs, ys = zip(*pts)
            color = COLORS.get(method)
            ax.plot(
                xs,
                ys,
                marker="o",
                markersize=4,
                label=method,
                color=color,
                linewidth=1.5,
            )
        ax.set_title(qname, fontsize=11)
        ax.set_xlabel("n")
        ax.set_ylabel("Runtime (s)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle(
        "LFTJ Variable Ordering Comparison — structured datasets", fontsize=12, y=1.02
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUT_DIR, "ordering_comparison.png"), dpi=150, bbox_inches="tight"
    )
    plt.close(fig)
    print("  Saved ordering_comparison.png")


# ======================== 4. ordering seek counts ===========================


def plot_ordering_ops(rows: list[dict], is_agg: bool):
    """Compare seek counts across orderings on structured data."""
    fig, axes = _make_fig(len(QUERY_NAMES))
    ordering_methods = {
        "lftj",
        "lftj_min_width",
        "lftj_min_degree",
        "lftj_max_selectivity",
        "lftj_micro",
    }
    for idx, qname in enumerate(QUERY_NAMES):
        ax = axes[idx]
        sub = [r for r in rows if r["query"] == qname and r["dataset"] == "structured"]
        for method in sorted(ordering_methods):
            pts = [
                (int(r["domain"]), _col(r, "seeks", is_agg))
                for r in sub
                if r["method"] == method
            ]
            pts.sort()
            if not pts:
                continue
            xs, ys = zip(*pts)
            color = COLORS.get(method)
            ax.plot(
                xs,
                ys,
                marker="o",
                markersize=4,
                label=method,
                color=color,
                linewidth=1.5,
            )
        ax.set_title(qname, fontsize=11)
        ax.set_xlabel("n")
        ax.set_ylabel("Seek operations")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle(
        "LFTJ Seek Count by Ordering — structured datasets", fontsize=12, y=1.02
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "ordering_ops.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ordering_ops.png")


# ======================== 5. binary join-order sensitivity ==================


def plot_binary_order_sensitivity(rows: list[dict], is_agg: bool):
    """Show how binary runtime varies with join order on order_sens data."""
    fig, axes = _make_fig(len(QUERY_NAMES))
    binary_methods = {"binary_order_0", "binary_order_1", "binary_greedy"}
    for idx, qname in enumerate(QUERY_NAMES):
        ax = axes[idx]
        sub = [r for r in rows if r["query"] == qname and r["dataset"] == "order_sens"]
        for method in sorted(binary_methods):
            pts = [
                (int(r["domain"]), _col(r, "runtime_s", is_agg))
                for r in sub
                if r["method"] == method
            ]
            pts.sort()
            if not pts:
                continue
            xs, ys = zip(*pts)
            color = COLORS.get(method)
            ax.plot(
                xs,
                ys,
                marker="s",
                markersize=4,
                label=method,
                color=color,
                linewidth=1.5,
            )
        lftj_pts = [
            (int(r["domain"]), _col(r, "runtime_s", is_agg))
            for r in sub
            if r["method"] == "lftj"
        ]
        lftj_pts.sort()
        if lftj_pts:
            xs, ys = zip(*lftj_pts)
            ax.plot(
                xs,
                ys,
                marker="o",
                markersize=4,
                label="lftj",
                color=COLORS["lftj"],
                linewidth=1.5,
            )
        ax.set_title(qname, fontsize=11)
        ax.set_xlabel("n")
        ax.set_ylabel("Runtime (s)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle(
        "Binary Join-Order Sensitivity — order_sens datasets", fontsize=12, y=1.02
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUT_DIR, "binary_order_sensitivity.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)
    print("  Saved binary_order_sensitivity.png")


# ======================== 6. stacked op counts ==============================


def plot_op_counts(rows: list[dict], is_agg: bool):
    fig, axes = _make_fig(len(QUERY_NAMES))
    ops = ["opens", "ups", "keys", "nexts", "seeks", "at_ends"]
    op_colors = ["#1976D2", "#388E3C", "#FBC02D", "#E64A19", "#7B1FA2", "#0097A7"]
    for idx, qname in enumerate(QUERY_NAMES):
        ax = axes[idx]
        sub = [
            r
            for r in rows
            if r["query"] == qname
            and r["dataset"] == "structured"
            and r["method"] == "lftj"
        ]
        sub.sort(key=lambda r: int(r["domain"]))
        xs = [int(r["domain"]) for r in sub]
        bottoms = [0.0] * len(sub)
        for oi, op in enumerate(ops):
            vals = [_col(r, op, is_agg) for r in sub]
            ax.bar(xs, vals, bottom=bottoms, label=op, width=1.2, color=op_colors[oi])
            bottoms = [b + v for b, v in zip(bottoms, vals)]
        ax.set_title(qname, fontsize=11)
        ax.set_xlabel("n")
        ax.set_ylabel("Operation count")
        ax.legend(fontsize=7)
    fig.suptitle("LFTJ Iterator Operations — structured datasets", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUT_DIR, "op_counts_structured.png"), dpi=150, bbox_inches="tight"
    )
    plt.close(fig)
    print("  Saved op_counts_structured.png")


# ======================== 7. error-bar plot =================================


def plot_runtime_errorbars(rows: list[dict], is_agg: bool):
    """Runtime vs size for key methods on 4-cycle + adversary, with IQR bars.

    Only meaningful when using aggregated data (bench_agg.csv).  Falls back
    to a plain line plot when raw data is loaded.
    """
    qname = "four_cycle"
    family = "adversary"

    sub = [r for r in rows if r["query"] == qname and r["dataset"] == family]
    if not sub:
        print("  (skipped runtime_errorbars.png — no matching data)")
        return

    show = ["lftj", "lftj_micro", "lftj_min_degree", "binary_order_0", "binary_greedy"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in show:
        msub = [r for r in sub if r["method"] == method]
        msub.sort(key=lambda r: int(r["domain"]))
        if not msub:
            continue
        xs = [int(r["domain"]) for r in msub]
        ys = [_col(r, "runtime_s", is_agg) for r in msub]
        color = COLORS.get(method)
        marker = "o" if "lftj" in method else "s"

        if is_agg:
            lo = [_col_p25(r, "runtime_s") for r in msub]
            hi = [_col_p75(r, "runtime_s") for r in msub]
            yerr_lo = [max(0.0, y - low) for y, low in zip(ys, lo)]
            yerr_hi = [max(0.0, high - y) for y, high in zip(ys, hi)]
            ax.errorbar(
                xs,
                ys,
                yerr=[yerr_lo, yerr_hi],
                marker=marker,
                markersize=5,
                label=method,
                color=color,
                linewidth=1.5,
                capsize=3,
            )
        else:
            ax.plot(
                xs,
                ys,
                marker=marker,
                markersize=5,
                label=method,
                color=color,
                linewidth=1.5,
            )

    iqr_note = " (median ± IQR)" if is_agg else ""
    ax.set_title(f"Runtime on adversary 4-cycle{iqr_note}", fontsize=12)
    ax.set_xlabel("n")
    ax.set_ylabel("Runtime (s)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUT_DIR, "runtime_errorbars.png"), dpi=150, bbox_inches="tight"
    )
    plt.close(fig)
    print("  Saved runtime_errorbars.png")


# ======================== main ==============================================


def main():
    csv_path, is_agg = _pick_source()
    rows = load_csv(csv_path)
    print(
        f"Loaded {len(rows)} rows from {csv_path}"
        f" ({'aggregated' if is_agg else 'raw'})\n"
    )

    os.makedirs(OUT_DIR, exist_ok=True)

    plot_runtime_by_family(rows, is_agg)
    plot_intermediate(
        rows,
        "structured",
        "intermediate_structured.png",
        "Peak Intermediate Size — structured (K_n)",
        is_agg,
    )
    plot_intermediate(
        rows,
        "adversary",
        "intermediate_adversary.png",
        "Peak Intermediate Size — adversary datasets",
        is_agg,
    )
    plot_ordering_comparison(rows, is_agg)
    plot_ordering_ops(rows, is_agg)
    plot_binary_order_sensitivity(rows, is_agg)
    plot_op_counts(rows, is_agg)
    plot_runtime_errorbars(rows, is_agg)


if __name__ == "__main__":
    main()
