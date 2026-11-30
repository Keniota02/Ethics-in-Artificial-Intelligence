"""Generate RQ3 fairness-efficiency and paired-effect figures.

Run from the repository root:

    python -m experiments.plot_rq3 --model linear

The script reads existing RQ3 summary and paired-difference CSV files.
It does not rerun simulations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.run_rq3 import (
    BASE_ML,
    BASE_SCOUT,
    METRICS,
    MITIGATIONS,
    MODEL_KINDS,
    NONE,
)

EXPOSURES = (0.0, 1.0)
BASES = ("scout", BASE_ML)

BASE_LABELS = {
    BASE_SCOUT: "Scout",
    BASE_ML: "ML — later performance + birth information",
}

TRADEOFF_METRICS = ("talent_loss_q4", "regret")

PAIRED_PLOT_METRICS = {
    "selection_rate_ratio_q1_q4": "Q1/Q4 selection-rate ratio",
    "talent_loss_q4": "Q4 high-talent loss",
    "equal_opportunity_gap": "Equal Opportunity Gap",
    "regret": "Regret",
}

FAMILY_MARKERS = {
    "none": "o",
    "RA-adjusted": "s",
    "quota": "^",
    "bio-banding": "D",
    "rotating": "v",
}

INTERVENTIONS = tuple(name for name in MITIGATIONS if name != NONE)


def _read_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    """Read a non-empty CSV and check its required columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Required RQ3 results file was not found: {path}")

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError(f"Results file is empty: {path}")

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(f"{path.name} is missing required columns: {sorted(missing)}.")

    return dataframe


def _validate_numeric(
    dataframe: pd.DataFrame,
    columns: tuple[str, ...],
    source_name: str,
) -> None:
    """Require finite numeric values and non-negative confidence widths."""
    for column in columns:
        try:
            values = dataframe[column].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{source_name}: column '{column}' must be numeric.") from exc

        if not np.isfinite(values).all():
            raise ValueError(f"{source_name}: column '{column}' contains non-finite values.")

    if "ci_half_width" in columns:
        if (dataframe["ci_half_width"] < 0).any():
            raise ValueError(f"{source_name}: confidence-interval widths cannot be negative.")


def _require_levels(
    dataframe: pd.DataFrame,
    column: str,
    expected: set,
    source_name: str,
) -> None:
    """Require exactly the expected values in a column."""
    actual = set(dataframe[column].dropna().unique())

    if actual != expected:
        raise ValueError(
            f"{source_name}: unexpected values in '{column}'. "
            f"Expected {sorted(expected)}, found {sorted(actual)}."
        )


def _expected_summary_keys() -> set[tuple]:
    """Build the complete expected summary design."""
    keys = set()

    for exposure in EXPOSURES:
        for metric in METRICS:
            keys.add((exposure, "oracle", NONE, metric))

            for base in BASES:
                for mitigation in MITIGATIONS:
                    keys.add((exposure, base, mitigation, metric))

    return keys


def _expected_paired_keys() -> set[tuple]:
    """Build the complete expected paired-comparison design."""
    return {
        (exposure, base, mitigation, metric)
        for exposure in EXPOSURES
        for base in BASES
        for mitigation in INTERVENTIONS
        for metric in METRICS
    }


def load_rq3_results(
    results_dir: Path,
    model_kind: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate RQ3 summary and paired-difference CSV files."""
    if model_kind not in MODEL_KINDS:
        raise ValueError(f"model_kind must be one of {MODEL_KINDS}.")

    summary_name = f"rq3_summary_{model_kind}.csv"
    paired_name = f"rq3_paired_differences_{model_kind}.csv"

    summary_columns = {
        "exposure_weight",
        "model_kind",
        "base",
        "mitigation",
        "family",
        "strength",
        "training_regime",
        "birth_info",
        "metric",
        "mean",
        "ci_half_width",
        "n_seeds",
    }

    paired_columns = {
        "exposure_weight",
        "model_kind",
        "base",
        "mitigation",
        "family",
        "strength",
        "metric",
        "mean_difference",
        "ci_half_width",
        "n_pairs",
    }

    summary = _read_csv(
        results_dir / summary_name,
        summary_columns,
    )
    paired = _read_csv(
        results_dir / paired_name,
        paired_columns,
    )

    _validate_numeric(
        summary,
        ("exposure_weight", "strength", "mean", "ci_half_width", "n_seeds"),
        summary_name,
    )
    _validate_numeric(
        paired,
        (
            "exposure_weight",
            "strength",
            "mean_difference",
            "ci_half_width",
            "n_pairs",
        ),
        paired_name,
    )

    for dataframe, source_name in (
        (summary, summary_name),
        (paired, paired_name),
    ):
        _require_levels(
            dataframe,
            "exposure_weight",
            set(EXPOSURES),
            source_name,
        )
        _require_levels(
            dataframe,
            "model_kind",
            {model_kind},
            source_name,
        )
        _require_levels(
            dataframe,
            "metric",
            set(METRICS),
            source_name,
        )

    _require_levels(
        summary,
        "base",
        {"oracle", *BASES},
        summary_name,
    )
    _require_levels(
        summary,
        "mitigation",
        set(MITIGATIONS),
        summary_name,
    )
    _require_levels(
        paired,
        "base",
        set(BASES),
        paired_name,
    )
    _require_levels(
        paired,
        "mitigation",
        set(INTERVENTIONS),
        paired_name,
    )

    summary_keys = [
        "exposure_weight",
        "base",
        "mitigation",
        "metric",
    ]
    paired_keys = [
        "exposure_weight",
        "base",
        "mitigation",
        "metric",
    ]

    if summary.duplicated(summary_keys).any():
        raise ValueError(f"{summary_name} contains duplicate result rows.")

    if paired.duplicated(paired_keys).any():
        raise ValueError(f"{paired_name} contains duplicate result rows.")

    if len(summary) != 228:
        raise ValueError(f"{summary_name} must contain 228 rows; found {len(summary)}.")

    if len(paired) != 192:
        raise ValueError(f"{paired_name} must contain 192 rows; found {len(paired)}.")

    actual_summary_keys = set(
        zip(
            summary["exposure_weight"],
            summary["base"],
            summary["mitigation"],
            summary["metric"],
            strict=True,
        )
    )
    actual_paired_keys = set(
        zip(
            paired["exposure_weight"],
            paired["base"],
            paired["mitigation"],
            paired["metric"],
            strict=True,
        )
    )

    if actual_summary_keys != _expected_summary_keys():
        raise ValueError(f"{summary_name} does not contain the complete design.")

    if actual_paired_keys != _expected_paired_keys():
        raise ValueError(f"{paired_name} does not contain the complete paired design.")

    n_seeds = summary["n_seeds"].to_numpy(dtype=float)
    n_pairs = paired["n_pairs"].to_numpy(dtype=float)

    if (
        (n_seeds < 2).any()
        or not np.equal(n_seeds, np.floor(n_seeds)).all()
        or len(np.unique(n_seeds)) != 1
    ):
        raise ValueError(f"{summary_name} must contain one consistent seed count of at least two.")

    if (
        not np.equal(n_pairs, np.floor(n_pairs)).all()
        or len(np.unique(n_pairs)) != 1
        or not np.array_equal(n_seeds[:1], n_pairs[:1])
    ):
        raise ValueError(
            f"{paired_name} must contain the same consistent pair count as the summary."
        )

    return summary, paired


def _get_single_row(
    dataframe: pd.DataFrame,
    filters: dict[str, object],
    source_name: str,
) -> pd.Series:
    """Return exactly one row matching a set of condition values."""
    mask = pd.Series(True, index=dataframe.index)

    for column, value in filters.items():
        mask &= dataframe[column] == value

    matches = dataframe.loc[mask]

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {source_name} row for {filters}; found {len(matches)}."
        )

    return matches.iloc[0]


def _save_figure(
    fig: plt.Figure,
    figures_dir: Path,
    filename: str,
) -> Path:
    """Save and close a figure."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    output_path = figures_dir / filename
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_fairness_efficiency_tradeoff(
    summary: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    """Plot final-stage Q4 talent loss against regret for every mitigation."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 11),
        sharex=True,
        sharey=True,
    )

    for row, base in enumerate(BASES):
        for column, exposure in enumerate(EXPOSURES):
            ax = axes[row, column]

            for mitigation in MITIGATIONS:
                q4 = _get_single_row(
                    summary,
                    {
                        "exposure_weight": exposure,
                        "base": base,
                        "mitigation": mitigation,
                        "metric": "talent_loss_q4",
                    },
                    "Q4 talent-loss summary",
                )
                regret = _get_single_row(
                    summary,
                    {
                        "exposure_weight": exposure,
                        "base": base,
                        "mitigation": mitigation,
                        "metric": "regret",
                    },
                    "regret summary",
                )

                family = str(q4["family"])
                marker = FAMILY_MARKERS.get(family, "o")

                ax.errorbar(
                    q4["mean"],
                    regret["mean"],
                    xerr=q4["ci_half_width"],
                    yerr=regret["ci_half_width"],
                    fmt=marker,
                    markersize=6,
                    capsize=2,
                    linestyle="none",
                    label=mitigation,
                )

            ax.set_title(f"{BASE_LABELS[base]} — exposure = {exposure:g}")
            ax.set_xlabel("Q4 high-talent loss (lower is better)")
            ax.set_ylabel("Regret (lower is better)")
            ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
        title="Selection policy",
    )

    fig.suptitle(
        "RQ3 — Fairness and selection-efficiency trade-off",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))

    return _save_figure(
        fig,
        figures_dir,
        "rq3_fairness_efficiency_tradeoff.png",
    )


def plot_paired_effects(
    paired: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    """Plot mitigation-minus-baseline differences with paired 95% CIs."""
    metric_items = list(PAIRED_PLOT_METRICS.items())

    fig, axes = plt.subplots(
        len(metric_items),
        len(BASES),
        figsize=(16, 17),
        sharey=True,
    )

    positions = np.arange(len(INTERVENTIONS))
    exposure_offsets = {
        0.0: -0.13,
        1.0: 0.13,
    }
    exposure_markers = {
        0.0: "o",
        1.0: "s",
    }

    for row, (metric, metric_label) in enumerate(metric_items):
        for column, base in enumerate(BASES):
            ax = axes[row, column]

            for exposure in EXPOSURES:
                subset = paired.loc[
                    (paired["exposure_weight"] == exposure)
                    & (paired["base"] == base)
                    & (paired["metric"] == metric)
                ].set_index("mitigation")

                subset = subset.loc[list(INTERVENTIONS)]

                ax.errorbar(
                    subset["mean_difference"],
                    positions + exposure_offsets[exposure],
                    xerr=subset["ci_half_width"],
                    fmt=exposure_markers[exposure],
                    markersize=5,
                    capsize=3,
                    linestyle="none",
                    label=f"Exposure = {exposure:g}",
                )

            ax.axvline(0.0, linewidth=1, linestyle="--")
            ax.set_yticks(positions)
            ax.set_yticklabels(INTERVENTIONS)
            ax.invert_yaxis()
            ax.set_title(f"{metric_label} — {BASE_LABELS[base]}")
            ax.set_xlabel("Mean paired difference (mitigation − baseline)")
            ax.grid(True, axis="x", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
        title="Training-exposure setting",
    )

    fig.suptitle(
        "RQ3 — Paired mitigation effects relative to the unmitigated selector",
        y=0.995,
    )
    fig.text(
        0.5,
        0.045,
        "Error bars show 95% Student-t confidence intervals across paired seeds. "
        "Negative differences indicate lower disparity, talent loss or regret.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))

    return _save_figure(
        fig,
        figures_dir,
        "rq3_paired_effects.png",
    )


def main() -> None:
    """Load completed RQ3 analyses and generate the report figures."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])

    parser.add_argument(
        "--model",
        choices=MODEL_KINDS,
        default="linear",
        help="ML model architecture used in the RQ3 experiment.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="directory containing the RQ3 CSV files (default: results)",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("report/figures"),
        help="directory for generated PNG files (default: report/figures)",
    )

    args = parser.parse_args()

    summary, paired = load_rq3_results(
        args.results_dir,
        args.model,
    )

    outputs = [
        plot_fairness_efficiency_tradeoff(summary, args.figures_dir),
        plot_paired_effects(paired, args.figures_dir),
    ]

    print("RQ3 figures generated:")

    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
