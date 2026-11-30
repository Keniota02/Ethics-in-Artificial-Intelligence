"""Generate RQ2 figures from the saved summary and paired-result CSV files.

Run from the repository root:

    python -m experiments.plot_rq2

The script does not rerun simulations. It reads the RQ2 CSV files in ``results/``
by default and writes PNG figures to ``report/figures/``.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGE_EXPOSURES = (0.0, 0.5, 1.0, 2.0)
STAGE_SELECTORS = ("memoryless performance", "scout with memory")
STAGE_METRICS = {
    "ratio_q1_q4": "Q1/Q4 selection-rate ratio",
    "talent_loss": "Overall high-talent loss",
    "equal_opportunity_gap": "Equal Opportunity Gap",
}

EXPOSURES = (0.0, 1.0)
REGIMES = ("decisions", "later_performance")
BIRTH_INFO = ("no", "yes")
MODEL_KINDS = ("linear", "linear_by_stage", "gbm")
MODEL_LABELS = {
    "linear": "Linear",
    "linear_by_stage": "Linear by stage",
    "gbm": "Gradient boosting",
}
GENERATION_METRICS = {
    "selection_rate_ratio_q1_q4": "Q1/Q4 selection-rate ratio",
    "overall_talent_loss": "Overall high-talent loss",
    "regret": "Regret",
}
GENERATION_COMPARISONS = ((0, 1), (1, 5), (0, 5))
EXPECTED_SEEDS = 10


def _read_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    """Read a non-empty CSV and check its required columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Required RQ2 results file was not found: {path}")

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

    if "ci_half_width" in columns and (dataframe["ci_half_width"] < 0).any():
        raise ValueError(f"{source_name}: confidence-interval widths cannot be negative.")


def _require_levels(
    dataframe: pd.DataFrame,
    column: str,
    expected: set,
    source_name: str,
) -> None:
    """Check that a categorical/numeric column has the expected levels."""
    actual = set(dataframe[column].dropna().unique())
    if actual != expected:
        raise ValueError(
            f"{source_name}: unexpected values in '{column}'. "
            f"Expected {sorted(expected)}, found {sorted(actual)}."
        )


def _load_stage_data(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate Part A summaries and paired exposure differences."""
    summary_columns = {
        "selector",
        "exposure_weight",
        "stage",
        "metric",
        "mean",
        "ci_half_width",
        "n_seeds",
    }
    paired_columns = {
        "selector",
        "exposure_weight",
        "stage",
        "metric",
        "mean_difference",
        "ci_half_width",
        "n_pairs",
    }

    summary = _read_csv(results_dir / "rq2_stages_summary.csv", summary_columns)
    paired = _read_csv(
        results_dir / "rq2_stages_paired_differences.csv",
        paired_columns,
    )

    _validate_numeric(
        summary,
        ("exposure_weight", "stage", "mean", "ci_half_width", "n_seeds"),
        "rq2_stages_summary.csv",
    )
    _validate_numeric(
        paired,
        ("exposure_weight", "stage", "mean_difference", "ci_half_width", "n_pairs"),
        "rq2_stages_paired_differences.csv",
    )

    _require_levels(summary, "selector", set(STAGE_SELECTORS), "rq2_stages_summary.csv")
    _require_levels(summary, "exposure_weight", set(STAGE_EXPOSURES), "rq2_stages_summary.csv")
    _require_levels(summary, "stage", {0, 1, 2}, "rq2_stages_summary.csv")
    _require_levels(summary, "metric", set(STAGE_METRICS), "rq2_stages_summary.csv")
    _require_levels(paired, "selector", set(STAGE_SELECTORS), "rq2_stages_paired_differences.csv")
    _require_levels(
        paired,
        "exposure_weight",
        set(STAGE_EXPOSURES[1:]),
        "rq2_stages_paired_differences.csv",
    )
    _require_levels(paired, "stage", {0, 1, 2}, "rq2_stages_paired_differences.csv")
    _require_levels(paired, "metric", set(STAGE_METRICS), "rq2_stages_paired_differences.csv")

    summary_keys = ["selector", "exposure_weight", "stage", "metric"]
    paired_keys = ["selector", "exposure_weight", "stage", "metric"]
    if summary.duplicated(summary_keys).any():
        raise ValueError("rq2_stages_summary.csv contains duplicate result rows.")
    if paired.duplicated(paired_keys).any():
        raise ValueError("rq2_stages_paired_differences.csv contains duplicate result rows.")

    if len(summary) != 72 or len(paired) != 54:
        raise ValueError(
            "Part A files do not contain the expected complete design "
            "(72 summary rows and 54 paired-difference rows)."
        )
    if set(summary["n_seeds"].astype(int)) != {EXPECTED_SEEDS}:
        raise ValueError("Part A summary must contain results from 10 seeds.")
    if set(paired["n_pairs"].astype(int)) != {EXPECTED_SEEDS}:
        raise ValueError("Part A paired results must contain 10 pairs.")

    return summary, paired


def _load_generation_data(
    results_dir: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load and validate Part B summaries and paired generation differences."""
    summary_columns = {
        "exposure_weight",
        "regime",
        "birth_info",
        "model_kind",
        "generation",
        "metric",
        "mean",
        "ci_half_width",
        "n_seeds",
    }
    paired_columns = {
        "exposure_weight",
        "regime",
        "birth_info",
        "model_kind",
        "from_generation",
        "to_generation",
        "metric",
        "mean_difference",
        "ci_half_width",
        "n_pairs",
    }

    summaries: dict[str, pd.DataFrame] = {}
    paired_results: dict[str, pd.DataFrame] = {}

    for model_kind in MODEL_KINDS:
        summary_name = f"rq2_generations_summary_{model_kind}.csv"
        paired_name = f"rq2_generations_paired_differences_{model_kind}.csv"
        summary = _read_csv(results_dir / summary_name, summary_columns)
        paired = _read_csv(results_dir / paired_name, paired_columns)

        _validate_numeric(
            summary,
            ("exposure_weight", "generation", "mean", "ci_half_width", "n_seeds"),
            summary_name,
        )
        _validate_numeric(
            paired,
            (
                "exposure_weight",
                "from_generation",
                "to_generation",
                "mean_difference",
                "ci_half_width",
                "n_pairs",
            ),
            paired_name,
        )

        for dataframe, source_name in ((summary, summary_name), (paired, paired_name)):
            _require_levels(dataframe, "exposure_weight", set(EXPOSURES), source_name)
            _require_levels(dataframe, "regime", set(REGIMES), source_name)
            _require_levels(dataframe, "birth_info", set(BIRTH_INFO), source_name)
            _require_levels(dataframe, "model_kind", {model_kind}, source_name)
            _require_levels(dataframe, "metric", set(GENERATION_METRICS), source_name)

        _require_levels(summary, "generation", set(range(6)), summary_name)
        _require_levels(
            paired,
            "from_generation",
            {0, 1},
            paired_name,
        )
        _require_levels(
            paired,
            "to_generation",
            {1, 5},
            paired_name,
        )

        summary_keys = [
            "exposure_weight",
            "regime",
            "birth_info",
            "model_kind",
            "generation",
            "metric",
        ]
        paired_keys = [
            "exposure_weight",
            "regime",
            "birth_info",
            "model_kind",
            "from_generation",
            "to_generation",
            "metric",
        ]
        if summary.duplicated(summary_keys).any():
            raise ValueError(f"{summary_name} contains duplicate result rows.")
        if paired.duplicated(paired_keys).any():
            raise ValueError(f"{paired_name} contains duplicate result rows.")

        if len(summary) != 144 or len(paired) != 72:
            raise ValueError(
                f"{model_kind} files do not contain the complete Part B design "
                "(144 summary rows and 72 paired-difference rows)."
            )
        if set(summary["n_seeds"].astype(int)) != {EXPECTED_SEEDS}:
            raise ValueError(f"{summary_name} must contain results from 10 seeds.")
        if set(paired["n_pairs"].astype(int)) != {EXPECTED_SEEDS}:
            raise ValueError(f"{paired_name} must contain 10 paired seeds.")

        expected_comparisons = set(GENERATION_COMPARISONS)
        actual_comparisons = set(
            zip(paired["from_generation"], paired["to_generation"], strict=True)
        )
        if actual_comparisons != expected_comparisons:
            raise ValueError(f"{paired_name} does not contain all generation contrasts.")

        summaries[model_kind] = summary
        paired_results[model_kind] = paired

    return summaries, paired_results


def _save_figure(fig: plt.Figure, figures_dir: Path, filename: str) -> Path:
    """Save and close a figure, returning its output path."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_path = figures_dir / filename
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_stage_trajectories(summary: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot stage trajectories for both selectors and all exposure weights."""
    selectors = list(STAGE_SELECTORS)
    metrics = list(STAGE_METRICS)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)

    for row, selector in enumerate(selectors):
        for column, metric in enumerate(metrics):
            ax = axes[row, column]
            subset = summary.loc[(summary["selector"] == selector) & (summary["metric"] == metric)]

            for exposure in STAGE_EXPOSURES:
                series = subset.loc[subset["exposure_weight"] == exposure].sort_values("stage")
                ax.errorbar(
                    series["stage"],
                    series["mean"],
                    yerr=series["ci_half_width"],
                    marker="o",
                    capsize=3,
                    linewidth=1.5,
                    label=f"Exposure = {exposure:g}",
                )

            if row == 0:
                ax.set_title(STAGE_METRICS[metric])
            if column == 0:
                ax.set_ylabel(f"{selector}\nMean ± 95% CI")
            ax.set_xlabel("Selection stage")
            ax.set_xticks([0, 1, 2])
            ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("RQ2-A — Selection outcomes across stages", y=1.02)
    fig.tight_layout(rect=(0, 0.08, 1, 0.98))
    return _save_figure(fig, figures_dir, "rq2_stages_trajectories.png")


def plot_stage_exposure_effects(paired: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot paired exposure effects at the final selection stage."""
    selectors = list(STAGE_SELECTORS)
    metrics = list(STAGE_METRICS)
    final_stage = int(paired["stage"].max())
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)

    for row, selector in enumerate(selectors):
        for column, metric in enumerate(metrics):
            ax = axes[row, column]
            subset = paired.loc[
                (paired["selector"] == selector)
                & (paired["metric"] == metric)
                & (paired["stage"] == final_stage)
            ].sort_values("exposure_weight")

            ax.errorbar(
                subset["exposure_weight"],
                subset["mean_difference"],
                yerr=subset["ci_half_width"],
                marker="o",
                capsize=3,
                linewidth=1.5,
            )
            ax.axhline(0, linewidth=1, linestyle="--")
            if row == 0:
                ax.set_title(STAGE_METRICS[metric])
            if column == 0:
                ax.set_ylabel(f"{selector}\nPaired change ± 95% CI")
            ax.set_xlabel("Exposure weight (relative to 0)")
            ax.set_xticks(STAGE_EXPOSURES[1:])
            ax.grid(True, alpha=0.25)

    fig.suptitle(
        f"RQ2-A — Paired exposure effects at final stage ({final_stage})",
        y=1.02,
    )
    fig.tight_layout()
    return _save_figure(fig, figures_dir, "rq2_stages_paired_exposure.png")


def plot_generation_trajectories(
    summaries: dict[str, pd.DataFrame],
    exposure: float,
    figures_dir: Path,
) -> Path:
    """Plot generation trajectories for one exposure setting and all models."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), sharex=True)
    markers = {"no": "o", "yes": "s"}
    line_styles = {"decisions": "-", "later_performance": "--"}

    for row, model_kind in enumerate(MODEL_KINDS):
        summary = summaries[model_kind]
        for column, metric in enumerate(GENERATION_METRICS):
            ax = axes[row, column]
            subset = summary.loc[
                (summary["exposure_weight"] == exposure) & (summary["metric"] == metric)
            ]

            for regime, birth_info in product(REGIMES, BIRTH_INFO):
                series = subset.loc[
                    (subset["regime"] == regime) & (subset["birth_info"] == birth_info)
                ].sort_values("generation")
                ax.errorbar(
                    series["generation"],
                    series["mean"],
                    yerr=series["ci_half_width"],
                    marker=markers[birth_info],
                    linestyle=line_styles[regime],
                    capsize=2,
                    linewidth=1.3,
                    markersize=4,
                    label=f"{regime.replace('_', ' ')} / birth info {birth_info}",
                )

            if row == 0:
                ax.set_title(GENERATION_METRICS[metric])
            if column == 0:
                ax.set_ylabel(f"{MODEL_LABELS[model_kind]}\nMean ± 95% CI")
            ax.set_xlabel("Generation")
            ax.set_xticks(range(6))
            ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(
        f"RQ2-B — Retraining across generations (exposure = {exposure:g})",
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    exposure_label = str(int(exposure)) if float(exposure).is_integer() else str(exposure)
    return _save_figure(
        fig,
        figures_dir,
        f"rq2_generations_exposure_{exposure_label}.png",
    )


def plot_retraining_differences(
    paired_results: dict[str, pd.DataFrame],
    figures_dir: Path,
) -> Path:
    """Plot gen5-minus-gen1 paired changes, the main cumulative-retraining test."""
    fig, axes = plt.subplots(3, 3, figsize=(18, 12), sharex=True)
    condition_labels = []

    for exposure, regime, birth_info in product(EXPOSURES, REGIMES, BIRTH_INFO):
        regime_label = "D" if regime == "decisions" else "P"
        birth_label = "yes" if birth_info == "yes" else "no"
        condition_labels.append(f"c={exposure:g}\n{regime_label}/{birth_label}")

    for row, model_kind in enumerate(MODEL_KINDS):
        paired = paired_results[model_kind]
        retraining = paired.loc[(paired["from_generation"] == 1) & (paired["to_generation"] == 5)]

        for column, metric in enumerate(GENERATION_METRICS):
            ax = axes[row, column]
            subset = retraining.loc[retraining["metric"] == metric]
            subset = subset.copy()
            subset["condition_order"] = list(
                zip(
                    subset["exposure_weight"],
                    subset["regime"],
                    subset["birth_info"],
                    strict=True,
                )
            )
            order = {
                condition: index
                for index, condition in enumerate(product(EXPOSURES, REGIMES, BIRTH_INFO))
            }
            subset["position"] = subset["condition_order"].map(order)
            subset = subset.sort_values("position")

            ax.errorbar(
                subset["position"],
                subset["mean_difference"],
                yerr=subset["ci_half_width"],
                fmt="o",
                capsize=3,
                linestyle="none",
            )
            ax.axhline(0, linewidth=1, linestyle="--")
            if row == 0:
                ax.set_title(GENERATION_METRICS[metric])
            if column == 0:
                ax.set_ylabel(f"{MODEL_LABELS[model_kind]}\nPaired Δ (gen 5 − gen 1)")
            ax.set_xticks(range(len(condition_labels)))
            ax.set_xticklabels(condition_labels, rotation=45, ha="right")
            ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "RQ2-B — Additional change during retraining (generation 5 − generation 1)",
        y=1.01,
    )
    fig.supxlabel(
        "Exposure / target regime (D = decisions, P = later performance) / birth information"
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.98))
    return _save_figure(
        fig,
        figures_dir,
        "rq2_generations_retraining_differences.png",
    )


def main() -> None:
    """Load completed RQ2 summaries and generate all report figures."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="directory containing the RQ2 CSV results (default: results)",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("report/figures"),
        help="directory for generated PNG files (default: report/figures)",
    )
    args = parser.parse_args()

    stage_summary, stage_paired = _load_stage_data(args.results_dir)
    generation_summaries, generation_paired = _load_generation_data(args.results_dir)

    outputs = [
        plot_stage_trajectories(stage_summary, args.figures_dir),
        plot_stage_exposure_effects(stage_paired, args.figures_dir),
    ]
    outputs.extend(
        plot_generation_trajectories(
            generation_summaries,
            exposure,
            args.figures_dir,
        )
        for exposure in EXPOSURES
    )
    outputs.append(plot_retraining_differences(generation_paired, args.figures_dir))

    print("RQ2 figures generated:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
