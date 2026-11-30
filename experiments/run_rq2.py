"""Run the RQ2 experiments across stages and successive cohorts.

Part A studies the effect of training exposure across selection stages.
Part B studies repeated ML retraining across independent cohorts.

Examples
--------
python -m experiments.run_rq2 --part stages --seeds 10 --athletes 20000
python -m experiments.run_rq2 --part generations --model linear --seeds 10
python -m experiments.run_rq2 --part generations --model linear_by_stage --seeds 10
python -m experiments.run_rq2 --part generations --model gbm --seeds 10
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from experiments.common import SCOUT, mean_ci, save

from rae.config import SimConfig
from rae.generations import run_generations
from rae.metrics import summarize_talent_metrics
from rae.pipeline import simulate
from rae.selectors import PerformanceSelector

# Part A: exposure dose-response across selection stages.
DOSE = (0.0, 0.5, 1.0, 2.0)
STAGE_SELECTORS = {
    "memoryless performance": PerformanceSelector(),
    "scout with memory": SCOUT,
}
STAGE_METRICS = (
    "ratio_q1_q4",
    "talent_loss",
    "equal_opportunity_gap",
)

# Part B: retraining across successive independent cohorts.
REGIMES = ("decisions", "later_performance")
BIRTH_INFO_SETTINGS = (False, True)
MODEL_KINDS = ("linear", "linear_by_stage", "gbm")
EXPOSURES = (0.0, 1.0)
N_GENERATIONS = 5
COHORTS_PER_GENERATION = 2
GENERATION_METRICS = (
    "selection_rate_ratio_q1_q4",
    "overall_talent_loss",
    "regret",
)
GENERATION_COMPARISONS = (
    (0, 1),  # primo deployment ML rispetto alla baseline storica
    (1, N_GENERATIONS),  # cambiamento dopo i cicli di retraining
    (0, N_GENERATIONS),  # cambiamento complessivo rispetto alla baseline
)


def _validate_positive_integer(name: str, value: int) -> int:
    """Validate a positive integer experiment parameter."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")

    value = int(value)

    if value < 1:
        raise ValueError(f"{name} must be greater than or equal to 1.")

    return value


def part_a(n_seeds: int, n_athletes: int) -> pd.DataFrame:
    """Run the exposure dose-response experiment across selection stages.

    The same seed is used across exposure conditions, pairing the results
    while preserving common athletes and random streams.
    """
    n_seeds = _validate_positive_integer("n_seeds", n_seeds)
    n_athletes = _validate_positive_integer("n_athletes", n_athletes)

    rows = []

    for exposure, (selector_name, selector) in product(DOSE, STAGE_SELECTORS.items()):
        base_config = SimConfig(
            n_athletes=n_athletes,
            exposure_weight=exposure,
        )

        for seed in range(n_seeds):
            simulation = simulate(
                replace(base_config, seed=seed),
                selector,
            )

            metrics = summarize_talent_metrics(
                simulation,
                top_talent_fraction=base_config.top_talent_fraction,
                adult_maturation_weight=base_config.adult_maturation_weight,
            )

            for stage_metrics in metrics.itertuples(index=False):
                rows.append(
                    {
                        "selector": selector_name,
                        "exposure_weight": exposure,
                        "seed": seed,
                        "stage": stage_metrics.stage,
                        "ratio_q1_q4": stage_metrics.selection_rate_ratio_q1_q4,
                        "talent_loss": stage_metrics.overall_talent_loss,
                        "equal_opportunity_gap": stage_metrics.equal_opportunity_gap,
                    }
                )

    return pd.DataFrame(rows)


def summarize_stage_results(stages: pd.DataFrame) -> pd.DataFrame:
    """Summarize Part A metrics across independent seeds."""
    required = {
        "selector",
        "exposure_weight",
        "seed",
        "stage",
        *STAGE_METRICS,
    }

    missing = required - set(stages.columns)

    if missing:
        raise ValueError(f"stage results are missing columns: {sorted(missing)}.")

    if stages.empty:
        raise ValueError("stage results must not be empty.")

    rows = []

    groups = ["selector", "exposure_weight", "stage"]

    for keys, block in stages.groupby(groups, sort=True):
        selector, exposure, stage = keys

        for metric in STAGE_METRICS:
            mean, half_width = mean_ci(block[metric])

            rows.append(
                {
                    "selector": selector,
                    "exposure_weight": exposure,
                    "stage": stage,
                    "metric": metric,
                    "mean": mean,
                    "ci_half_width": half_width,
                    "n_seeds": block["seed"].nunique(),
                }
            )

    return pd.DataFrame(rows)


def summarize_paired_stage_differences(stages: pd.DataFrame) -> pd.DataFrame:
    """Summarize paired exposure changes relative to exposure weight zero."""
    required = {
        "selector",
        "exposure_weight",
        "seed",
        "stage",
        *STAGE_METRICS,
    }

    missing = required - set(stages.columns)

    if missing:
        raise ValueError(f"stage results are missing columns: {sorted(missing)}.")

    rows = []

    for metric in STAGE_METRICS:
        paired = stages.pivot(
            index=["selector", "seed", "stage"],
            columns="exposure_weight",
            values=metric,
        )

        if 0.0 not in paired.columns:
            raise ValueError("stage results must contain the zero-exposure baseline.")

        for exposure in DOSE[1:]:
            if exposure not in paired.columns:
                raise ValueError(f"stage results are missing exposure weight {exposure}.")

            differences = (paired[exposure] - paired[0.0]).rename("difference").reset_index()

            for (selector, stage), block in differences.groupby(
                ["selector", "stage"],
                sort=True,
            ):
                mean, half_width = mean_ci(block["difference"])

                rows.append(
                    {
                        "selector": selector,
                        "exposure_weight": exposure,
                        "stage": stage,
                        "metric": metric,
                        "mean_difference": mean,
                        "ci_half_width": half_width,
                        "n_pairs": len(block),
                    }
                )

    return pd.DataFrame(rows)


def part_b(
    n_seeds: int,
    model_kind: str,
    n_athletes: int,
) -> pd.DataFrame:
    """Run repeated ML retraining across successive independent cohorts."""
    n_seeds = _validate_positive_integer("n_seeds", n_seeds)
    n_athletes = _validate_positive_integer("n_athletes", n_athletes)

    if model_kind not in MODEL_KINDS:
        raise ValueError(f"model_kind must be one of {MODEL_KINDS}.")

    frames = []

    for exposure in EXPOSURES:
        config = SimConfig(
            n_athletes=n_athletes,
            exposure_weight=exposure,
        )

        for regime, use_birth_info in product(REGIMES, BIRTH_INFO_SETTINGS):
            for seed in range(n_seeds):
                generations = run_generations(
                    config,
                    regime=regime,
                    use_birth_info=use_birth_info,
                    model_kind=model_kind,
                    historical=SCOUT,
                    n_generations=N_GENERATIONS,
                    cohorts_per_generation=COHORTS_PER_GENERATION,
                    seed=seed,
                )

                frames.append(
                    generations.assign(
                        exposure_weight=exposure,
                        regime=regime,
                        birth_info="yes" if use_birth_info else "no",
                        model_kind=model_kind,
                    )
                )

    return pd.concat(frames, ignore_index=True)


def summarize_generation_results(generations: pd.DataFrame) -> pd.DataFrame:
    """Summarize Part B results, averaging cohorts within seed first.

    The two cohorts in one generation are not treated as independent seeds.
    Their metrics are averaged first; confidence intervals are then computed
    across independent seed-level averages.
    """
    required = {
        "exposure_weight",
        "regime",
        "birth_info",
        "model_kind",
        "generation",
        "cohort",
        "seed",
        *GENERATION_METRICS,
    }

    missing = required - set(generations.columns)

    if missing:
        raise ValueError(f"generation results are missing columns: {sorted(missing)}.")

    if generations.empty:
        raise ValueError("generation results must not be empty.")

    condition_columns = [
        "exposure_weight",
        "regime",
        "birth_info",
        "model_kind",
        "generation",
    ]

    seed_columns = [*condition_columns, "seed"]

    # First average the two cohorts belonging to the same seed and generation.
    seed_means = generations.groupby(seed_columns, as_index=False)[list(GENERATION_METRICS)].mean()

    rows = []

    for keys, block in seed_means.groupby(condition_columns, sort=True):
        exposure, regime, birth_info, model_kind, generation = keys

        for metric in GENERATION_METRICS:
            mean, half_width = mean_ci(block[metric])

            rows.append(
                {
                    "exposure_weight": exposure,
                    "regime": regime,
                    "birth_info": birth_info,
                    "model_kind": model_kind,
                    "generation": generation,
                    "metric": metric,
                    "mean": mean,
                    "ci_half_width": half_width,
                    "n_seeds": block["seed"].nunique(),
                }
            )

    return pd.DataFrame(rows)


def summarize_paired_generation_differences(
    generations: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize paired generation changes across independent seeds.

    The two cohorts belonging to a seed and generation are averaged first.
    Differences are then computed within seed and summarized across seeds.

    A positive difference means that the metric increased in the later
    generation; a negative difference means that it decreased.
    """
    required = {
        "exposure_weight",
        "regime",
        "birth_info",
        "model_kind",
        "generation",
        "cohort",
        "seed",
        *GENERATION_METRICS,
    }

    missing = required - set(generations.columns)

    if missing:
        raise ValueError(f"generation results are missing columns: {sorted(missing)}.")

    if generations.empty:
        raise ValueError("generation results must not be empty.")

    condition_columns = [
        "exposure_weight",
        "regime",
        "birth_info",
        "model_kind",
    ]

    seed_columns = [
        *condition_columns,
        "seed",
        "generation",
    ]

    unique_columns = [
        *seed_columns,
        "cohort",
    ]

    if generations.duplicated(unique_columns).any():
        raise ValueError("generation results contain duplicate cohort records.")

    try:
        metric_values = generations.loc[:, list(GENERATION_METRICS)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("generation metrics must be numeric.") from exc

    if not np.isfinite(metric_values).all():
        raise ValueError("generation metrics must contain only finite values.")

    # Average cohorts within each seed and generation before pairing.
    seed_means = generations.groupby(seed_columns, as_index=False)[list(GENERATION_METRICS)].mean()

    rows = []

    for keys, block in seed_means.groupby(
        condition_columns,
        sort=True,
    ):
        exposure, regime, birth_info, model_kind = keys

        for metric in GENERATION_METRICS:
            wide = block.pivot(
                index="seed",
                columns="generation",
                values=metric,
            )

            for from_generation, to_generation in GENERATION_COMPARISONS:
                if from_generation not in wide.columns:
                    raise ValueError(
                        f"generation results are missing generation {from_generation}."
                    )

                if to_generation not in wide.columns:
                    raise ValueError(f"generation results are missing generation {to_generation}.")

                pair = wide[[from_generation, to_generation]]

                if pair.isna().any().any():
                    raise ValueError(
                        "generation comparisons must contain matched observations for every seed."
                    )

                differences = pair[to_generation] - pair[from_generation]

                mean, half_width = mean_ci(differences)

                rows.append(
                    {
                        "exposure_weight": exposure,
                        "regime": regime,
                        "birth_info": birth_info,
                        "model_kind": model_kind,
                        "from_generation": from_generation,
                        "to_generation": to_generation,
                        "metric": metric,
                        "mean_difference": mean,
                        "ci_half_width": half_width,
                        "n_pairs": len(differences),
                    }
                )

    return pd.DataFrame(rows)


def main() -> None:
    """Parse command-line arguments and run the requested RQ2 experiment."""
    parser = ArgumentParser(description=__doc__.split("\n")[0])

    parser.add_argument(
        "--part",
        choices=("all", "stages", "generations"),
        default="all",
        help="which part of RQ2 to run (default: all)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="number of independent random seeds (default: 10)",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_KINDS,
        default="linear",
        help="ML model architecture for Part B (default: linear)",
    )
    parser.add_argument(
        "--athletes",
        type=int,
        default=20_000,
        help="initial athletes per cohort (default: 20000)",
    )
    parser.add_argument(
        "--analyze-existing",
        action="store_true",
        help="analyze an existing generation CSV without rerunning simulations",
    )

    args = parser.parse_args()
    if args.analyze_existing and args.part != "generations":
        parser.error("--analyze-existing requires --part generations.")

    if args.part in ("all", "stages"):
        stages = part_a(args.seeds, args.athletes)

        raw_path = save(stages, "rq2_stages.csv")
        summary = summarize_stage_results(stages)
        summary_path = save(summary, "rq2_stages_summary.csv")

        paired = summarize_paired_stage_differences(stages)
        paired_path = save(paired, "rq2_stages_paired_differences.csv")

        print(f"Stage results saved to: {raw_path}")
        print(f"Stage summary saved to: {summary_path}")
        print(f"Paired stage differences saved to: {paired_path}")
        print("\nPart A: mean metrics across seeds")
        print(summary.to_string(index=False))
        print("\nPart A: paired exposure changes relative to exposure = 0")
        print(paired.to_string(index=False))

    if args.part in ("all", "generations"):
        if args.analyze_existing:
            raw_path = Path("results") / f"rq2_generations_{args.model}.csv"

            if not raw_path.is_file():
                parser.error(f"results file not found: {raw_path}")

            generations = pd.read_csv(raw_path)
        else:
            generations = part_b(
                n_seeds=args.seeds,
                model_kind=args.model,
                n_athletes=args.athletes,
            )

            raw_path = save(
                generations,
                f"rq2_generations_{args.model}.csv",
            )

        summary = summarize_generation_results(generations)
        summary_path = save(
            summary,
            f"rq2_generations_summary_{args.model}.csv",
        )

        paired = summarize_paired_generation_differences(generations)
        paired_path = save(
            paired,
            f"rq2_generations_paired_differences_{args.model}.csv",
        )

        print(f"\nGeneration results loaded from: {raw_path}")
        print(f"Generation summary saved to: {summary_path}")
        print(f"Paired generation differences saved to: {paired_path}")
        print("\nPart B: mean metrics across seeds (cohorts averaged within seed)")
        print(summary.to_string(index=False))
        print("\nPart B: paired generation differences")
        print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
