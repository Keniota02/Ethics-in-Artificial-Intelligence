"""RQ3: compare mitigation strategies for the Relative Age Effect.

Each mitigation is evaluated on the same test cohort as its unmitigated
base selector. The two base selectors are the historical Scout and the
RQ1 linear model trained on later performance with birth information.

Usage:
    python -m experiments.run_rq3 [--seeds 20] [--model linear]
                                  [--athletes 20000]

Results are saved under results/ and are not tracked by Git.
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from numbers import Integral

import numpy as np
import pandas as pd
from experiments.common import (
    EXPOSURES,
    N_HISTORICAL_COHORTS,
    RESULTS_DIR,
    SCOUT,
    fmt,
    mean_ci,
    save,
)

from rae.config import SimConfig
from rae.learning import train_selector
from rae.metrics import summarize_talent_metrics
from rae.mitigations import (
    BioBanding,
    BirthQuarterQuota,
    RelativeAgeAdjusted,
    RotatingSlots,
)
from rae.pipeline import simulate
from rae.selectors import OracleSelector

MODEL_KINDS = ("linear", "linear_by_stage", "gbm")

NONE = "none"

# name -> (family, strength, factory wrapping a base selector)
MITIGATIONS = {
    NONE: ("none", 0.0, lambda base: base),
    "RA-adjusted 0.5": (
        "RA-adjusted",
        0.5,
        lambda base: RelativeAgeAdjusted(base, strength=0.5),
    ),
    "RA-adjusted 1.0": (
        "RA-adjusted",
        1.0,
        lambda base: RelativeAgeAdjusted(base, strength=1.0),
    ),
    "quota 0.5": (
        "quota",
        0.5,
        lambda base: BirthQuarterQuota(base, share=0.5),
    ),
    "quota 1.0": (
        "quota",
        1.0,
        lambda base: BirthQuarterQuota(base, share=1.0),
    ),
    "bio-banding 0.5": (
        "bio-banding",
        0.5,
        lambda base: BioBanding(base, share=0.5),
    ),
    "bio-banding 1.0": (
        "bio-banding",
        1.0,
        lambda base: BioBanding(base, share=1.0),
    ),
    "rotating 0.2": (
        "rotating",
        0.2,
        lambda base: RotatingSlots(base, share=0.2),
    ),
    "rotating 0.4": (
        "rotating",
        0.4,
        lambda base: RotatingSlots(base, share=0.4),
    ),
}

METRICS = (
    "selection_rate_ratio_q1_q4",
    "overall_talent_loss",
    "talent_loss_q4",
    "equal_opportunity_gap",
    "mean_selected_talent",
    "regret",
)

PAIRED_METRICS = (
    "selection_rate_ratio_q1_q4",
    "overall_talent_loss",
    "talent_loss_q4",
    "equal_opportunity_gap",
    "mean_selected_talent",
    "regret",
)

BASE_SCOUT = "scout"
BASE_ML = "ML later performance + birth info"


def _validate_positive_integer(name: str, value: int) -> int:
    """Validate a positive integer experiment parameter."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")

    value = int(value)

    if value < 1:
        raise ValueError(f"{name} must be greater than or equal to 1.")

    return value


def _final_stage_metrics(
    simulation: pd.DataFrame,
    config: SimConfig,
) -> dict[str, float]:
    """Extract fairness and efficiency metrics at the final selection stage."""
    summary = summarize_talent_metrics(
        simulation,
        top_talent_fraction=config.top_talent_fraction,
        adult_maturation_weight=config.adult_maturation_weight,
    )

    final_stage = summary.loc[summary["stage"] == config.n_stages - 1]

    if len(final_stage) != 1:
        raise ValueError("simulation metrics must contain exactly one final-stage row.")

    return {metric: float(final_stage.iloc[0][metric]) for metric in METRICS}


def summarize_rq3_results(runs: pd.DataFrame) -> pd.DataFrame:
    """Summarize each experimental condition across independent seeds."""
    required = {
        "exposure_weight",
        "seed",
        "model_kind",
        "base",
        "mitigation",
        "family",
        "strength",
        "training_regime",
        "birth_info",
        *METRICS,
    }

    missing = required - set(runs.columns)

    if missing:
        raise ValueError(f"RQ3 results are missing columns: {sorted(missing)}.")

    if runs.empty:
        raise ValueError("RQ3 results must not be empty.")

    unique_columns = [
        "exposure_weight",
        "seed",
        "base",
        "mitigation",
    ]

    if runs.duplicated(unique_columns).any():
        raise ValueError("RQ3 results contain duplicate experimental records.")

    try:
        values = runs.loc[:, list(METRICS)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("RQ3 metrics must be numeric.") from exc

    if not np.isfinite(values).all():
        raise ValueError("RQ3 metrics must contain only finite values.")

    group_columns = [
        "exposure_weight",
        "model_kind",
        "base",
        "mitigation",
        "family",
        "strength",
        "training_regime",
        "birth_info",
    ]

    rows = []

    for keys, block in runs.groupby(group_columns, sort=True):
        metadata = dict(zip(group_columns, keys, strict=True))

        for metric in METRICS:
            mean, half_width = mean_ci(block[metric])

            rows.append(
                {
                    **metadata,
                    "metric": metric,
                    "mean": mean,
                    "ci_half_width": half_width,
                    "n_seeds": block["seed"].nunique(),
                }
            )

    return pd.DataFrame(rows)


def summarize_paired_differences(runs: pd.DataFrame) -> pd.DataFrame:
    """Calculate paired mitigation differences against the unmitigated base.

    Differences are computed within seed:
        mitigation metric - unmitigated metric.

    Confidence intervals are calculated across independent seed-level
    differences using the Student-t distribution.
    """
    required = {
        "exposure_weight",
        "seed",
        "model_kind",
        "base",
        "mitigation",
        *METRICS,
    }

    missing = required - set(runs.columns)

    if missing:
        raise ValueError(f"RQ3 results are missing columns: {sorted(missing)}.")

    base_results = runs.loc[runs["base"] != "oracle"].copy()

    unique_columns = [
        "exposure_weight",
        "seed",
        "base",
        "mitigation",
    ]

    if base_results.duplicated(unique_columns).any():
        raise ValueError("RQ3 results contain duplicate paired records.")

    rows = []

    for (exposure, model_kind, base), block in base_results.groupby(
        ["exposure_weight", "model_kind", "base"],
        sort=True,
    ):
        for metric in METRICS:
            wide = block.pivot(
                index="seed",
                columns="mitigation",
                values=metric,
            )

            expected = set(MITIGATIONS)

            if set(wide.columns) != expected:
                raise ValueError(
                    f"incomplete mitigation conditions for {base}, "
                    f"exposure {exposure}, metric {metric}."
                )

            if wide.isna().any().any():
                raise ValueError(
                    f"missing paired observations for {base}, exposure {exposure}, metric {metric}."
                )

            baseline = wide[NONE]

            for mitigation in MITIGATIONS:
                if mitigation == NONE:
                    continue

                differences = wide[mitigation] - baseline
                mean, half_width = mean_ci(differences)

                family, strength, _ = MITIGATIONS[mitigation]

                rows.append(
                    {
                        "exposure_weight": exposure,
                        "model_kind": model_kind,
                        "base": base,
                        "mitigation": mitigation,
                        "family": family,
                        "strength": strength,
                        "metric": metric,
                        "mean_difference": mean,
                        "ci_half_width": half_width,
                        "n_pairs": len(differences),
                    }
                )

    return pd.DataFrame(rows)


def run(
    n_seeds: int = 20,
    model_kind: str = "linear",
    n_athletes: int = 20_000,
) -> pd.DataFrame:
    """Run RQ3 with paired test cohorts across mitigation strategies.

    For each exposure and seed:
    - generate three independent historical Scout cohorts;
    - train the selected ML architecture on later performance with birth info;
    - generate one fresh test cohort;
    - evaluate the Oracle, Scout, ML and all their mitigation variants.

    All selectors evaluated for the same exposure and seed use the same
    test configuration. The simulation pipeline uses independent random
    streams, including one dedicated to stochastic selection strategies.

    Returns
    -------
    pd.DataFrame
        One row per seed, exposure, base selector and mitigation.
    """
    n_seeds = _validate_positive_integer("n_seeds", n_seeds)
    n_athletes = _validate_positive_integer("n_athletes", n_athletes)

    if model_kind not in MODEL_KINDS:
        raise ValueError(f"model_kind must be one of {MODEL_KINDS}.")

    rows = []

    for exposure in EXPOSURES:
        base_config = SimConfig(
            n_athletes=n_athletes,
            exposure_weight=exposure,
        )

        for seed in range(n_seeds):
            # Generate independent historical cohorts from the Scout.
            historical_cohorts = [
                simulate(
                    replace(base_config, seed=seed * 1_000 + cohort_index),
                    SCOUT,
                )
                for cohort_index in range(N_HISTORICAL_COHORTS)
            ]

            # Train the RQ1 ML configuration used as the second base selector.
            ml_selector = train_selector(
                historical_cohorts,
                regime="later_performance",
                use_birth_info=True,
                model_kind=model_kind,
                seed=seed,
            )

            bases = {
                BASE_SCOUT: SCOUT,
                BASE_ML: ml_selector,
            }

            # Every evaluated selector faces the same fresh synthetic cohort.
            test_config = replace(
                base_config,
                seed=seed * 1_000 + 999,
            )

            info = {
                "exposure_weight": exposure,
                "seed": seed,
                "model_kind": model_kind,
            }

            # Oracle is a benchmark, not a mitigation of either base selector.
            oracle_metrics = _final_stage_metrics(
                simulate(test_config, OracleSelector()),
                test_config,
            )

            rows.append(
                {
                    **info,
                    "base": "oracle",
                    "mitigation": NONE,
                    "family": "benchmark",
                    "strength": 0.0,
                    "training_regime": "not_applicable",
                    "birth_info": "not_applicable",
                    **oracle_metrics,
                }
            )

            for base_name, base_selector in bases.items():
                for mitigation_name, (
                    family,
                    strength,
                    factory,
                ) in MITIGATIONS.items():
                    selector = factory(base_selector)

                    simulation = simulate(test_config, selector)

                    metrics = _final_stage_metrics(
                        simulation,
                        test_config,
                    )

                    rows.append(
                        {
                            **info,
                            "base": base_name,
                            "mitigation": mitigation_name,
                            "family": family,
                            "strength": strength,
                            "training_regime": (
                                "later_performance" if base_name == BASE_ML else "not_applicable"
                            ),
                            "birth_info": ("yes" if base_name == BASE_ML else "not_applicable"),
                            **metrics,
                        }
                    )

    return pd.DataFrame(rows)


def report(runs: pd.DataFrame) -> None:
    """Print means, confidence intervals and paired differences vs baseline."""
    required = {
        "exposure_weight",
        "seed",
        "base",
        "mitigation",
        *METRICS,
    }

    missing = required - set(runs.columns)

    if missing:
        raise ValueError(f"RQ3 results are missing columns: {sorted(missing)}.")

    if runs.empty:
        raise ValueError("RQ3 results must not be empty.")

    for (exposure, base_name), block in runs.loc[runs["base"] != "oracle"].groupby(
        ["exposure_weight", "base"], sort=False
    ):
        print(f"\n=== Base: {base_name}, exposure weight = {exposure:g} ===")

        header = f"{'Mitigation':20s}"
        header += "".join(f"{metric[:17]:>20s}" for metric in METRICS)
        header += f"{'Δ Q4 loss':>19s}{'Δ regret':>19s}"

        print(header)

        wide = {
            metric: block.pivot(
                index="seed",
                columns="mitigation",
                values=metric,
            )
            for metric in PAIRED_METRICS
        }

        for mitigation_name in MITIGATIONS:
            selected_rows = block.loc[block["mitigation"] == mitigation_name]

            cells = [fmt(selected_rows[metric]) for metric in METRICS]

            if mitigation_name == NONE:
                delta_q4 = "—"
                delta_regret = "—"
            else:
                delta_q4 = fmt(
                    wide["talent_loss_q4"][mitigation_name] - wide["talent_loss_q4"][NONE]
                )
                delta_regret = fmt(wide["regret"][mitigation_name] - wide["regret"][NONE])

            print(
                f"{mitigation_name:20s}"
                + "".join(f"{cell:>20s}" for cell in cells)
                + f"{delta_q4:>19s}{delta_regret:>19s}"
            )


def main() -> None:
    """Run RQ3, save raw results and print the summary."""
    parser = ArgumentParser(description=__doc__.split("\n")[0])

    parser.add_argument(
        "--seeds",
        type=int,
        default=20,
        help="number of independent random seeds (default: 20)",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_KINDS,
        default="linear",
        help="ML model architecture (default: linear)",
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
        help="analyze an existing raw RQ3 CSV without rerunning simulations",
    )

    args = parser.parse_args()

    raw_filename = f"rq3_runs_{args.model}.csv"

    if args.analyze_existing:
        raw_path = RESULTS_DIR / raw_filename

        if not raw_path.exists():
            parser.error(f"raw results file not found: {raw_path}")

        results = pd.read_csv(raw_path)
        print(f"Loaded existing results: {raw_path}")
    else:
        results = run(
            n_seeds=args.seeds,
            model_kind=args.model,
            n_athletes=args.athletes,
        )

        raw_path = save(results, raw_filename)
        print(f"Raw results saved to: {raw_path}")

    summary = summarize_rq3_results(results)
    paired = summarize_paired_differences(results)

    summary_path = save(
        summary,
        f"rq3_summary_{args.model}.csv",
    )

    paired_path = save(
        paired,
        f"rq3_paired_differences_{args.model}.csv",
    )

    print(f"Summary saved to: {summary_path}")
    print(f"Paired differences saved to: {paired_path}")

    report(results)


if __name__ == "__main__":
    main()
