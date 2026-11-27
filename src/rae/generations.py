"""Retraining across successive independent cohorts (generations)."""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral

import pandas as pd

from rae.config import SimConfig
from rae.learning import ModelKind, Regime, train_selector
from rae.metrics import summarize_talent_metrics
from rae.pipeline import simulate
from rae.selectors import PerformanceSelector, Selector


def _validate_integer(name: str, value: int, minimum: int = 0) -> int:
    """Validate an integer parameter."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")

    value = int(value)

    if value < minimum:
        raise ValueError(f"{name} must be greater than or equal to {minimum}.")

    return value


def run_generations(
    config: SimConfig,
    *,
    regime: Regime,
    use_birth_info: bool,
    model_kind: ModelKind = "linear",
    historical: Selector | None = None,
    n_generations: int = 5,
    cohorts_per_generation: int = 2,
    seed: int = 0,
) -> pd.DataFrame:
    """Simulate repeated ML retraining across independent athlete cohorts.

    Generation 0 is produced by the historical selector. A model is trained
    on those logs and deployed on generation 1. The model is then retrained
    on the logs produced by generation 1, and the process continues.

    Only the immediately preceding generation is used for retraining.
    Cohorts are independent: each receives a new simulation seed.

    Returns one row per generation and cohort, containing final-stage metrics.
    """
    if not isinstance(config, SimConfig):
        raise TypeError("config must be a SimConfig instance.")

    n_generations = _validate_integer("n_generations", n_generations)
    cohorts_per_generation = _validate_integer(
        "cohorts_per_generation",
        cohorts_per_generation,
        minimum=1,
    )
    seed = _validate_integer("seed", seed)

    if seed > 2**32 - 1:
        raise ValueError("seed must fit in an unsigned 32-bit integer.")

    if regime not in ("decisions", "later_performance"):
        raise ValueError("regime must be 'decisions' or 'later_performance'.")

    if model_kind not in ("linear", "linear_by_stage", "gbm"):
        raise ValueError("model_kind must be 'linear', 'linear_by_stage' or 'gbm'.")

    if not isinstance(use_birth_info, bool):
        raise TypeError("use_birth_info must be a boolean.")

    if historical is None:
        historical = PerformanceSelector()
    elif not callable(getattr(historical, "scores", None)):
        raise TypeError("historical must implement a callable scores(context) method.")

    def cohort_seed(generation: int, cohort: int) -> int:
        """Return a deterministic seed unique to each generation and cohort."""
        return seed * 1_000_000 + generation * 1_000 + cohort

    rows: list[dict] = []
    selector = historical

    for generation in range(n_generations + 1):
        # Generate new, independent cohorts using the current selector.
        cohorts = [
            simulate(
                replace(config, seed=cohort_seed(generation, cohort_index)),
                selector,
            )
            for cohort_index in range(cohorts_per_generation)
        ]

        # Record final-stage results for every cohort.
        for cohort_index, simulation in enumerate(cohorts):
            summary = summarize_talent_metrics(
                simulation,
                top_talent_fraction=config.top_talent_fraction,
                adult_maturation_weight=config.adult_maturation_weight,
            )

            final_stage = summary.loc[summary["stage"] == config.n_stages - 1]

            if len(final_stage) != 1:
                raise RuntimeError("simulation metrics must contain exactly one final-stage row.")

            rows.append(
                {
                    "generation": generation,
                    "cohort": cohort_index,
                    "seed": seed,
                    **final_stage.iloc[0].to_dict(),
                }
            )

        # Train the next generation's selector on the current generation's logs.
        if generation < n_generations:
            selector = train_selector(
                cohorts,
                regime=regime,
                use_birth_info=use_birth_info,
                model_kind=model_kind,
                seed=seed,
            )

    return pd.DataFrame(rows)
