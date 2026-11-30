"""Tests for the RQ2 experimental runner."""

import pandas as pd
import pytest
from experiments import run_rq2


def test_part_a_runs_all_selectors_exposures_and_stages():
    """Part A must cover every selector, exposure and selection stage."""
    result = run_rq2.part_a(n_seeds=1, n_athletes=200)

    assert len(result) == 2 * len(run_rq2.DOSE) * 3
    assert set(result["selector"]) == set(run_rq2.STAGE_SELECTORS)
    assert set(result["exposure_weight"]) == set(run_rq2.DOSE)
    assert set(result["stage"]) == {0, 1, 2}
    assert set(result["seed"]) == {0}


def test_part_a_summaries_and_paired_differences_have_expected_structure():
    """Part A must produce absolute summaries and paired exposure changes."""
    stages = run_rq2.part_a(n_seeds=2, n_athletes=200)

    summary = run_rq2.summarize_stage_results(stages)
    paired = run_rq2.summarize_paired_stage_differences(stages)

    assert set(summary["metric"]) == set(run_rq2.STAGE_METRICS)
    assert set(summary["n_seeds"]) == {2}

    assert set(paired["metric"]) == set(run_rq2.STAGE_METRICS)
    assert set(paired["exposure_weight"]) == set(run_rq2.DOSE[1:])
    assert set(paired["n_pairs"]) == {2}


def test_part_b_runs_all_experimental_conditions(monkeypatch):
    """Part B must cover exposure, target regime and birth-information settings."""
    calls = []

    def fake_run_generations(config, **kwargs):
        calls.append(kwargs)

        rows = []

        for generation in range(run_rq2.N_GENERATIONS + 1):
            for cohort in range(run_rq2.COHORTS_PER_GENERATION):
                rows.append(
                    {
                        "generation": generation,
                        "cohort": cohort,
                        "seed": kwargs["seed"],
                        "selection_rate_ratio_q1_q4": 1.5,
                        "overall_talent_loss": 0.4,
                        "regret": 0.2,
                    }
                )

        return pd.DataFrame(rows)

    monkeypatch.setattr(run_rq2, "run_generations", fake_run_generations)

    result = run_rq2.part_b(
        n_seeds=1,
        model_kind="linear",
        n_athletes=100,
    )

    expected_conditions = (
        len(run_rq2.EXPOSURES) * len(run_rq2.REGIMES) * len(run_rq2.BIRTH_INFO_SETTINGS)
    )

    expected_rows = (
        expected_conditions * (run_rq2.N_GENERATIONS + 1) * run_rq2.COHORTS_PER_GENERATION
    )

    assert len(calls) == expected_conditions
    assert len(result) == expected_rows
    assert set(result["exposure_weight"]) == set(run_rq2.EXPOSURES)
    assert set(result["regime"]) == set(run_rq2.REGIMES)
    assert set(result["birth_info"]) == {"yes", "no"}
    assert set(result["model_kind"]) == {"linear"}


def test_generation_summary_averages_cohorts_before_seed_statistics():
    """Confidence intervals must use seed-level cohort averages."""
    rows = []

    values = {
        0: {
            "selection_rate_ratio_q1_q4": [1.0, 3.0],
            "overall_talent_loss": [0.2, 0.4],
            "regret": [2.0, 4.0],
        },
        1: {
            "selection_rate_ratio_q1_q4": [5.0, 7.0],
            "overall_talent_loss": [0.4, 0.6],
            "regret": [4.0, 6.0],
        },
    }

    for seed, metrics in values.items():
        for cohort in range(2):
            rows.append(
                {
                    "exposure_weight": 0.0,
                    "regime": "decisions",
                    "birth_info": "no",
                    "model_kind": "linear",
                    "generation": 0,
                    "cohort": cohort,
                    "seed": seed,
                    **{metric: metric_values[cohort] for metric, metric_values in metrics.items()},
                }
            )

    summary = run_rq2.summarize_generation_results(pd.DataFrame(rows))

    ratio = summary.loc[summary["metric"] == "selection_rate_ratio_q1_q4"].iloc[0]

    assert ratio["mean"] == pytest.approx(4.0)
    assert ratio["n_seeds"] == 2
    assert pd.notna(ratio["ci_half_width"])


@pytest.mark.parametrize(
    ("n_seeds", "n_athletes"),
    [(0, 100), (1, 0), (-1, 100)],
)
def test_part_a_rejects_non_positive_sizes(n_seeds, n_athletes):
    """Part A must reject invalid experiment dimensions."""
    with pytest.raises(ValueError):
        run_rq2.part_a(n_seeds=n_seeds, n_athletes=n_athletes)


def test_part_b_rejects_unknown_model():
    """Part B must reject unsupported model architectures."""
    with pytest.raises(ValueError):
        run_rq2.part_b(
            n_seeds=1,
            model_kind="unknown",
            n_athletes=100,
        )


def test_generation_summary_rejects_empty_results():
    """An empty generation result must not produce a misleading summary."""
    with pytest.raises(ValueError):
        run_rq2.summarize_generation_results(pd.DataFrame())


def test_paired_generation_differences_average_cohorts_and_pair_seeds():
    """Paired differences must use seed-level cohort averages."""
    rows = []

    seed_values = {
        0: {
            0: [1.0, 3.0],
            1: [4.0, 6.0],
            5: [7.0, 9.0],
        },
        1: {
            0: [3.0, 5.0],
            1: [8.0, 12.0],
            5: [11.0, 15.0],
        },
    }

    for seed, generations in seed_values.items():
        for generation, cohort_values in generations.items():
            for cohort, value in enumerate(cohort_values):
                row = {
                    "exposure_weight": 0.0,
                    "regime": "decisions",
                    "birth_info": "no",
                    "model_kind": "linear",
                    "generation": generation,
                    "cohort": cohort,
                    "seed": seed,
                }

                for metric in run_rq2.GENERATION_METRICS:
                    row[metric] = value

                rows.append(row)

    result = run_rq2.summarize_paired_generation_differences(pd.DataFrame(rows))

    assert len(result) == 9
    assert set(result["n_pairs"]) == {2}

    first_deployment = result.loc[
        (result["from_generation"] == 0)
        & (result["to_generation"] == 1)
        & (result["metric"] == "overall_talent_loss")
    ].iloc[0]

    retraining_change = result.loc[
        (result["from_generation"] == 1)
        & (result["to_generation"] == 5)
        & (result["metric"] == "overall_talent_loss")
    ].iloc[0]

    total_change = result.loc[
        (result["from_generation"] == 0)
        & (result["to_generation"] == 5)
        & (result["metric"] == "overall_talent_loss")
    ].iloc[0]

    assert first_deployment["mean_difference"] == pytest.approx(4.5)
    assert retraining_change["mean_difference"] == pytest.approx(3.0)
    assert total_change["mean_difference"] == pytest.approx(7.5)


def test_paired_generation_differences_reject_missing_generation():
    """Every generation used in the paired comparisons must be present."""
    rows = []

    for seed in range(2):
        for generation in (0, 1):
            for cohort in range(2):
                rows.append(
                    {
                        "exposure_weight": 0.0,
                        "regime": "decisions",
                        "birth_info": "no",
                        "model_kind": "linear",
                        "generation": generation,
                        "cohort": cohort,
                        "seed": seed,
                        "selection_rate_ratio_q1_q4": 2.0,
                        "overall_talent_loss": 0.5,
                        "regret": 0.2,
                    }
                )

    with pytest.raises(ValueError, match="missing generation 5"):
        run_rq2.summarize_paired_generation_differences(pd.DataFrame(rows))


def test_paired_generation_differences_reject_duplicate_cohorts():
    """Duplicate cohort records must not silently affect seed-level means."""
    rows = []

    for generation in (0, 1, 5):
        for cohort in range(2):
            rows.append(
                {
                    "exposure_weight": 0.0,
                    "regime": "decisions",
                    "birth_info": "no",
                    "model_kind": "linear",
                    "generation": generation,
                    "cohort": cohort,
                    "seed": 0,
                    "selection_rate_ratio_q1_q4": 2.0,
                    "overall_talent_loss": 0.5,
                    "regret": 0.2,
                }
            )

    rows.append(rows[0].copy())

    with pytest.raises(ValueError, match="duplicate cohort records"):
        run_rq2.summarize_paired_generation_differences(pd.DataFrame(rows))
