"""Tests for the RQ3 experimental runner and paired analysis."""

import sys

import experiments.common as common
import experiments.run_rq3 as rq3
import pandas as pd
import pytest
from experiments.run_rq3 import (
    BASE_ML,
    BASE_SCOUT,
    METRICS,
    MITIGATIONS,
    run,
    summarize_paired_differences,
    summarize_rq3_results,
)


@pytest.fixture(scope="module")
def rq3_results():
    """Run one small RQ3 experiment shared by all tests in this module."""
    return run(
        n_seeds=1,
        model_kind="linear",
        n_athletes=400,
    )


def test_rq3_returns_complete_experimental_grid(rq3_results):
    """Each seed and exposure must include all bases and mitigation variants."""
    results = rq3_results

    expected_rows = 2 * (1 + 2 * len(MITIGATIONS))

    assert len(results) == expected_rows
    assert set(results["exposure_weight"]) == {0.0, 1.0}
    assert set(results["base"]) == {"oracle", BASE_SCOUT, BASE_ML}
    assert set(results["mitigation"]) == set(MITIGATIONS)

    assert not results.duplicated(["exposure_weight", "seed", "base", "mitigation"]).any()


def test_rq3_contains_one_baseline_per_base_and_condition(rq3_results):
    """Each base selector must have exactly one unmitigated result."""
    baseline = rq3_results.loc[
        (rq3_results["base"] != "oracle") & (rq3_results["mitigation"] == "none")
    ]

    assert len(baseline) == 4
    assert set(baseline["base"]) == {BASE_SCOUT, BASE_ML}
    assert set(baseline["exposure_weight"]) == {0.0, 1.0}


def test_rq3_records_the_ml_training_configuration(rq3_results):
    """The ML base must use later performance and birth information."""
    ml_rows = rq3_results.loc[rq3_results["base"] == BASE_ML]

    assert set(ml_rows["training_regime"]) == {"later_performance"}
    assert set(ml_rows["birth_info"]) == {"yes"}
    assert set(ml_rows["model_kind"]) == {"linear"}


def test_rq3_summary_contains_all_metrics_for_each_condition(rq3_results):
    """Summary output must contain one row per condition and metric."""
    summary = summarize_rq3_results(rq3_results)

    assert len(summary) == len(rq3_results) * len(METRICS)
    assert set(summary["metric"]) == set(METRICS)
    assert (summary["n_seeds"] == 1).all()


def test_rq3_paired_differences_use_the_unmitigated_baseline(rq3_results):
    """Paired differences must equal mitigation minus baseline within seed."""
    paired = summarize_paired_differences(rq3_results)

    expected_rows = 2 * 2 * (len(MITIGATIONS) - 1) * len(METRICS)

    assert len(paired) == expected_rows
    assert set(paired["base"]) == {BASE_SCOUT, BASE_ML}
    assert set(paired["metric"]) == set(METRICS)
    assert (paired["n_pairs"] == 1).all()

    exposure = 0.0
    base = BASE_SCOUT
    mitigation = "RA-adjusted 0.5"
    metric = "talent_loss_q4"

    baseline_value = rq3_results.loc[
        (rq3_results["exposure_weight"] == exposure)
        & (rq3_results["base"] == base)
        & (rq3_results["mitigation"] == "none"),
        metric,
    ].iloc[0]

    mitigation_value = rq3_results.loc[
        (rq3_results["exposure_weight"] == exposure)
        & (rq3_results["base"] == base)
        & (rq3_results["mitigation"] == mitigation),
        metric,
    ].iloc[0]

    actual_difference = paired.loc[
        (paired["exposure_weight"] == exposure)
        & (paired["base"] == base)
        & (paired["mitigation"] == mitigation)
        & (paired["metric"] == metric),
        "mean_difference",
    ].iloc[0]

    assert actual_difference == pytest.approx(mitigation_value - baseline_value)


def test_rq3_rejects_invalid_experiment_parameters():
    """The runner must reject invalid seed counts, cohort sizes and models."""
    with pytest.raises(ValueError):
        run(n_seeds=0, n_athletes=400)

    with pytest.raises(ValueError):
        run(n_seeds=1, n_athletes=0)

    with pytest.raises(ValueError):
        run(n_seeds=1, model_kind="invalid", n_athletes=400)

    with pytest.raises(TypeError):
        run(n_seeds=True, n_athletes=400)


def test_rq3_csv_dimensions(rq3_results):
    """Summary and paired CSVs must have the expected number of rows."""
    summary = rq3.summarize_rq3_results(rq3_results)
    paired = rq3.summarize_paired_differences(rq3_results)

    # 2 exposure settings * 19 conditions * 6 metrics.
    assert len(summary) == 228

    # 2 exposure settings * 2 bases * 8 mitigations * 6 metrics.
    assert len(paired) == 192


def test_analyze_existing_reuses_raw_results(
    rq3_results,
    tmp_path,
    monkeypatch,
):
    """The CLI must analyze existing results without rerunning simulations."""
    monkeypatch.setattr(common, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(rq3, "RESULTS_DIR", tmp_path)

    raw_path = tmp_path / "rq3_runs_linear.csv"
    rq3_results.to_csv(raw_path, index=False)

    def unexpected_run(*args, **kwargs):
        pytest.fail("The simulation must not run with --analyze-existing.")

    monkeypatch.setattr(rq3, "run", unexpected_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_rq3", "--model", "linear", "--analyze-existing"],
    )

    rq3.main()

    assert (tmp_path / "rq3_summary_linear.csv").exists()
    assert (tmp_path / "rq3_paired_differences_linear.csv").exists()

    summary = pd.read_csv(tmp_path / "rq3_summary_linear.csv")
    paired = pd.read_csv(tmp_path / "rq3_paired_differences_linear.csv")

    assert len(summary) == 228
    assert len(paired) == 192
