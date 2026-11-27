"""Tests for retraining across successive independent cohorts."""

import pandas as pd
import pytest

from rae.config import SimConfig
from rae.generations import run_generations


@pytest.fixture
def small_config():
    """Return a small configuration suitable for generation tests."""
    return SimConfig(
        n_athletes=400,
        stage_fractions=(0.5, 0.25),
        dropout_unselected=0.0,
    )


@pytest.mark.parametrize("regime", ["decisions", "later_performance"])
def test_run_generations_trains_and_evaluates_each_generation(
    small_config,
    regime,
):
    """Each generation must contain the requested number of independent cohorts."""
    result = run_generations(
        small_config,
        regime=regime,
        use_birth_info=False,
        model_kind="linear",
        n_generations=1,
        cohorts_per_generation=2,
        seed=17,
    )

    assert len(result) == 4
    assert result["generation"].tolist() == [0, 0, 1, 1]
    assert result["cohort"].tolist() == [0, 1, 0, 1]
    assert (result["stage"] == small_config.n_stages - 1).all()
    assert (result["seed"] == 17).all()

    expected_metrics = {
        "selection_rate_ratio_q1_q4",
        "overall_talent_loss",
        "talent_loss_q4",
        "equal_opportunity_gap",
        "mean_selected_talent",
        "regret",
    }

    assert expected_metrics.issubset(result.columns)


def test_run_generations_is_reproducible(small_config):
    """The same configuration and seed must reproduce identical results."""
    kwargs = {
        "regime": "decisions",
        "use_birth_info": False,
        "model_kind": "linear",
        "n_generations": 1,
        "cohorts_per_generation": 2,
        "seed": 23,
    }

    first = run_generations(small_config, **kwargs)
    second = run_generations(small_config, **kwargs)

    pd.testing.assert_frame_equal(first, second)


def test_zero_generations_returns_only_historical_cohorts(small_config):
    """With zero retraining steps, only generation 0 should be evaluated."""
    result = run_generations(
        small_config,
        regime="decisions",
        use_birth_info=False,
        n_generations=0,
        cohorts_per_generation=2,
        seed=5,
    )

    assert len(result) == 2
    assert set(result["generation"]) == {0}


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    [
        ({"n_generations": -1}, ValueError),
        ({"cohorts_per_generation": 0}, ValueError),
        ({"seed": -1}, ValueError),
        ({"n_generations": 1.5}, TypeError),
        ({"use_birth_info": 1}, TypeError),
        ({"regime": "unknown"}, ValueError),
        ({"model_kind": "unknown"}, ValueError),
    ],
)
def test_invalid_parameters_are_rejected(small_config, kwargs, exception):
    """Invalid generation settings must fail before running simulations."""
    arguments = {
        "regime": "decisions",
        "use_birth_info": False,
        "n_generations": 1,
        "cohorts_per_generation": 2,
        "seed": 0,
    }
    arguments.update(kwargs)

    with pytest.raises(exception):
        run_generations(small_config, **arguments)
