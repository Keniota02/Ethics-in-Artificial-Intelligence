"""Tests for RQ3 mitigation strategies."""

import numpy as np
import pandas as pd
import pytest

from rae.mitigations import (
    BioBanding,
    BirthQuarterQuota,
    RelativeAgeAdjusted,
    RotatingSlots,
    allocate,
    select_by_groups,
)
from rae.selectors import PerformanceSelector, StageContext, choose


def create_context(
    scores,
    birth_position=None,
    birth_quarter=None,
    maturity=None,
    stage=0,
    n_stages=3,
    selection_seed=None,
):
    """Create a stage context for mitigation tests."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)

    if birth_position is None:
        birth_position = np.linspace(0.0, 1.0, n, endpoint=False)

    if birth_quarter is None:
        birth_quarter = np.tile([1, 2, 3, 4], n // 4 + 1)[:n]

    if maturity is None:
        maturity = np.linspace(-1.0, 1.0, n)

    return StageContext(
        stage=stage,
        n_stages=n_stages,
        candidates=pd.DataFrame(
            {
                "athlete_id": np.arange(n),
                "birth_position": birth_position,
                "birth_quarter": birth_quarter,
                "maturity": maturity,
            }
        ),
        history=np.tile(scores, (stage + 1, 1)),
        judgement_noise=np.zeros(n),
        selection_rng=(
            np.random.default_rng(selection_seed) if selection_seed is not None else None
        ),
    )


def test_allocate_proportionally():
    """Slots must be allocated in proportion to group capacities."""
    result = allocate(np.array([10, 20, 10]), total=8)

    np.testing.assert_array_equal(result, [2, 4, 2])


def test_allocate_uses_stable_largest_remainder_ties():
    """Equal fractional remainders must preserve group order."""
    result = allocate(np.array([1, 1, 1]), total=2)

    np.testing.assert_array_equal(result, [1, 1, 0])


@pytest.mark.parametrize(
    ("capacity", "total"),
    [
        (np.array([1, 2]), 4),
        (np.array([-1, 2]), 1),
        (np.array([1.0, 2.0]), 1),
    ],
)
def test_allocate_rejects_invalid_capacity_or_total(capacity, total):
    """Invalid capacity or impossible allocation must be rejected."""
    with pytest.raises((TypeError, ValueError)):
        allocate(capacity, total)


def test_select_by_groups_reserves_proportional_slots():
    """Full reservation must select the same number per equally sized group."""
    groups = np.repeat(np.arange(1, 5), 4)
    scores = np.arange(16, 0, -1, dtype=float)

    selected = select_by_groups(scores, groups, k=8, share=1.0)

    counts = np.bincount(groups[selected], minlength=5)[1:]

    np.testing.assert_array_equal(counts, [2, 2, 2, 2])


def test_select_by_groups_zero_share_matches_global_top_k():
    """Zero reservation must reduce to ordinary score-based top-k."""
    scores = np.array([1.0, 5.0, 3.0, 4.0])
    groups = np.array([1, 2, 1, 2])

    selected = select_by_groups(scores, groups, k=2, share=0.0)

    np.testing.assert_array_equal(selected, [1, 3])


def test_relative_age_adjustment_zero_strength_preserves_scores():
    """Zero adjustment strength must preserve the base scores."""
    context = create_context(
        scores=[4.0, 3.0, 2.0, 1.0],
    )

    base = PerformanceSelector().scores(context)
    adjusted = RelativeAgeAdjusted(
        PerformanceSelector(),
        strength=0.0,
    ).scores(context)

    np.testing.assert_allclose(adjusted, base)


def test_relative_age_adjustment_removes_linear_birth_position_trend():
    """Full adjustment must remove the within-pool linear score trend."""
    positions = np.linspace(0.0, 1.0, 20)
    scores = 10.0 - 4.0 * positions

    context = create_context(
        scores=scores,
        birth_position=positions,
    )

    adjusted = RelativeAgeAdjusted(
        PerformanceSelector(),
        strength=1.0,
    ).scores(context)

    slope = np.polyfit(positions, adjusted, deg=1)[0]

    assert abs(slope) < 1e-10


def test_relative_age_adjustment_requires_birth_position():
    """The strategy must reject contexts without birth-position information."""
    context = create_context(scores=[1.0, 2.0, 3.0])

    context = StageContext(
        stage=context.stage,
        n_stages=context.n_stages,
        candidates=context.candidates.drop(columns="birth_position"),
        history=context.history,
        judgement_noise=context.judgement_noise,
    )

    with pytest.raises(ValueError):
        RelativeAgeAdjusted(PerformanceSelector()).scores(context)


def test_birth_quarter_quota_full_share_balances_quarters():
    """Full quota share must allocate slots proportionally by birth quarter."""
    quarters = np.repeat(np.arange(1, 5), 4)
    scores = np.arange(16, 0, -1, dtype=float)

    context = create_context(
        scores=scores,
        birth_quarter=quarters,
    )

    selector = BirthQuarterQuota(
        PerformanceSelector(),
        share=1.0,
    )

    selected = choose(selector, context, k=8)

    counts = np.bincount(quarters[selected], minlength=5)[1:]

    np.testing.assert_array_equal(counts, [2, 2, 2, 2])


def test_birth_quarter_quota_zero_share_matches_base_selector():
    """Zero quota share must preserve ordinary top-k selection."""
    context = create_context(scores=[4.0, 3.0, 2.0, 1.0])

    expected = choose(PerformanceSelector(), context, k=2)
    actual = choose(
        BirthQuarterQuota(PerformanceSelector(), share=0.0),
        context,
        k=2,
    )

    np.testing.assert_array_equal(actual, expected)


def test_bio_banding_reserves_slots_across_maturity_bands():
    """Full bio-banding share must allocate slots across all maturity bands."""
    maturity = np.arange(12, dtype=float)
    scores = np.arange(12, 0, -1, dtype=float)

    context = create_context(
        scores=scores,
        maturity=maturity,
    )

    selector = BioBanding(
        PerformanceSelector(),
        n_bands=3,
        estimate_sd=0.0,
        share=1.0,
    )

    selected = choose(selector, context, k=6)

    rank = np.argsort(np.argsort(maturity, kind="stable"), kind="stable")
    bands = rank * 3 // len(maturity)
    counts = np.bincount(bands[selected], minlength=3)

    np.testing.assert_array_equal(counts, [2, 2, 2])


def test_bio_banding_with_noise_is_reproducible():
    """Equal selection RNG seeds must reproduce noisy maturity bands."""
    maturity = np.linspace(-1.0, 1.0, 40)
    scores = np.linspace(1.0, 0.0, 40)

    first = create_context(
        scores,
        maturity=maturity,
        selection_seed=42,
    )
    second = create_context(
        scores,
        maturity=maturity,
        selection_seed=42,
    )

    selector = BioBanding(
        PerformanceSelector(),
        n_bands=3,
        estimate_sd=0.5,
        share=1.0,
    )

    selected_first = choose(selector, first, k=12)
    selected_second = choose(selector, second, k=12)

    np.testing.assert_array_equal(selected_first, selected_second)


def test_bio_banding_requires_selection_rng_when_estimate_is_noisy():
    """Noisy maturity estimates require the dedicated selection RNG."""
    context = create_context(
        scores=[4.0, 3.0, 2.0, 1.0],
    )

    selector = BioBanding(
        PerformanceSelector(),
        estimate_sd=0.5,
    )

    with pytest.raises(ValueError, match="selection_rng"):
        choose(selector, context, k=2)


def test_rotating_slots_keeps_guaranteed_top_candidates():
    """The guaranteed portion must remain among the highest-scoring candidates."""
    context = create_context(
        scores=np.arange(8.0, 0.0, -1.0),
        selection_seed=42,
    )

    selector = RotatingSlots(
        PerformanceSelector(),
        share=0.5,
        window=1.0,
    )

    selected = choose(selector, context, k=4)

    assert len(selected) == 4
    assert len(np.unique(selected)) == 4
    assert {0, 1}.issubset(set(selected))


def test_rotating_slots_does_not_rotate_final_stage_by_default():
    """The final stage must use the base selector unless explicitly enabled."""
    scores = np.arange(8.0, 0.0, -1.0)
    context = create_context(
        scores=scores,
        stage=2,
        n_stages=3,
    )

    selected = choose(
        RotatingSlots(
            PerformanceSelector(),
            share=0.5,
            window=1.0,
        ),
        context,
        k=4,
    )

    np.testing.assert_array_equal(selected, [0, 1, 2, 3])


def test_rotating_slots_zero_share_matches_top_k_without_rng():
    """Zero rotation share must not require a random generator."""
    context = create_context(scores=[4.0, 3.0, 2.0, 1.0])

    selected = choose(
        RotatingSlots(
            PerformanceSelector(),
            share=0.0,
        ),
        context,
        k=2,
    )

    np.testing.assert_array_equal(selected, [0, 1])


def test_rotating_slots_requires_selection_rng_when_rotation_is_used():
    """A positive rotation share requires the dedicated selection RNG."""
    context = create_context(scores=[4.0, 3.0, 2.0, 1.0])

    with pytest.raises(ValueError, match="selection_rng"):
        choose(
            RotatingSlots(
                PerformanceSelector(),
                share=0.5,
            ),
            context,
            k=2,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"share": -0.1},
        {"share": 1.1},
        {"share": np.nan},
    ],
)
def test_mitigations_reject_invalid_shares(kwargs):
    """Mitigation slot shares must be finite and between zero and one."""
    with pytest.raises(ValueError):
        BirthQuarterQuota(PerformanceSelector(), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_bands": 0},
        {"n_bands": 1.5},
        {"estimate_sd": -0.1},
        {"estimate_sd": np.nan},
    ],
)
def test_bio_banding_rejects_invalid_parameters(kwargs):
    """Bio-banding parameters must be valid."""
    with pytest.raises((TypeError, ValueError)):
        BioBanding(PerformanceSelector(), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strength": -0.1},
        {"strength": np.nan},
    ],
)
def test_relative_age_adjustment_rejects_invalid_strength(kwargs):
    """Relative-age adjustment strength must be finite and non-negative."""
    with pytest.raises(ValueError):
        RelativeAgeAdjusted(PerformanceSelector(), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": -0.1},
        {"window": np.nan},
        {"at_final_stage": 1},
    ],
)
def test_rotating_slots_rejects_invalid_parameters(kwargs):
    """Rotation parameters must be valid."""
    with pytest.raises((TypeError, ValueError)):
        RotatingSlots(PerformanceSelector(), **kwargs)
