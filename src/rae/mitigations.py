"""Mitigation strategies for the Relative Age Effect (RQ3).

Each strategy wraps a score-based selector and either adjusts its scores
or changes how the available selection slots are allocated.
"""

from dataclasses import dataclass

import numpy as np

from rae.selectors import ScoredSelector, StageContext


def _validate_real(name: str, value: float, minimum: float = 0.0) -> float:
    """Validate a finite numeric parameter and return it as a float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a numeric value.")

    value = float(value)

    if not np.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}.")

    return value


def _validate_share(value: float, name: str = "share") -> float:
    """Validate a selection share between zero and one."""
    value = _validate_real(name, value)

    if value > 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")

    return value


def _validate_base(base: ScoredSelector) -> None:
    """Require a base selector that provides candidate scores."""
    if not callable(getattr(base, "scores", None)):
        raise TypeError("base must implement a callable scores(context) method.")


def _get_scores(base: ScoredSelector, context: StageContext) -> np.ndarray:
    """Return and validate one finite score per candidate."""
    scores = np.asarray(base.scores(context), dtype=float)

    if scores.shape != (len(context.candidates),):
        raise ValueError("base selector must return exactly one score per candidate.")

    if not np.isfinite(scores).all():
        raise ValueError("base selector scores must contain only finite values.")

    return scores


def _validate_k(k: int, n_candidates: int) -> int:
    """Validate a selection size."""
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")

    if not 1 <= k <= n_candidates:
        raise ValueError("k must be between 1 and the candidate count.")

    return int(k)


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Return positions of the k highest scores, resolving ties stably."""
    k = _validate_k(k, len(scores))
    return np.argsort(-scores, kind="stable")[:k]


def _selection_rng(context: StageContext) -> np.random.Generator:
    """Get the independent random generator used by selection strategies."""
    if context.selection_rng is None:
        raise ValueError(
            "this selection strategy requires context.selection_rng; "
            "run it through simulate_pipeline or provide a generator."
        )

    return context.selection_rng


def allocate(capacity: np.ndarray, total: int) -> np.ndarray:
    """Allocate slots proportionally using the largest-remainder method.

    No group receives more slots than its available capacity.
    Ties in fractional remainders preserve group order.
    """
    capacity = np.asarray(capacity)

    if capacity.ndim != 1 or not np.issubdtype(capacity.dtype, np.integer):
        raise TypeError("capacity must be a one-dimensional array of integers.")

    if (capacity < 0).any():
        raise ValueError("capacity must be non-negative.")

    if isinstance(total, (bool, np.bool_)) or not isinstance(total, (int, np.integer)):
        raise TypeError("total must be an integer.")

    total = int(total)

    if total < 0:
        raise ValueError("total must be non-negative.")

    available = int(capacity.sum())

    if total > available:
        raise ValueError("cannot allocate more slots than available capacity.")

    if total == 0:
        return np.zeros(capacity.size, dtype=int)

    if available == 0:
        raise ValueError("cannot allocate slots to empty groups.")

    exact = capacity / available * total
    slots = np.floor(exact).astype(int)

    remaining = total - int(slots.sum())
    order = np.argsort(-(exact - slots), kind="stable")

    for group in order:
        if remaining == 0:
            break

        if slots[group] < capacity[group]:
            slots[group] += 1
            remaining -= 1

    if remaining != 0:
        raise RuntimeError("slot allocation did not reach the requested total.")

    return slots


def select_by_groups(
    scores: np.ndarray,
    groups: np.ndarray,
    k: int,
    share: float,
) -> np.ndarray:
    """Reserve a share of slots proportionally across groups.

    Reserved slots are filled by the best-scoring members of each group.
    Remaining slots are filled by the best-scoring candidates not already
    selected.
    """
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)

    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("scores must be a one-dimensional finite array.")

    if groups.ndim != 1 or groups.size != scores.size:
        raise ValueError("groups must contain one label per score.")

    if not np.issubdtype(groups.dtype, np.integer):
        raise TypeError("group labels must be integers.")

    k = _validate_k(k, scores.size)
    share = _validate_share(share)

    reserved_count = round(share * k)
    labels, inverse, counts = np.unique(
        groups,
        return_inverse=True,
        return_counts=True,
    )

    group_slots = allocate(counts, reserved_count)
    reserved_positions = []

    for group_index, slots in enumerate(group_slots):
        if slots == 0:
            continue

        members = np.flatnonzero(inverse == group_index)
        local_order = np.argsort(-scores[members], kind="stable")
        reserved_positions.extend(members[local_order[:slots]])

    reserved = np.asarray(reserved_positions, dtype=int)

    reserved_mask = np.zeros(scores.size, dtype=bool)
    reserved_mask[reserved] = True

    remaining_positions = np.flatnonzero(~reserved_mask)
    remaining_count = k - reserved_count

    if remaining_count:
        remaining_order = np.argsort(
            -scores[remaining_positions],
            kind="stable",
        )
        additional = remaining_positions[remaining_order[:remaining_count]]
        return np.concatenate((reserved, additional))

    return reserved


@dataclass(frozen=True)
class RelativeAgeAdjusted:
    """Subtract a fraction of the score trend associated with birth position.

    The trend is estimated by ordinary least squares within the current pool.
    A strength of one removes the linear association between score and
    birth position, when the latter has non-zero variance.
    """

    base: ScoredSelector
    strength: float = 1.0

    def __post_init__(self) -> None:
        _validate_base(self.base)
        object.__setattr__(
            self,
            "strength",
            _validate_real("strength", self.strength),
        )

    def scores(self, context: StageContext) -> np.ndarray:
        """Return scores corrected for their linear birth-position trend."""
        scores = _get_scores(self.base, context)

        if "birth_position" not in context.candidates.columns:
            raise ValueError("candidates must contain 'birth_position'.")

        try:
            birth_position = context.candidates["birth_position"].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError("birth_position must be numeric.") from exc

        if not np.isfinite(birth_position).all():
            raise ValueError("birth_position must contain only finite values.")

        centred = birth_position - birth_position.mean()
        variance = centred @ centred

        if variance == 0.0 or self.strength == 0.0:
            return scores

        slope = centred @ (scores - scores.mean()) / variance

        return scores - self.strength * slope * centred


@dataclass(frozen=True)
class BirthQuarterQuota:
    """Reserve a share of selection slots proportionally by birth quarter."""

    base: ScoredSelector
    share: float = 1.0

    def __post_init__(self) -> None:
        _validate_base(self.base)
        object.__setattr__(self, "share", _validate_share(self.share))

    def scores(self, context: StageContext) -> np.ndarray:
        """Return the base selector scores."""
        return _get_scores(self.base, context)

    def select(self, context: StageContext, k: int) -> np.ndarray:
        """Select candidates using proportional birth-quarter reservations."""
        if "birth_quarter" not in context.candidates.columns:
            raise ValueError("candidates must contain 'birth_quarter'.")

        quarters = context.candidates["birth_quarter"].to_numpy()

        if not np.isin(quarters, [1, 2, 3, 4]).all():
            raise ValueError("birth_quarter values must be between 1 and 4.")

        return select_by_groups(
            self.scores(context),
            quarters.astype(int),
            k,
            self.share,
        )


@dataclass(frozen=True)
class BioBanding:
    """Reserve selection slots across bands of estimated biological maturity.

    The maturity estimate is the simulated maturity value plus independent
    measurement noise. A new estimate is drawn at every selection stage.
    """

    base: ScoredSelector
    n_bands: int = 3
    estimate_sd: float = 0.5
    share: float = 1.0

    def __post_init__(self) -> None:
        _validate_base(self.base)
        object.__setattr__(self, "share", _validate_share(self.share))
        object.__setattr__(
            self,
            "estimate_sd",
            _validate_real("estimate_sd", self.estimate_sd),
        )

        if isinstance(self.n_bands, (bool, np.bool_)) or not isinstance(
            self.n_bands, (int, np.integer)
        ):
            raise TypeError("n_bands must be an integer.")

        if self.n_bands < 1:
            raise ValueError("n_bands must be at least one.")

    def scores(self, context: StageContext) -> np.ndarray:
        """Return the base selector scores."""
        return _get_scores(self.base, context)

    def select(self, context: StageContext, k: int) -> np.ndarray:
        """Select candidates using estimated-maturity bands."""
        if "maturity" not in context.candidates.columns:
            raise ValueError("candidates must contain 'maturity'.")

        try:
            maturity = context.candidates["maturity"].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError("maturity must be numeric.") from exc

        if not np.isfinite(maturity).all():
            raise ValueError("maturity must contain only finite values.")

        estimate = maturity.copy()

        if self.estimate_sd > 0.0:
            estimate += self.estimate_sd * _selection_rng(context).standard_normal(len(estimate))

        rank = np.argsort(np.argsort(estimate, kind="stable"), kind="stable")
        bands = rank * self.n_bands // len(estimate)

        return select_by_groups(
            self.scores(context),
            bands.astype(int),
            k,
            self.share,
        )


@dataclass(frozen=True)
class RotatingSlots:
    """Randomly rotate a share of development-stage slots near the cut-off.

    The candidates considered for rotation are the next ``window * k``
    athletes below the guaranteed slots, including the slots being rotated.
    By default, the final stage is not rotated.
    """

    base: ScoredSelector
    share: float = 0.2
    window: float = 1.0
    at_final_stage: bool = False

    def __post_init__(self) -> None:
        _validate_base(self.base)
        object.__setattr__(self, "share", _validate_share(self.share))
        object.__setattr__(
            self,
            "window",
            _validate_real("window", self.window),
        )

        if not isinstance(self.at_final_stage, (bool, np.bool_)):
            raise TypeError("at_final_stage must be a boolean.")

    def scores(self, context: StageContext) -> np.ndarray:
        """Return the base selector scores."""
        return _get_scores(self.base, context)

    def select(self, context: StageContext, k: int) -> np.ndarray:
        """Select guaranteed top candidates and randomly rotate remaining slots."""
        scores = self.scores(context)
        k = _validate_k(k, len(scores))

        is_final_stage = context.stage == context.n_stages - 1

        if is_final_stage and not self.at_final_stage:
            return _top_k(scores, k)

        rotating_count = round(self.share * k)

        if rotating_count == 0:
            return _top_k(scores, k)

        order = np.argsort(-scores, kind="stable")

        guaranteed = order[: k - rotating_count]
        candidate_end = min(
            len(scores),
            k + round(self.window * k),
        )
        rotation_pool = order[k - rotating_count : candidate_end]

        rotating = _selection_rng(context).choice(
            rotation_pool,
            size=rotating_count,
            replace=False,
        )

        return np.concatenate((guaranteed, rotating))
