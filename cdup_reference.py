from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence


def _stable_spread(ids: Sequence[str], indices: Sequence[int], budget: int, seed: int, group: str) -> list[int]:
    if not indices:
        if budget:
            raise ValueError("cannot allocate visits to an empty group")
        return [0] * len(ids)
    quotient, remainder = divmod(budget, len(indices))
    ordered = sorted(indices, key=lambda i: hashlib.sha256(f"{seed}:{group}:{ids[i]}".encode()).digest())
    counts = [0] * len(ids)
    for rank, index in enumerate(ordered):
        counts[index] = quotient + int(rank < remainder)
    return counts


def bottleneck_report(
    episodes: Sequence[Mapping[str, str]],
    stages: Sequence[str],
    *,
    threshold: float = 0.1,
) -> dict[str, object]:
    """Compute cumulative episode reach and first stage strictly below threshold.

    Each episode provides `furthest_stage`, the latest stage it reached including
    the final action. Stage order and names must be explicit and consistent.
    """
    if not episodes or not stages or len(stages) != len(set(stages)):
        raise ValueError("episodes and unique ordered stages must be non-empty")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between zero and one")
    indices = {stage: index for index, stage in enumerate(stages)}
    furthest = []
    for episode in episodes:
        stage = episode.get("furthest_stage")
        if stage not in indices:
            raise ValueError(f"unknown or missing furthest stage: {stage!r}")
        furthest.append(indices[stage])
    reach = [sum(end >= index for end in furthest) for index in range(len(stages))]
    cutoff = next((i for i, count in enumerate(reach) if count / len(episodes) < threshold), None)
    return {
        "stages": list(stages),
        "episodes": len(episodes),
        "reach_counts": reach,
        "reach_fractions": [count / len(episodes) for count in reach],
        "threshold": threshold,
        "bottleneck_index": cutoff,
        "bottleneck_stage": stages[cutoff] if cutoff is not None else None,
    }


def mark_bottleneck_states(
    states: Sequence[Mapping[str, object]], stages: Sequence[str], cutoff: int | None
) -> list[dict[str, object]]:
    """Mark all decision states from cutoff onward; no cutoff means no positives."""
    stage_index = {stage: index for index, stage in enumerate(stages)}
    if len(stage_index) != len(stages):
        raise ValueError("stages must be unique")
    marked = []
    for state in states:
        stage = state.get("stage")
        if stage not in stage_index:
            raise ValueError(f"unknown or missing state stage: {stage!r}")
        row = dict(state)
        row["bottleneck"] = cutoff is not None and stage_index[stage] >= cutoff
        marked.append(row)
    return marked


def allocate_visits(
    state_ids: Sequence[str],
    is_bottleneck: Sequence[bool],
    total_passes: int,
    *,
    ratio: int = 8,
    seed: int = 17,
) -> list[int]:
    """Allocate fixed training passes with a target κ ratio across two groups."""
    n = len(state_ids)
    if n == 0 or n != len(set(state_ids)):
        raise ValueError("state IDs must be non-empty and unique")
    if len(is_bottleneck) != n or any(type(flag) is not bool for flag in is_bottleneck):
        raise ValueError("one boolean bottleneck flag is required per state")
    if not isinstance(total_passes, int) or total_passes < n or ratio < 1:
        raise ValueError("total passes must cover every state and ratio must be positive")
    positive = [i for i, flag in enumerate(is_bottleneck) if flag]
    other = [i for i, flag in enumerate(is_bottleneck) if not flag]
    if not positive or not other:
        return _stable_spread(state_ids, list(range(n)), total_passes, seed, "uniform")
    positive_budget = round(total_passes * ratio * len(positive) / (ratio * len(positive) + len(other)))
    positive_budget = max(len(positive), min(positive_budget, total_passes - len(other)))
    a = _stable_spread(state_ids, positive, positive_budget, seed, "bottleneck")
    b = _stable_spread(state_ids, other, total_passes - positive_budget, seed, "other")
    return [x + y for x, y in zip(a, b)]
