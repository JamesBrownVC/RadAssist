"""
RECIST 1.1 classification and lesion matching logic.

This module contains the core clinical algorithms:
- Diameter-based lesion matching (greedy and optimal Hungarian)
- Confidence scoring for lesion matches
- True new lesion detection with T-2 correction
- RECIST 1.1 response classification (CR / PD / PR / SD)

References:
    Eisenhauer et al. "New response evaluation criteria in solid tumours:
    Revised RECIST guideline (version 1.1)." European Journal of Cancer 45.2
    (2009): 228-247.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from radassist.rules import RECIST_V1_1, RecistRuleset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Match result
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    """Result of lesion matching between two time points.

    Attributes:
        matched_pairs:    List of (prior_diameter, current_diameter) pairs.
        unmatched_current: Current lesion diameters that could not be matched.
        confidences:      0.0–1.0 confidence score per matched pair.
                          1.0 = identical diameters, 0.0 = at tolerance boundary.
    """

    matched_pairs: List[Tuple[float, float]] = field(default_factory=list)
    unmatched_current: List[float] = field(default_factory=list)
    confidences: List[float] = field(default_factory=list)

    @property
    def unmatched_diameters(self) -> List[float]:
        """Alias for backward compatibility."""
        return self.unmatched_current


# ---------------------------------------------------------------------------
# Greedy matching (legacy)
# ---------------------------------------------------------------------------

def match_by_diameter_greedy(
    prior: List[float],
    current: List[float],
    tolerance_mm: float | None = None,
    *,
    ruleset: RecistRuleset = RECIST_V1_1,
) -> List[float]:
    """Match current lesions to prior lesions by nearest diameter (greedy).

    Uses a greedy nearest-neighbour algorithm: for each current lesion (sorted
    ascending), find the closest unmatched prior lesion within *tolerance_mm*.
    Any current lesion that cannot be matched is returned as unmatched.

    Args:
        prior: Diameters (mm) of lesions from the prior time point.
        current: Diameters (mm) of lesions from the current time point.
        tolerance_mm: Maximum diameter difference to consider a match.
            If None, uses ruleset default.
        ruleset: RECIST ruleset providing default tolerance.

    Returns:
        List of current lesion diameters that could not be matched to any
        prior lesion.
    """
    tol = tolerance_mm if tolerance_mm is not None else ruleset.match_tolerance_mm
    prior_remaining = prior[:]
    unmatched_current: List[float] = []

    for c in sorted(current):
        if not prior_remaining:
            unmatched_current.append(c)
            continue

        j = min(range(len(prior_remaining)), key=lambda i: abs(prior_remaining[i] - c))
        if abs(prior_remaining[j] - c) <= tol:
            prior_remaining.pop(j)
        else:
            unmatched_current.append(c)

    return unmatched_current


# ---------------------------------------------------------------------------
# Hungarian (optimal) matching
# ---------------------------------------------------------------------------

def match_by_diameter_optimal(
    prior: List[float],
    current: List[float],
    tolerance_mm: float | None = None,
    *,
    ruleset: RecistRuleset = RECIST_V1_1,
) -> MatchResult:
    """Globally optimal lesion matching using the Hungarian algorithm.

    Builds a cost matrix of pairwise diameter differences and finds the
    assignment minimising total cost via ``scipy.optimize.linear_sum_assignment``.
    Any assignment whose cost exceeds *tolerance_mm* is treated as unmatched.

    Args:
        prior: Diameters (mm) from the prior time point.
        current: Diameters (mm) from the current time point.
        tolerance_mm: Maximum diameter difference to accept a match.
            If None, uses ruleset default.
        ruleset: RECIST ruleset providing default tolerance.

    Returns:
        MatchResult with matched pairs, unmatched current lesions, and
        per-pair confidence scores.
    """
    tol = tolerance_mm if tolerance_mm is not None else ruleset.match_tolerance_mm

    if not prior or not current:
        return MatchResult(
            matched_pairs=[],
            unmatched_current=list(current),
            confidences=[],
        )

    n_prior = len(prior)
    n_current = len(current)

    # Build cost matrix: rows = prior, cols = current
    cost = np.zeros((n_prior, n_current))
    for i, p in enumerate(prior):
        for j, c in enumerate(current):
            cost[i, j] = abs(p - c)

    # Solve optimal assignment
    row_idx, col_idx = linear_sum_assignment(cost)

    matched_pairs: List[Tuple[float, float]] = []
    confidences: List[float] = []
    matched_current_indices: set[int] = set()

    for r, c_idx in zip(row_idx, col_idx):
        diff = cost[r, c_idx]
        if diff <= tol:
            matched_pairs.append((prior[r], current[c_idx]))
            # Confidence: 1.0 at zero diff, 0.0 at tolerance boundary
            conf = max(0.0, 1.0 - diff / tol) if tol > 0 else (1.0 if diff == 0 else 0.0)
            confidences.append(round(conf, 4))
            matched_current_indices.add(c_idx)

    unmatched = [current[j] for j in range(n_current) if j not in matched_current_indices]

    return MatchResult(
        matched_pairs=matched_pairs,
        unmatched_current=unmatched,
        confidences=confidences,
    )


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

def match_by_diameter(
    prior: List[float],
    current: List[float],
    tolerance_mm: float | None = None,
    *,
    method: str = "optimal",
    ruleset: RecistRuleset = RECIST_V1_1,
) -> List[float]:
    """Match current lesions to prior by diameter.

    Dispatcher that supports both greedy and optimal (Hungarian) matching.
    Returns only the unmatched current diameters for backward compatibility.

    For full match details including confidence scores, call
    ``match_by_diameter_optimal`` directly.

    Args:
        prior: Diameters from the prior time point.
        current: Diameters from the current time point.
        tolerance_mm: Max diameter difference (mm).
        method: ``"optimal"`` (Hungarian) or ``"greedy"`` (legacy).
        ruleset: RECIST ruleset for defaults.

    Returns:
        List of unmatched current lesion diameters.
    """
    if method == "greedy":
        return match_by_diameter_greedy(prior, current, tolerance_mm, ruleset=ruleset)

    result = match_by_diameter_optimal(prior, current, tolerance_mm, ruleset=ruleset)
    return result.unmatched_current


# ---------------------------------------------------------------------------
# True new lesion detection
# ---------------------------------------------------------------------------

def detect_true_new_lesions(
    t2: List[float],
    t1: List[float],
    t_current: List[float],
    tolerance_mm: float | None = None,
    *,
    ruleset: RecistRuleset = RECIST_V1_1,
) -> Tuple[List[float], List[float]]:
    """Identify truly new lesions using T-2 correction.

    A lesion in the current scan that is unmatched against T-1 could be:
    - A *true* new lesion (never seen before), or
    - A *reappeared* lesion (present at T-2 but absent at T-1).

    This distinction is clinically significant because only true new lesions
    trigger automatic Progressive Disease classification.

    Args:
        t2: Diameters (mm) from the T-2 time point.
        t1: Diameters (mm) from the T-1 time point.
        t_current: Diameters (mm) from the current time point.
        tolerance_mm: Matching tolerance in mm.
        ruleset: RECIST ruleset for defaults.

    Returns:
        Tuple of (true_new, reappeared) lesion diameter lists.
    """
    tol = tolerance_mm if tolerance_mm is not None else ruleset.match_tolerance_mm
    unmatched_vs_t1 = match_by_diameter(t1, t_current, tol, ruleset=ruleset)

    true_new: List[float] = []
    reappeared: List[float] = []

    for lesion in unmatched_vs_t1:
        existed_in_t2 = any(abs(lesion - d) <= tol for d in t2)
        if existed_in_t2:
            reappeared.append(lesion)
        else:
            true_new.append(lesion)

    return true_new, reappeared


# ---------------------------------------------------------------------------
# RECIST classification
# ---------------------------------------------------------------------------

def _pct_change(current: float, reference: float) -> float | None:
    """Compute percentage change from reference to current value."""
    if reference is None or reference <= 0:
        return None
    return 100.0 * (current - reference) / reference


def compute_recist(
    baseline_targets: List[float],
    history_sods: List[float],
    current_targets: List[float],
    true_new_count: int,
    non_target_progression: bool,
    *,
    ruleset: RecistRuleset = RECIST_V1_1,
) -> Tuple[str, str]:
    """Classify tumour response according to RECIST 1.1 criteria.

    Evaluation order (first matching rule wins):
        1. CR — all target lesions resolved (SOD = 0) with no new lesions
        2. PD — true new lesion detected
        3. PD — unequivocal non-target progression
        4. PD — >=20% increase from nadir AND >=5 mm absolute increase
        5. PR — >=30% decrease from baseline
        6. SD — none of the above

    Args:
        baseline_targets: Diameters (mm) of target lesions at baseline.
        history_sods: List of historical Sum of Diameters values (mm).
        current_targets: Diameters (mm) of target lesions at current scan.
        true_new_count: Number of truly new lesions detected.
        non_target_progression: Whether unequivocal non-target progression
            was reported.
        ruleset: RECIST ruleset with classification thresholds.

    Returns:
        Tuple of (category, reason) where category is one of
        "CR", "PD", "PR", "SD".
    """
    sod_base = sum(baseline_targets) if baseline_targets else None
    sod_cur = sum(current_targets) if current_targets else 0.0
    sod_nadir = min(history_sods) if history_sods else sod_base

    pct_base = _pct_change(sod_cur, sod_base) if sod_cur is not None else None
    pct_nadir = _pct_change(sod_cur, sod_nadir) if sod_cur is not None else None
    abs_inc = (sod_cur - sod_nadir) if sod_cur is not None and sod_nadir else None

    logger.debug(
        "RECIST inputs: sod_base=%.1f, sod_cur=%.1f, sod_nadir=%.1f, "
        "pct_base=%.1f%%, pct_nadir=%.1f%%, abs_inc=%.1f, "
        "new=%d, non_target=%s",
        sod_base or 0, sod_cur or 0, sod_nadir or 0,
        pct_base or 0, pct_nadir or 0, abs_inc or 0,
        true_new_count, non_target_progression,
    )

    # Rule 1: Complete Response — all target lesions gone, no new lesions
    if (
        sod_base is not None
        and sod_base > 0
        and sod_cur == 0.0
        and true_new_count == 0
        and not non_target_progression
    ):
        return "CR", "Complete response — all target lesions resolved"

    # Rule 2: True new lesions → PD
    if true_new_count > 0:
        return "PD", "True new lesion detected"

    # Rule 3: Non-target progression → PD
    if non_target_progression:
        return "PD", "Unequivocal non-target progression"

    # Rule 4: Size-based progression → PD
    if (
        pct_nadir is not None
        and pct_nadir >= ruleset.pd_pct_increase
        and abs_inc is not None
        and abs_inc >= ruleset.pd_abs_increase_mm
    ):
        return "PD", "Progression by size criteria"

    # Rule 5: Partial response → PR
    if pct_base is not None and pct_base <= ruleset.pr_pct_decrease:
        return "PR", "Partial response"

    # Rule 6: Stable disease
    return "SD", "Stable disease"
