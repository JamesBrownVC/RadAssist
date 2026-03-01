"""Unit tests for radassist.recist — RECIST classification and lesion matching."""

import pytest

from radassist.recist import (
    MatchResult,
    compute_recist,
    detect_true_new_lesions,
    match_by_diameter,
    match_by_diameter_greedy,
    match_by_diameter_optimal,
)
from radassist.rules import RECIST_V1_1, RecistRuleset


# =========================================================================
# match_by_diameter (backward-compatible dispatcher)
# =========================================================================

class TestMatchByDiameter:
    """Tests for the unified matching dispatcher."""

    def test_perfect_match_returns_no_unmatched(self):
        prior = [10.0, 20.0, 30.0]
        current = [10.0, 20.0, 30.0]
        assert match_by_diameter(prior, current) == []

    def test_match_within_tolerance(self):
        prior = [10.0, 20.0]
        current = [11.0, 19.0]  # both within 5mm tolerance
        assert match_by_diameter(prior, current) == []

    def test_unmatched_current_lesion(self):
        prior = [10.0]
        current = [10.0, 25.0]
        unmatched = match_by_diameter(prior, current)
        assert unmatched == [25.0]

    def test_no_prior_lesions(self):
        unmatched = match_by_diameter([], [5.0, 10.0])
        assert unmatched == [5.0, 10.0]

    def test_no_current_lesions(self):
        unmatched = match_by_diameter([10.0, 20.0], [])
        assert unmatched == []

    def test_both_empty(self):
        assert match_by_diameter([], []) == []

    def test_outside_tolerance(self):
        prior = [10.0]
        current = [20.0]  # 10mm difference > 5mm default tolerance
        assert match_by_diameter(prior, current) == [20.0]

    def test_custom_tolerance(self):
        prior = [10.0]
        current = [18.0]
        # Default 5mm → unmatched
        assert match_by_diameter(prior, current, tolerance_mm=5.0) == [18.0]
        # 10mm tolerance → matched
        assert match_by_diameter(prior, current, tolerance_mm=10.0) == []

    def test_does_not_mutate_input(self):
        prior = [10.0, 20.0]
        current = [10.0]
        prior_copy = prior[:]
        match_by_diameter(prior, current)
        assert prior == prior_copy

    def test_greedy_method(self):
        """Greedy method can be explicitly selected."""
        prior = [10.0, 20.0, 30.0]
        current = [10.0, 20.0, 30.0]
        assert match_by_diameter(prior, current, method="greedy") == []


# =========================================================================
# match_by_diameter_greedy (legacy)
# =========================================================================

class TestMatchByDiameterGreedy:
    """Tests for the legacy greedy matcher."""

    def test_perfect_match(self):
        assert match_by_diameter_greedy([10.0, 20.0], [10.0, 20.0]) == []

    def test_unmatched(self):
        assert match_by_diameter_greedy([10.0], [10.0, 50.0]) == [50.0]

    def test_empty_prior(self):
        assert match_by_diameter_greedy([], [5.0]) == [5.0]


# =========================================================================
# match_by_diameter_optimal (Hungarian)
# =========================================================================

class TestMatchByDiameterOptimal:
    """Tests for the globally optimal Hungarian matcher."""

    def test_perfect_match(self):
        result = match_by_diameter_optimal([10.0, 20.0, 30.0], [10.0, 20.0, 30.0])
        assert result.unmatched_current == []
        assert len(result.matched_pairs) == 3
        assert all(c == 1.0 for c in result.confidences)

    def test_returns_match_result(self):
        result = match_by_diameter_optimal([10.0], [10.0])
        assert isinstance(result, MatchResult)

    def test_unmatched_lesion(self):
        result = match_by_diameter_optimal([10.0], [10.0, 50.0])
        assert result.unmatched_current == [50.0]
        assert len(result.matched_pairs) == 1

    def test_no_prior(self):
        result = match_by_diameter_optimal([], [5.0, 10.0])
        assert result.unmatched_current == [5.0, 10.0]
        assert result.matched_pairs == []

    def test_no_current(self):
        result = match_by_diameter_optimal([10.0, 20.0], [])
        assert result.unmatched_current == []
        assert result.matched_pairs == []

    def test_both_empty(self):
        result = match_by_diameter_optimal([], [])
        assert result.unmatched_current == []

    def test_confidence_decreases_with_distance(self):
        """Matches further apart should have lower confidence."""
        result = match_by_diameter_optimal([10.0, 10.0], [10.0, 14.0])
        # One perfect match (1.0), one at 4mm distance (0.2 confidence with 5mm tol)
        assert max(result.confidences) > min(result.confidences)

    def test_adversarial_greedy_vs_optimal(self):
        """Case where greedy produces a suboptimal match.

        Prior:   [10, 12]
        Current: [11, 20]

        Greedy (sorted ascending): 11→10 (1mm), 20→12 (8mm, unmatched)
        Optimal: 11→12 (1mm), 10→? → unmatched 20

        Actually both yield 1 unmatched, but optimal minimizes total cost.
        """
        result_opt = match_by_diameter_optimal([10.0, 12.0], [11.0, 20.0])
        result_greedy = match_by_diameter_greedy([10.0, 12.0], [11.0, 20.0])
        # Both should identify 20 as unmatched (beyond tolerance)
        assert 20.0 in result_opt.unmatched_current
        assert 20.0 in result_greedy

    def test_custom_ruleset_tolerance(self):
        custom = RecistRuleset(match_tolerance_mm=2.0)
        result = match_by_diameter_optimal([10.0], [14.0], ruleset=custom)
        assert result.unmatched_current == [14.0]  # 4mm > 2mm

    def test_confidence_at_boundary(self):
        """Exactly at tolerance boundary → confidence should be 0.0."""
        result = match_by_diameter_optimal([10.0], [15.0], tolerance_mm=5.0)
        assert len(result.matched_pairs) == 1
        assert result.confidences[0] == 0.0

    def test_perfect_match_confidence_is_one(self):
        result = match_by_diameter_optimal([10.0], [10.0])
        assert result.confidences == [1.0]


# =========================================================================
# detect_true_new_lesions
# =========================================================================

class TestDetectTrueNewLesions:
    """Tests for the T-2 correction logic."""

    def test_true_new_lesion(self):
        t2 = [10.0]
        t1 = [10.0]
        t_current = [10.0, 50.0]  # 50mm is brand new
        true_new, reappeared = detect_true_new_lesions(t2, t1, t_current)
        assert true_new == [50.0]
        assert reappeared == []

    def test_reappeared_lesion(self):
        t2 = [10.0, 25.0]  # 25mm existed at T-2
        t1 = [10.0]         # disappeared at T-1
        t_current = [10.0, 25.0]  # back at current
        true_new, reappeared = detect_true_new_lesions(t2, t1, t_current)
        assert true_new == []
        assert reappeared == [25.0]

    def test_no_new_lesions(self):
        t2 = [10.0, 20.0]
        t1 = [10.0, 20.0]
        t_current = [10.0, 20.0]
        true_new, reappeared = detect_true_new_lesions(t2, t1, t_current)
        assert true_new == []
        assert reappeared == []

    def test_all_new_with_empty_history(self):
        true_new, reappeared = detect_true_new_lesions([], [], [15.0, 20.0])
        assert true_new == [15.0, 20.0]
        assert reappeared == []

    def test_mixed_new_and_reappeared(self):
        t2 = [10.0, 30.0]
        t1 = [10.0]
        t_current = [10.0, 30.0, 50.0]
        true_new, reappeared = detect_true_new_lesions(t2, t1, t_current)
        assert true_new == [50.0]
        assert reappeared == [30.0]


# =========================================================================
# compute_recist
# =========================================================================

class TestComputeRecist:
    """Tests for RECIST 1.1 classification."""

    def test_pd_true_new_lesion(self):
        cat, reason = compute_recist(
            baseline_targets=[20.0],
            history_sods=[20.0],
            current_targets=[20.0],
            true_new_count=1,
            non_target_progression=False,
        )
        assert cat == "PD"
        assert "new lesion" in reason.lower()

    def test_pd_non_target_progression(self):
        cat, reason = compute_recist(
            baseline_targets=[20.0],
            history_sods=[20.0],
            current_targets=[20.0],
            true_new_count=0,
            non_target_progression=True,
        )
        assert cat == "PD"
        assert "non-target" in reason.lower()

    def test_pd_size_criteria(self):
        # Baseline=50, nadir=50, current=65 → 30% increase and 15mm abs increase
        cat, reason = compute_recist(
            baseline_targets=[50.0],
            history_sods=[50.0],
            current_targets=[65.0],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "PD"
        assert "size" in reason.lower()

    def test_pd_size_needs_both_conditions(self):
        # 25% increase but only 2.5mm absolute (below 5mm threshold)
        cat, _ = compute_recist(
            baseline_targets=[10.0],
            history_sods=[10.0],
            current_targets=[12.5],
            true_new_count=0,
            non_target_progression=False,
        )
        # Should NOT be PD because absolute increase < 5mm
        assert cat != "PD"

    def test_pr_30_percent_decrease(self):
        # 50 → 30 = 40% decrease
        cat, reason = compute_recist(
            baseline_targets=[50.0],
            history_sods=[50.0],
            current_targets=[30.0],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "PR"
        assert "partial" in reason.lower()

    def test_sd_moderate_change(self):
        # 50 → 45 = 10% decrease (not enough for PR)
        cat, _ = compute_recist(
            baseline_targets=[50.0],
            history_sods=[50.0],
            current_targets=[45.0],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "SD"

    def test_sd_slight_increase_below_threshold(self):
        # 50 → 55 = 10% increase (below 20% PD threshold)
        cat, _ = compute_recist(
            baseline_targets=[50.0],
            history_sods=[50.0],
            current_targets=[55.0],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "SD"

    def test_empty_targets_returns_sd(self):
        cat, _ = compute_recist(
            baseline_targets=[],
            history_sods=[],
            current_targets=[],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "SD"

    def test_pd_takes_priority_over_pr(self):
        # New lesion + size decrease — PD should win
        cat, _ = compute_recist(
            baseline_targets=[50.0],
            history_sods=[50.0],
            current_targets=[30.0],
            true_new_count=1,
            non_target_progression=False,
        )
        assert cat == "PD"

    def test_nadir_used_for_pd_not_baseline(self):
        # Baseline=100, nadir=50 (from history), current=62
        # vs nadir: 24% increase + 12mm abs → PD
        cat, _ = compute_recist(
            baseline_targets=[100.0],
            history_sods=[100.0, 50.0],
            current_targets=[62.0],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "PD"


# =========================================================================
# Configurable rulesets (Task 13)
# =========================================================================

class TestConfigurableRulesets:
    """Tests for custom RECIST rulesets."""

    def test_custom_pd_threshold(self):
        strict = RecistRuleset(pd_pct_increase=10.0, pd_abs_increase_mm=3.0)
        # 50 → 57 = 14% increase, 7mm abs → PD with strict ruleset
        cat, _ = compute_recist(
            baseline_targets=[50.0],
            history_sods=[50.0],
            current_targets=[57.0],
            true_new_count=0,
            non_target_progression=False,
            ruleset=strict,
        )
        assert cat == "PD"

    def test_default_ruleset_matches_v1_1(self):
        # Same inputs should produce same result with default vs explicit V1.1
        inputs = dict(
            baseline_targets=[50.0],
            history_sods=[50.0],
            current_targets=[60.0],
            true_new_count=0,
            non_target_progression=False,
        )
        cat_default, _ = compute_recist(**inputs)
        cat_v1_1, _ = compute_recist(**inputs, ruleset=RECIST_V1_1)
        assert cat_default == cat_v1_1

    def test_lenient_pr_threshold(self):
        lenient = RecistRuleset(pr_pct_decrease=-20.0)
        # 50 → 38 = 24% decrease → PR with lenient threshold (but not with V1.1)
        cat_lenient, _ = compute_recist(
            baseline_targets=[50.0],
            history_sods=[50.0],
            current_targets=[38.0],
            true_new_count=0,
            non_target_progression=False,
            ruleset=lenient,
        )
        assert cat_lenient == "PR"

    def test_ruleset_describe(self):
        desc = RECIST_V1_1.describe()
        assert "20" in desc
        assert "30" in desc
        assert "5" in desc


# =========================================================================
# Complete Response
# =========================================================================

class TestCompleteResponse:
    """Tests for Complete Response (CR) classification."""

    def test_cr_all_lesions_gone(self):
        cat, reason = compute_recist(
            baseline_targets=[20.0, 30.0],
            history_sods=[50.0, 30.0],
            current_targets=[],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "CR"
        assert "complete" in reason.lower()

    def test_cr_blocked_by_new_lesion(self):
        cat, _ = compute_recist(
            baseline_targets=[20.0],
            history_sods=[20.0],
            current_targets=[],
            true_new_count=1,
            non_target_progression=False,
        )
        assert cat == "PD"

    def test_cr_blocked_by_non_target_progression(self):
        cat, _ = compute_recist(
            baseline_targets=[20.0],
            history_sods=[20.0],
            current_targets=[],
            true_new_count=0,
            non_target_progression=True,
        )
        assert cat == "PD"

    def test_no_cr_without_baseline(self):
        cat, _ = compute_recist(
            baseline_targets=[],
            history_sods=[],
            current_targets=[],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "SD"


# =========================================================================
# Edge cases
# =========================================================================

class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_exactly_20_percent_increase_with_5mm(self):
        cat, _ = compute_recist(
            baseline_targets=[50.0],
            history_sods=[50.0],
            current_targets=[60.0],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "PD"

    def test_exactly_30_percent_decrease(self):
        cat, _ = compute_recist(
            baseline_targets=[100.0],
            history_sods=[100.0],
            current_targets=[70.0],
            true_new_count=0,
            non_target_progression=False,
        )
        assert cat == "PR"

    def test_single_lesion_match(self):
        assert match_by_diameter([10.0], [10.0]) == []

    def test_multiple_similar_lesions(self):
        prior = [10.0, 10.0, 10.0]
        current = [10.0, 10.0, 10.0]
        assert match_by_diameter(prior, current) == []

    def test_exact_tolerance_boundary_matched(self):
        assert match_by_diameter([10.0], [15.0], tolerance_mm=5.0) == []

    def test_just_over_tolerance_unmatched(self):
        assert match_by_diameter([10.0], [15.1], tolerance_mm=5.0) == [15.1]
