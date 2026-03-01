"""
Configurable RECIST ruleset — strategy pattern for classification thresholds.

Allows swapping between RECIST 1.1 defaults, institutional variants, or
future RECIST 2.0 when published.

Usage:
    from radassist.rules import RECIST_V1_1, RecistRuleset

    custom = RecistRuleset(pd_pct_increase=25.0)  # stricter PD gate
    category, reason = compute_recist(..., ruleset=custom)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RecistRuleset:
    """Threshold configuration for RECIST classification.

    Each field corresponds to a clinical threshold used in the evaluation
    cascade.  Frozen to prevent accidental mutation mid-pipeline.
    """

    # Progressive Disease: minimum % increase from nadir SOD
    pd_pct_increase: float = 20.0

    # Progressive Disease: minimum absolute increase (mm) from nadir SOD
    pd_abs_increase_mm: float = 5.0

    # Partial Response: minimum % decrease from baseline SOD (negative value)
    pr_pct_decrease: float = -30.0

    # Lesion matching tolerance (mm) for diameter-based pairing
    match_tolerance_mm: float = 5.0

    def describe(self) -> str:
        """Human-readable summary of this ruleset."""
        return (
            f"PD: ≥{self.pd_pct_increase}% increase AND "
            f"≥{self.pd_abs_increase_mm}mm abs increase from nadir | "
            f"PR: ≥{abs(self.pr_pct_decrease)}% decrease from baseline | "
            f"Match tolerance: {self.match_tolerance_mm}mm"
        )


# ---------------------------------------------------------------------------
# Pre-defined rulesets
# ---------------------------------------------------------------------------

RECIST_V1_1 = RecistRuleset()
"""Standard RECIST 1.1 thresholds (Eisenhauer et al., 2009)."""
