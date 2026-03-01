"""Unit tests for radassist.rules — configurable RECIST rulesets."""

import pytest

from radassist.rules import RECIST_V1_1, RecistRuleset


class TestRecistRuleset:
    """Tests for the RecistRuleset dataclass."""

    def test_default_values(self):
        r = RecistRuleset()
        assert r.pd_pct_increase == 20.0
        assert r.pd_abs_increase_mm == 5.0
        assert r.pr_pct_decrease == -30.0
        assert r.match_tolerance_mm == 5.0

    def test_v1_1_matches_defaults(self):
        assert RECIST_V1_1.pd_pct_increase == 20.0
        assert RECIST_V1_1.pd_abs_increase_mm == 5.0
        assert RECIST_V1_1.pr_pct_decrease == -30.0

    def test_custom_values(self):
        r = RecistRuleset(pd_pct_increase=25.0, match_tolerance_mm=10.0)
        assert r.pd_pct_increase == 25.0
        assert r.match_tolerance_mm == 10.0
        # Other values should remain default
        assert r.pd_abs_increase_mm == 5.0

    def test_frozen(self):
        with pytest.raises(AttributeError):
            RECIST_V1_1.pd_pct_increase = 99.0  # type: ignore

    def test_describe(self):
        desc = RECIST_V1_1.describe()
        assert "20" in desc
        assert "30" in desc
        assert "5" in desc

    def test_equality(self):
        a = RecistRuleset()
        b = RecistRuleset()
        assert a == b
        c = RecistRuleset(pd_pct_increase=25.0)
        assert a != c
