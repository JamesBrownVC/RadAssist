"""Unit tests for radassist.schemas — Pydantic model validation."""

import pytest
from pydantic import ValidationError

from radassist.schemas import ExtractedReport, Target


class TestTarget:
    """Tests for the Target lesion model."""

    def test_valid_target(self):
        t = Target(label="F1", location="RUL", size=12.5)
        assert t.size == 12.5
        assert t.unit == "mm"

    def test_zero_size_rejected(self):
        with pytest.raises(ValidationError, match="positive"):
            Target(size=0.0)

    def test_negative_size_rejected(self):
        with pytest.raises(ValidationError, match="positive"):
            Target(size=-5.0)

    def test_implausibly_large_size_rejected(self):
        with pytest.raises(ValidationError, match="implausibly large"):
            Target(size=600.0)

    def test_boundary_valid_size(self):
        t = Target(size=0.1)
        assert t.size == 0.1
        t2 = Target(size=500.0)
        assert t2.size == 500.0

    def test_optional_fields(self):
        t = Target(size=10.0)
        assert t.label is None
        assert t.location is None


class TestExtractedReport:
    """Tests for the ExtractedReport model."""

    def test_empty_report(self):
        r = ExtractedReport()
        assert r.accession is None
        assert r.targets == []
        assert r.get_diameters() == []
        assert r.non_target_progression is False

    def test_with_targets(self):
        r = ExtractedReport(
            accession="ACC123",
            targets=[
                Target(label="F1", size=10.0),
                Target(label="F2", size=25.0),
            ],
        )
        assert r.get_diameters() == [10.0, 25.0]

    def test_invalid_target_in_list_rejected(self):
        with pytest.raises(ValidationError):
            ExtractedReport(
                targets=[Target(label="F1", size=-1.0)]
            )

    def test_from_dict(self):
        """Simulates LLM structured output as dict."""
        data = {
            "accession": None,
            "targets": [
                {"label": "F1", "size": 55.0},
                {"label": "F2", "location": "LLL", "size": 12.0},
            ],
        }
        r = ExtractedReport(**data)
        assert len(r.targets) == 2
        assert r.targets[0].size == 55.0

    def test_non_target_progression_field(self):
        """Task 10: non_target_progression field exists on ExtractedReport."""
        r = ExtractedReport(non_target_progression=True)
        assert r.non_target_progression is True

    def test_non_target_defaults_false(self):
        r = ExtractedReport()
        assert r.non_target_progression is False

    def test_model_dump_includes_non_target(self):
        r = ExtractedReport(non_target_progression=True)
        d = r.model_dump()
        assert d["non_target_progression"] is True
