"""Unit tests for radassist.prompts — versioned prompt templates."""

from radassist.prompts import ACTIVE_EXTRACTION_PROMPT, EXTRACTION_V1, EXTRACTION_V2, PromptTemplate


class TestPromptTemplate:
    """Tests for the PromptTemplate dataclass."""

    def test_render_substitutes_variable(self):
        pt = PromptTemplate(
            version="1.0",
            name="test",
            template="Hello $name, your report: $report_text",
            created="2026-01-01",
        )
        rendered = pt.render(name="Dr. Smith", report_text="Normal findings")
        assert "Dr. Smith" in rendered
        assert "Normal findings" in rendered

    def test_render_safe_substitute(self):
        """Missing variables are left as-is (no KeyError)."""
        pt = PromptTemplate(
            version="1.0",
            name="test",
            template="Report: $report_text, Extra: $missing",
            created="2026-01-01",
        )
        rendered = pt.render(report_text="data")
        assert "data" in rendered
        assert "$missing" in rendered  # not substituted

    def test_frozen(self):
        import pytest
        with pytest.raises(AttributeError):
            EXTRACTION_V1.version = "99.0"  # type: ignore


class TestExtractionPrompts:
    """Tests for the built-in extraction prompts."""

    def test_v1_contains_instructions(self):
        rendered = EXTRACTION_V1.render(report_text="Test report")
        assert "Extract measurable lesions" in rendered
        assert "Test report" in rendered

    def test_v2_contains_non_target_instruction(self):
        rendered = EXTRACTION_V2.render(report_text="Test report")
        assert "non-target" in rendered.lower() or "non_target" in rendered.lower()
        assert "Test report" in rendered

    def test_v2_has_higher_version(self):
        assert float(EXTRACTION_V2.version) > float(EXTRACTION_V1.version)

    def test_active_prompt_is_v2(self):
        assert ACTIVE_EXTRACTION_PROMPT.version == EXTRACTION_V2.version
