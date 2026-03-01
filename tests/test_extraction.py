"""Unit tests for radassist.extraction — parsing and report lookup."""

import pytest

pd = pytest.importorskip("pandas")

from radassist.extraction import ReportNotFoundError, get_report_text, parse_seg_summary


class TestParseSegSummary:
    """Tests for DICOM SEG summary text parsing."""

    def test_single_finding(self):
        text = "- Finding1: diameter 12.5mm"
        result = parse_seg_summary(text)
        assert len(result) == 1
        assert result[0]["id"] == "Finding1"
        assert result[0]["diameter_mm"] == 12.5

    def test_multiple_findings(self):
        text = (
            "Summary:\n"
            "- Finding1: diameter 10.0mm\n"
            "- Finding2: diameter 25.3mm\n"
            "- Finding3: diameter 7.1mm\n"
        )
        result = parse_seg_summary(text)
        assert len(result) == 3
        assert [f["diameter_mm"] for f in result] == [10.0, 25.3, 7.1]

    def test_no_findings(self):
        assert parse_seg_summary("No lesions detected.") == []

    def test_empty_string(self):
        assert parse_seg_summary("") == []

    def test_ignores_malformed_lines(self):
        text = (
            "- Finding1: diameter 10.0mm\n"
            "- Finding2: size 20mm\n"  # wrong format
            "- Finding3: diameter ABCmm\n"  # non-numeric
        )
        result = parse_seg_summary(text)
        assert len(result) == 1
        assert result[0]["id"] == "Finding1"


# =========================================================================
# get_report_text
# =========================================================================

class TestGetReportText:
    """Tests for clinical report lookup."""

    @pytest.fixture
    def sample_excel(self):
        return pd.DataFrame({
            "AccessionNumber": ["ACC001", "ACC002", "ACC003"],
            "Clinical information data (Pseudo reports)": [
                "Report for ACC001",
                "Report for ACC002",
                "Report for ACC003",
            ],
        })

    def test_found(self, sample_excel):
        text = get_report_text(sample_excel, "ACC002")
        assert text == "Report for ACC002"

    def test_not_found_raises(self, sample_excel):
        with pytest.raises(ReportNotFoundError, match="ACC999"):
            get_report_text(sample_excel, "ACC999")

    def test_none_accession_raises(self, sample_excel):
        with pytest.raises(ReportNotFoundError, match="No valid accession"):
            get_report_text(sample_excel, None)

    def test_na_accession_raises(self, sample_excel):
        with pytest.raises(ReportNotFoundError, match="No valid accession"):
            get_report_text(sample_excel, "N/A")

    def test_empty_string_accession_raises(self, sample_excel):
        with pytest.raises(ReportNotFoundError, match="No valid accession"):
            get_report_text(sample_excel, "")

    def test_missing_column_raises(self, sample_excel):
        with pytest.raises(ReportNotFoundError, match="Column"):
            get_report_text(sample_excel, "ACC001", acc_col="NonExistentCol")

    def test_whitespace_in_accession_matched(self):
        df = pd.DataFrame({
            "AccessionNumber": ["  ACC001  "],
            "Clinical information data (Pseudo reports)": ["Found it"],
        })
        text = get_report_text(df, "ACC001")
        assert text == "Found it"
