"""Unit tests for radassist.graph — pipeline node logic (no LLM required)."""

import pytest

# graph.py imports langchain_openai at module level; skip tests if not installed
pytest.importorskip("langchain_openai")
pytest.importorskip("langgraph")

from radassist.graph import _get_diameters, node_build_json_output, node_detect_and_classify


class TestGetDiameters:
    """Tests for the diameter extraction helper."""

    def test_extracts_numeric_values(self):
        targets = [{"size": 10.0}, {"size": 20.5}, {"size": 30}]
        assert _get_diameters(targets) == [10.0, 20.5, 30.0]

    def test_skips_non_numeric(self):
        targets = [{"size": 10.0}, {"size": "big"}, {"size": None}]
        assert _get_diameters(targets) == [10.0]

    def test_custom_key(self):
        targets = [{"diameter_mm": 15.0}, {"diameter_mm": 25.0}]
        assert _get_diameters(targets, key="diameter_mm") == [15.0, 25.0]

    def test_empty_list(self):
        assert _get_diameters([]) == []

    def test_missing_key(self):
        targets = [{"label": "F1"}, {"label": "F2"}]
        assert _get_diameters(targets) == []


class TestNodeDetectAndClassify:
    """Tests for the classification node (no LLM dependency)."""

    def test_stable_disease(self):
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "extracted_t1": {"targets": [{"size": 20.0}]},
            "extracted_t2": {"targets": [{"size": 20.0}]},
            "findings": [{"diameter_mm": 21.0}],
        }
        result = node_detect_and_classify(state)
        assert result["recist_result"]["category"] == "SD"

    def test_progressive_disease_by_size(self):
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "extracted_t1": {"targets": [{"size": 50.0}]},
            "extracted_t2": {"targets": [{"size": 50.0}]},
            "findings": [{"diameter_mm": 65.0}],  # 30% increase + 15mm
        }
        result = node_detect_and_classify(state)
        assert result["recist_result"]["category"] == "PD"

    def test_new_lesion_detected(self):
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "extracted_t1": {"targets": [{"size": 10.0}]},
            "extracted_t2": {"targets": [{"size": 10.0}]},
            "findings": [{"diameter_mm": 10.0}, {"diameter_mm": 50.0}],
        }
        result = node_detect_and_classify(state)
        assert result["recist_result"]["category"] == "PD"
        assert result["analysis"]["true_new_lesions_mm"] == [50.0]

    def test_partial_response(self):
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "extracted_t1": {"targets": [{"size": 50.0}]},
            "extracted_t2": {"targets": [{"size": 50.0}]},
            "findings": [{"diameter_mm": 30.0}],  # 40% decrease
        }
        result = node_detect_and_classify(state)
        assert result["recist_result"]["category"] == "PR"

    def test_missing_extracted_data_returns_error(self):
        state = {"patient_id": "P001", "study_id": "S001"}
        result = node_detect_and_classify(state)
        # Should handle gracefully — empty targets → SD
        assert result["recist_result"]["category"] in ("SD", "ERROR")

    def test_empty_findings(self):
        state = {
            "extracted_t1": {"targets": [{"size": 20.0}]},
            "extracted_t2": {"targets": [{"size": 20.0}]},
            "findings": [],
        }
        result = node_detect_and_classify(state)
        assert result["recist_result"]["category"] in ("CR", "SD")

    def test_analysis_fields_populated(self):
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "extracted_t1": {"targets": [{"size": 10.0}]},
            "extracted_t2": {"targets": [{"size": 10.0}]},
            "findings": [{"diameter_mm": 10.0}],
        }
        result = node_detect_and_classify(state)
        analysis = result["analysis"]
        assert "true_new_lesions_mm" in analysis
        assert "reappeared_lesions_mm" in analysis
        assert "current_lesion_count" in analysis
        assert "previous_lesion_count" in analysis
        assert "match_confidences" in analysis

    def test_full_history_sods_used(self):
        """Task 9: nadir from history_sods at T-3 triggers PD correctly."""
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "extracted_t1": {"targets": [{"size": 60.0}]},
            "extracted_t2": {"targets": [{"size": 80.0}]},
            # History: T-4=100, T-3=40 (nadir), T-2=80, T-1=60
            "history_sods": [100.0, 40.0, 80.0, 60.0],
            "extracted_history": [
                {"targets": [{"size": 100.0}]},
                {"targets": [{"size": 40.0}]},
                {"targets": [{"size": 80.0}]},
                {"targets": [{"size": 60.0}]},
            ],
            "findings": [{"diameter_mm": 55.0}],
            # vs nadir (40): 37.5% increase, 15mm abs → PD
        }
        result = node_detect_and_classify(state)
        assert result["recist_result"]["category"] == "PD"

    def test_non_target_from_llm_extraction(self):
        """Task 10: non-target progression from LLM extraction → PD."""
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "extracted_t1": {
                "targets": [{"size": 20.0}],
                "non_target_progression": True,
            },
            "extracted_t2": {"targets": [{"size": 20.0}]},
            "findings": [{"diameter_mm": 20.0}],
        }
        result = node_detect_and_classify(state)
        assert result["recist_result"]["category"] == "PD"

    def test_manual_override_beats_llm_non_target(self):
        """Manual flag in findings overrides LLM extraction."""
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "extracted_t1": {
                "targets": [{"size": 20.0}],
                "non_target_progression": True,
            },
            "extracted_t2": {"targets": [{"size": 20.0}]},
            "findings": {
                "flags": {"unequivocal_non_target_progression": False},
            },
        }
        result = node_detect_and_classify(state)
        # Manual override says False → should NOT be PD from non-target
        assert result["recist_result"]["category"] != "PD"


class TestNodeBuildJsonOutput:
    """Tests for the output assembly node."""

    def test_assembles_output(self):
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "recist_result": {"category": "SD", "reason": "Stable disease"},
            "analysis": {"current_lesion_count": 2},
        }
        result = node_build_json_output(state)
        output = result["final_output"]
        assert output["patient_id"] == "P001"
        assert output["study_id"] == "S001"
        assert output["recist_assessment"]["category"] == "SD"

    def test_missing_fields_returns_none(self):
        state = {}
        result = node_build_json_output(state)
        output = result["final_output"]
        assert output["patient_id"] is None
        assert output["study_id"] is None
