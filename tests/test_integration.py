"""Integration tests — end-to-end pipeline with mocked LLM and Orthanc."""

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("langchain_openai")
pytest.importorskip("langgraph")

from radassist.config import Config
from radassist.schemas import ExtractedReport, Target


def _make_extracted(targets_mm, non_target=False):
    """Helper to build an ExtractedReport as model_dump dict."""
    return ExtractedReport(
        targets=[Target(label=f"F{i+1}", size=s) for i, s in enumerate(targets_mm)],
        non_target_progression=non_target,
    ).model_dump()


def _build_mock_llm(*responses):
    """Build a mock LLM that returns pre-set ExtractedReport dicts."""
    mock = MagicMock()
    side_effects = []
    for resp in responses:
        er = ExtractedReport(
            targets=[Target(label=f"F{i+1}", size=s) for i, s in enumerate(resp)],
        )
        side_effects.append(er)
    mock.invoke = MagicMock(side_effect=side_effects)
    return mock


class TestEndToEndPipeline:
    """Full pipeline integration tests using mocked LLM."""

    def _run_pipeline(self, state, llm_responses):
        """Run the pipeline with a mocked LLM."""
        from radassist.graph import (
            node_build_json_output,
            node_detect_and_classify,
            node_extract_previous,
        )

        mock_llm = _build_mock_llm(*llm_responses)

        # Run nodes sequentially (like the graph would)
        s1 = node_extract_previous(state, llm=mock_llm)
        state.update(s1)
        s2 = node_detect_and_classify(state)
        state.update(s2)
        s3 = node_build_json_output(state)
        state.update(s3)
        return state

    def test_stable_disease_e2e(self):
        state = {
            "patient_id": "P001",
            "study_id": "S001",
            "findings": [{"diameter_mm": 21.0}],
            "latest_analysis": "F1: 20mm nodule in RUL",
            "penultimate_analysis": "F1: 20mm nodule in RUL",
        }
        result = self._run_pipeline(state, [[20.0], [20.0]])
        output = result["final_output"]
        assert output["recist_assessment"]["category"] == "SD"

    def test_progressive_disease_new_lesion_e2e(self):
        state = {
            "patient_id": "P002",
            "study_id": "S002",
            "findings": [{"diameter_mm": 10.0}, {"diameter_mm": 50.0}],
            "latest_analysis": "F1: 10mm nodule",
            "penultimate_analysis": "F1: 10mm nodule",
        }
        result = self._run_pipeline(state, [[10.0], [10.0]])
        output = result["final_output"]
        assert output["recist_assessment"]["category"] == "PD"
        assert 50.0 in output["analysis"]["true_new_lesions_mm"]

    def test_partial_response_e2e(self):
        state = {
            "patient_id": "P003",
            "study_id": "S003",
            "findings": [{"diameter_mm": 30.0}],
            "latest_analysis": "F1: 50mm mass",
            "penultimate_analysis": "F1: 50mm mass",
        }
        result = self._run_pipeline(state, [[50.0], [50.0]])
        output = result["final_output"]
        assert output["recist_assessment"]["category"] == "PR"

    def test_complete_response_e2e(self):
        state = {
            "patient_id": "P004",
            "study_id": "S004",
            "findings": [],
            "latest_analysis": "F1: 20mm nodule",
            "penultimate_analysis": "F1: 20mm nodule",
        }
        result = self._run_pipeline(state, [[20.0], [20.0]])
        output = result["final_output"]
        assert output["recist_assessment"]["category"] == "CR"

    def test_progressive_disease_by_size_e2e(self):
        state = {
            "patient_id": "P005",
            "study_id": "S005",
            "findings": [{"diameter_mm": 65.0}],
            "latest_analysis": "F1: 50mm mass",
            "penultimate_analysis": "F1: 50mm mass",
        }
        result = self._run_pipeline(state, [[50.0], [50.0]])
        output = result["final_output"]
        assert output["recist_assessment"]["category"] == "PD"

    def test_output_structure(self):
        state = {
            "patient_id": "P006",
            "study_id": "S006",
            "findings": [{"diameter_mm": 10.0}],
            "latest_analysis": "F1: 10mm",
            "penultimate_analysis": "F1: 10mm",
        }
        result = self._run_pipeline(state, [[10.0], [10.0]])
        output = result["final_output"]
        assert "patient_id" in output
        assert "study_id" in output
        assert "recist_assessment" in output
        assert "analysis" in output
        assert "category" in output["recist_assessment"]
        assert "reason" in output["recist_assessment"]
        assert "true_new_lesions_mm" in output["analysis"]
        assert "match_confidences" in output["analysis"]

    def test_full_history_mode_e2e(self):
        """Task 9: full history with prior_studies."""
        from radassist.graph import (
            node_build_json_output,
            node_detect_and_classify,
            node_extract_previous,
        )

        mock_llm = _build_mock_llm([100.0], [40.0], [80.0], [60.0])

        state = {
            "patient_id": "P007",
            "study_id": "S007",
            "findings": [{"diameter_mm": 55.0}],
            "latest_analysis": "",
            "penultimate_analysis": "",
            "prior_studies": [
                {"report_text": "T-4: F1 100mm", "accession": "A1"},
                {"report_text": "T-3: F1 40mm", "accession": "A2"},
                {"report_text": "T-2: F1 80mm", "accession": "A3"},
                {"report_text": "T-1: F1 60mm", "accession": "A4"},
            ],
        }

        s1 = node_extract_previous(state, llm=mock_llm)
        state.update(s1)
        assert len(state["history_sods"]) == 4
        assert state["history_sods"][1] == 40.0  # nadir at T-3

        s2 = node_detect_and_classify(state)
        state.update(s2)
        # vs nadir (40): 37.5% increase, 15mm abs → PD
        assert state["recist_result"]["category"] == "PD"


class TestErrorHandling:
    """Test graceful error handling in the pipeline."""

    def test_classification_with_no_data(self):
        from radassist.graph import node_detect_and_classify

        result = node_detect_and_classify({})
        assert result["recist_result"]["category"] in ("SD", "ERROR")

    def test_llm_extraction_failure_handled(self):
        from radassist.graph import node_extract_previous

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("LLM unavailable")

        state = {
            "patient_id": "P999",
            "study_id": "S999",
            "latest_analysis": "some text",
            "penultimate_analysis": "some text",
        }

        with pytest.raises(Exception, match="LLM unavailable"):
            node_extract_previous(state, llm=mock_llm)
