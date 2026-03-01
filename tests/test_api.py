"""Unit tests for radassist.api — FastAPI REST wrapper."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("langchain_openai")
pytest.importorskip("langgraph")

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from radassist.api import create_app


@pytest.fixture
def client():
    """Create a test client with mocked graph."""
    app = create_app()
    return TestClient(app)


class TestHealthEndpoint:

    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert "version" in data


class TestAnalyzeEndpoint:

    @patch("radassist.api.build_graph")
    def test_analyze_basic(self, mock_build):
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "final_output": {
                "patient_id": "P001",
                "study_id": "S001",
                "recist_assessment": {"category": "SD", "reason": "Stable disease"},
                "analysis": {
                    "true_new_lesions_mm": [],
                    "reappeared_lesions_mm": [],
                    "current_lesion_count": 1,
                    "previous_lesion_count": 1,
                    "match_confidences": [1.0],
                },
            }
        }
        mock_build.return_value = mock_graph

        app = create_app()
        client = TestClient(app)

        resp = client.post("/analyze", json={
            "patient_id": "P001",
            "study_id": "S001",
            "findings": [{"id": "F1", "diameter_mm": 10.0}],
            "latest_analysis": "F1: 10mm nodule",
            "penultimate_analysis": "F1: 10mm nodule",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["recist_assessment"]["category"] == "SD"

    def test_analyze_missing_fields(self, client):
        resp = client.post("/analyze", json={})
        assert resp.status_code == 422  # Pydantic validation error


class TestBatchEndpoint:

    @patch("radassist.api.run_batch")
    def test_batch_basic(self, mock_batch, client):
        mock_batch.return_value = [
            {
                "index": 0,
                "patient_id": "P001",
                "final_output": {"recist_assessment": {"category": "SD"}},
            }
        ]

        resp = client.post("/batch", json={
            "patients": [{
                "patient_id": "P001",
                "study_id": "S001",
                "findings": [{"id": "F1", "diameter_mm": 10.0}],
                "latest_analysis": "F1: 10mm",
            }],
            "max_workers": 1,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["succeeded"] == 1
