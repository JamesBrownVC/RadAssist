"""
Integration tests for the trajectory prediction module.

Tests:
    - radprediction package import
    - PatientTrajectoryPredictor core functionality
    - report_to_matrix placeholder raises NotImplementedError
    - generate_synthetic_matrix produces valid output
    - /predict API endpoint (via TestClient)
    - /predict/from-reports returns 501
"""

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Package import tests
# ---------------------------------------------------------------------------

class TestPackageImport:
    """Verify radprediction is importable as a proper package."""

    def test_import_package(self):
        from radprediction import PatientTrajectoryPredictor
        assert PatientTrajectoryPredictor is not None

    def test_import_direct(self):
        from radprediction.trajectory_predictor import PatientTrajectoryPredictor
        assert PatientTrajectoryPredictor is not None


# ---------------------------------------------------------------------------
# Core predictor tests (pytest-style)
# ---------------------------------------------------------------------------

class TestTrajectoryPredictor:
    """Verify core prediction functionality via pytest."""

    @pytest.fixture
    def sample_data(self):
        """Generate simple synthetic data for testing."""
        np.random.seed(42)
        N, T, H, K = 4, 8, 3, 2
        X_profiles = [np.random.rand(N, T + H) * 2 + 1 for _ in range(K)]
        true_weights = np.array([0.6, 0.4])

        A = np.zeros((N, T))
        for t in range(T):
            M = np.column_stack([X_k[:, t] for X_k in X_profiles])
            A[:, t] = M @ true_weights
        return A, X_profiles, N, T, H, K

    def test_fit_predict(self, sample_data):
        from radprediction import PatientTrajectoryPredictor

        A, X_profiles, N, T, H, K = sample_data
        pred = PatientTrajectoryPredictor(normalize_weights=True)
        A_hat = pred.fit_predict(A, X_profiles, H=H)

        assert A_hat.shape == (N, H)
        assert not np.any(np.isnan(A_hat))

    def test_reconstruction_quality(self, sample_data):
        from radprediction import PatientTrajectoryPredictor

        A, X_profiles, N, T, H, K = sample_data
        pred = PatientTrajectoryPredictor(normalize_weights=True)
        pred.fit_predict(A, X_profiles, H=H)

        errors = pred.reconstruction_error(A)
        assert errors["r_squared"] > 0.99, f"R² too low: {errors['r_squared']}"

    def test_dominant_profile(self, sample_data):
        from radprediction import PatientTrajectoryPredictor

        A, X_profiles, N, T, H, K = sample_data
        pred = PatientTrajectoryPredictor(normalize_weights=True)
        pred.fit_predict(A, X_profiles, H=H)

        dom = pred.get_dominant_profile("mean")
        assert dom == 0, f"Expected profile 0 to dominate, got {dom}"

    def test_uncertainty(self, sample_data):
        from radprediction import PatientTrajectoryPredictor

        A, X_profiles, N, T, H, K = sample_data
        pred = PatientTrajectoryPredictor(normalize_weights=True)
        result = pred.predict_with_uncertainty(
            A, X_profiles, H=H, n_bootstrap=50, confidence=0.95, random_state=0
        )

        assert result["prediction"].shape == (N, H)
        assert result["prediction_ci"]["lower"].shape == (N, H)
        assert result["prediction_ci"]["upper"].shape == (N, H)
        assert np.all(
            result["prediction_ci"]["lower"] <= result["prediction_ci"]["upper"] + 1e-10
        )


# ---------------------------------------------------------------------------
# Report-to-matrix placeholder tests
# ---------------------------------------------------------------------------

class TestReportToMatrix:
    """Verify the LLM placeholder module."""

    def test_extract_patient_matrix_not_implemented(self):
        from radassist.report_to_matrix import extract_patient_matrix

        with pytest.raises(NotImplementedError, match="fine-tuned LLM"):
            extract_patient_matrix(["Report 1", "Report 2"])

    def test_extract_reference_profiles_not_implemented(self):
        from radassist.report_to_matrix import extract_reference_profiles

        with pytest.raises(NotImplementedError, match="fine-tuned LLM"):
            extract_reference_profiles({"P001": ["Report 1"], "P002": ["Report 2"]})

    def test_generate_synthetic_matrix(self):
        from radassist.report_to_matrix import generate_synthetic_matrix

        A = generate_synthetic_matrix(
            n_variables=5, n_timepoints=10, archetype="stable", random_state=42
        )
        assert A.shape == (5, 10)
        assert not np.any(np.isnan(A))
        assert np.all(A >= 0)

    @pytest.mark.parametrize("archetype", ["improving", "stable", "deteriorating"])
    def test_synthetic_archetypes(self, archetype):
        from radassist.report_to_matrix import generate_synthetic_matrix

        A = generate_synthetic_matrix(
            n_variables=4, n_timepoints=12, archetype=archetype, random_state=0
        )
        assert A.shape == (4, 12)
        assert not np.any(np.isnan(A))

    def test_synthetic_invalid_archetype(self):
        from radassist.report_to_matrix import generate_synthetic_matrix

        with pytest.raises(ValueError, match="Unknown archetype"):
            generate_synthetic_matrix(archetype="nonexistent")

    def test_default_clinical_variables(self):
        from radassist.report_to_matrix import DEFAULT_CLINICAL_VARIABLES

        assert len(DEFAULT_CLINICAL_VARIABLES) == 8
        assert "tumor_size_mm" in DEFAULT_CLINICAL_VARIABLES
        assert "sum_of_diameters_mm" in DEFAULT_CLINICAL_VARIABLES


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------

class TestPredictAPI:
    """Test the /predict and /predict/from-reports endpoints."""

    @pytest.fixture(autouse=True)
    def _skip_if_deps_missing(self):
        pytest.importorskip("langchain_openai", reason="langchain_openai required for API tests")
        pytest.importorskip("langgraph", reason="langgraph required for API tests")

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from radassist.api import create_app

        app = create_app()
        return TestClient(app)

    @pytest.fixture
    def predict_payload(self):
        """Build a valid /predict request payload."""
        np.random.seed(42)
        N, T, H, K = 4, 8, 3, 2
        X_profiles = [np.random.rand(N, T + H) * 2 + 1 for _ in range(K)]
        true_weights = np.array([0.6, 0.4])

        A = np.zeros((N, T))
        for t in range(T):
            M = np.column_stack([X_k[:, t] for X_k in X_profiles])
            A[:, t] = M @ true_weights

        return {
            "patient_id": "TEST_001",
            "patient_matrix": A.tolist(),
            "reference_profiles": [p.tolist() for p in X_profiles],
            "forecast_horizon": H,
            "with_uncertainty": False,
        }

    def test_predict_endpoint(self, client, predict_payload):
        resp = client.post("/predict", json=predict_payload)
        assert resp.status_code == 200

        data = resp.json()
        assert data["patient_id"] == "TEST_001"
        assert "predicted_future" in data["prediction"]
        assert data["prediction"]["forecast_horizon"] == 3
        assert data["prediction"]["reconstruction_r_squared"] > 0.9

    def test_predict_with_uncertainty(self, client, predict_payload):
        predict_payload["with_uncertainty"] = True
        predict_payload["n_bootstrap"] = 20  # keep fast
        resp = client.post("/predict", json=predict_payload)
        assert resp.status_code == 200

        data = resp.json()
        assert data["prediction"]["confidence_intervals"] is not None
        assert "lower" in data["prediction"]["confidence_intervals"]
        assert "upper" in data["prediction"]["confidence_intervals"]

    def test_predict_from_reports_returns_501(self, client):
        resp = client.post("/predict/from-reports", json={
            "patient_id": "TEST_001",
            "patient_reports": ["Report text 1", "Report text 2"],
            "forecast_horizon": 5,
        })
        assert resp.status_code == 501
        assert "not yet implemented" in resp.json()["detail"].lower()
