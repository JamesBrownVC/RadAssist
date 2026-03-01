"""
FastAPI REST wrapper for the RadAssist RECIST pipeline.

Exposes the pipeline as HTTP endpoints for integration with hospital
PACS/RIS systems.

Usage:
    python -m radassist          # starts uvicorn on port 8000
    python -m radassist.api      # same
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from radassist.config import Config, ConfigError, get_config
from radassist.graph import build_graph
from radassist.batch import run_batch
from radassist.orthanc import check_connection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class Finding(BaseModel):
    id: str = ""
    diameter_mm: float


class AnalyzeRequest(BaseModel):
    """Single-patient analysis request."""

    patient_id: str
    study_id: str
    findings: List[Finding]
    latest_analysis: str = Field(description="T-1 report text")
    penultimate_analysis: str = Field(default="", description="T-2 report text")
    prior_studies: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Full history: list of {report_text, accession} dicts",
    )


class AnalyzeResponse(BaseModel):
    patient_id: str
    study_id: str
    recist_assessment: Dict[str, Any]
    analysis: Dict[str, Any]


class BatchRequest(BaseModel):
    patients: List[AnalyzeRequest]
    max_workers: int = Field(default=4, ge=1, le=16)


class BatchResult(BaseModel):
    patient_id: str
    final_output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class BatchResponse(BaseModel):
    results: List[BatchResult]
    total: int
    succeeded: int
    failed: int


class HealthResponse(BaseModel):
    status: str
    orthanc_connected: bool
    config_valid: bool
    version: str


class PredictRequest(BaseModel):
    """Trajectory prediction from pre-built matrices."""

    patient_id: str
    patient_matrix: List[List[float]] = Field(
        description="Target patient matrix A (N_vars × T), row-major"
    )
    reference_profiles: List[List[List[float]]] = Field(
        description="K reference profile matrices, each (N_vars × T_k), row-major"
    )
    forecast_horizon: int = Field(default=5, ge=1, le=50)
    with_uncertainty: bool = Field(
        default=False,
        description="If true, runs bootstrap uncertainty quantification",
    )
    n_bootstrap: int = Field(default=200, ge=10, le=1000)
    confidence: float = Field(default=0.95, ge=0.5, le=0.99)


class PredictFromReportsRequest(BaseModel):
    """Trajectory prediction directly from clinical report texts (placeholder)."""

    patient_id: str
    patient_reports: List[str] = Field(
        description="Chronological list of clinical report texts for the target patient"
    )
    reference_patient_reports: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Mapping of reference patient IDs to their report lists",
    )
    forecast_horizon: int = Field(default=5, ge=1, le=50)


class PredictResponse(BaseModel):
    patient_id: str
    prediction: Dict[str, Any]


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """Build the FastAPI application."""
    from radassist import __version__

    app = FastAPI(
        title="RadAssist",
        description="AI-powered RECIST 1.1 analysis API",
        version=__version__,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Lazy-init config and graph
    _state: Dict[str, Any] = {}

    def _get_cfg() -> Config:
        if "config" not in _state:
            _state["config"] = get_config()
        return _state["config"]

    def _get_graph():
        if "graph" not in _state:
            _state["graph"] = build_graph(_get_cfg())
        return _state["graph"]

    # ----- Endpoints -----

    @app.get("/health", response_model=HealthResponse)
    def health():
        """Health check — config validation and Orthanc connectivity."""
        cfg = _get_cfg()

        config_valid = True
        try:
            cfg.validate(require_orthanc=False, require_llm=True)
        except ConfigError:
            config_valid = False

        orthanc_ok = False
        if cfg.orthanc_url:
            info = check_connection(cfg.orthanc_url, cfg.orthanc_auth)
            orthanc_ok = info is not None

        from radassist import __version__
        return HealthResponse(
            status="ok" if config_valid else "degraded",
            orthanc_connected=orthanc_ok,
            config_valid=config_valid,
            version=__version__,
        )

    @app.post("/analyze", response_model=AnalyzeResponse)
    def analyze(req: AnalyzeRequest):
        """Analyze a single patient study."""
        graph = _get_graph()

        state = {
            "patient_id": req.patient_id,
            "study_id": req.study_id,
            "findings": [f.model_dump() for f in req.findings],
            "latest_analysis": req.latest_analysis,
            "penultimate_analysis": req.penultimate_analysis,
            "prior_studies": req.prior_studies,
        }

        try:
            result = graph.invoke(state)
        except Exception as exc:
            logger.exception("Analysis failed for %s", req.patient_id)
            raise HTTPException(status_code=500, detail=str(exc))

        output = result.get("final_output", {})
        return AnalyzeResponse(
            patient_id=output.get("patient_id", req.patient_id),
            study_id=output.get("study_id", req.study_id),
            recist_assessment=output.get("recist_assessment", {}),
            analysis=output.get("analysis", {}),
        )

    @app.post("/batch", response_model=BatchResponse)
    def batch(req: BatchRequest):
        """Analyze multiple patients in parallel."""
        cfg = _get_cfg()
        patients = [
            {
                "patient_id": p.patient_id,
                "study_id": p.study_id,
                "findings": [f.model_dump() for f in p.findings],
                "latest_analysis": p.latest_analysis,
                "penultimate_analysis": p.penultimate_analysis,
                "prior_studies": p.prior_studies,
            }
            for p in req.patients
        ]

        results = run_batch(patients, cfg, max_workers=req.max_workers)

        batch_results = []
        succeeded = 0
        failed = 0
        for r in results:
            if "error" in r and r["error"]:
                failed += 1
                batch_results.append(BatchResult(
                    patient_id=r.get("patient_id", ""),
                    error=r["error"],
                ))
            else:
                succeeded += 1
                batch_results.append(BatchResult(
                    patient_id=r.get("patient_id", ""),
                    final_output=r.get("final_output"),
                ))

        return BatchResponse(
            results=batch_results,
            total=len(results),
            succeeded=succeeded,
            failed=failed,
        )

    # ----- Trajectory prediction endpoints -----

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        """Run trajectory prediction on pre-built patient matrices."""
        import numpy as np
        from radprediction import PatientTrajectoryPredictor

        try:
            A = np.array(req.patient_matrix)
            X_profiles = [np.array(p) for p in req.reference_profiles]
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid matrix data: {exc}")

        predictor = PatientTrajectoryPredictor(
            normalize_weights=True,
            forecast_method="linear",
        )

        try:
            if req.with_uncertainty:
                result = predictor.predict_with_uncertainty(
                    A, X_profiles, H=req.forecast_horizon,
                    n_bootstrap=req.n_bootstrap,
                    confidence=req.confidence,
                )
                prediction_output = {
                    "predicted_future": result["prediction"].tolist(),
                    "forecast_horizon": req.forecast_horizon,
                    "dominant_profile_index": int(predictor.get_dominant_profile("future_mean")),
                    "mean_historical_weights": predictor.beta_historical_.mean(axis=1).tolist(),
                    "reconstruction_r_squared": predictor.reconstruction_error(A)["r_squared"],
                    "confidence_intervals": {
                        "lower": result["prediction_ci"]["lower"].tolist(),
                        "upper": result["prediction_ci"]["upper"].tolist(),
                    },
                }
            else:
                A_hat = predictor.fit_predict(A, X_profiles, H=req.forecast_horizon)
                errors = predictor.reconstruction_error(A)
                prediction_output = {
                    "predicted_future": A_hat.tolist(),
                    "forecast_horizon": req.forecast_horizon,
                    "dominant_profile_index": int(predictor.get_dominant_profile("future_mean")),
                    "mean_historical_weights": predictor.beta_historical_.mean(axis=1).tolist(),
                    "reconstruction_r_squared": errors["r_squared"],
                    "confidence_intervals": None,
                }
        except Exception as exc:
            logger.exception("Prediction failed for %s", req.patient_id)
            raise HTTPException(status_code=500, detail=str(exc))

        return PredictResponse(
            patient_id=req.patient_id,
            prediction=prediction_output,
        )

    @app.post("/predict/from-reports", response_model=PredictResponse)
    def predict_from_reports(req: PredictFromReportsRequest):
        """Predict trajectory directly from clinical reports.

        Uses the RadAssistEncoder (cyprien124/radassist GGUF) to convert
        report texts → numeric matrices, then runs NNLS prediction.
        """
        import numpy as np
        from radassist.report_to_matrix import RadAssistEncoder, generate_synthetic_matrix
        from radprediction import PatientTrajectoryPredictor

        cfg = _get_cfg()

        # Initialize encoder with config
        encoder = RadAssistEncoder(
            gguf_path=cfg.gguf_model_path,
            hf_token=cfg.hf_token,
            hf_repo=cfg.hf_model_repo,
            use_local=cfg.use_local_model,
            cloud_api_key=cfg.openai_api_key or cfg.openrouter_api_key,
            cloud_base_url=cfg.openai_base_url,
            cloud_model=cfg.openai_model,
        )

        if not encoder.is_ready:
            raise HTTPException(
                status_code=503,
                detail="No LLM backend available for report encoding. "
                       "Check HF_TOKEN and GGUF model configuration.",
            )

        try:
            # Encode target patient reports → matrix A (N_vars × T)
            A, var_names = encoder.encode_reports(req.patient_reports)

            # Encode reference patient reports → profile matrices
            X_profiles = []
            if req.reference_patient_reports:
                for ref_id, ref_reports in req.reference_patient_reports.items():
                    X_ref, _ = encoder.encode_reports(ref_reports)
                    X_profiles.append(X_ref)
            else:
                # Generate synthetic reference profiles as fallback
                T_total = A.shape[1] + req.forecast_horizon
                for archetype in ["improving", "stable", "deteriorating"]:
                    profile = generate_synthetic_matrix(
                        n_variables=A.shape[0],
                        n_timepoints=T_total,
                        archetype=archetype,
                        noise_level=0.05,
                    )
                    scale = np.mean(A) / (np.mean(profile[:, :A.shape[1]]) + 1e-8)
                    X_profiles.append(profile * scale)

            # Run NNLS prediction
            predictor = PatientTrajectoryPredictor(
                normalize_weights=True,
                forecast_method="linear",
            )
            A_hat = predictor.fit_predict(A, X_profiles, H=req.forecast_horizon)
            errors = predictor.reconstruction_error(A)

            prediction_output = {
                "predicted_future": A_hat.tolist(),
                "variable_names": var_names,
                "forecast_horizon": req.forecast_horizon,
                "encoder_backend": encoder.backend,
                "dominant_profile_index": int(predictor.get_dominant_profile("future_mean")),
                "mean_historical_weights": predictor.beta_historical_.mean(axis=1).tolist(),
                "reconstruction_r_squared": errors["r_squared"],
                "confidence_intervals": None,
            }
        except Exception as exc:
            logger.exception("Predict-from-reports failed for %s", req.patient_id)
            raise HTTPException(status_code=500, detail=str(exc))

        return PredictResponse(
            patient_id=req.patient_id,
            prediction=prediction_output,
        )

    return app


# Allow: python -m radassist.api
if __name__ == "__main__":
    import uvicorn

    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=8000)
