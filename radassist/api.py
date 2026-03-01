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

    return app


# Allow: python -m radassist.api
if __name__ == "__main__":
    import uvicorn

    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=8000)
