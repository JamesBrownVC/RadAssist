"""
Data schemas for the RadAssist pipeline.

Defines typed structures for workflow state, LLM extraction output,
RECIST classification results, and all intermediate data flowing
through the 7-node LangGraph pipeline.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# LLM extraction output
# ---------------------------------------------------------------------------

class Target(BaseModel):
    """A single measurable target lesion extracted from a report."""

    label: Optional[str] = None
    location: Optional[str] = None
    size: float = Field(description="Longest diameter in mm")
    unit: str = "mm"

    @field_validator("size")
    @classmethod
    def size_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Lesion size must be positive, got {v}")
        if v > 500:
            raise ValueError(f"Lesion size {v}mm is implausibly large (>500mm)")
        return v


class ExtractedReport(BaseModel):
    """Structured output expected from the LLM when extracting lesion data."""

    accession: Optional[str] = None
    targets: List[Target] = Field(default_factory=list)
    non_target_progression: bool = Field(
        default=False,
        description="Whether unequivocal non-target lesion progression was reported",
    )

    def get_diameters(self) -> List[float]:
        """Return a flat list of target diameters in mm."""
        return [t.size for t in self.targets]


# ---------------------------------------------------------------------------
# RECIST categories
# ---------------------------------------------------------------------------

class RecistCategory(str, Enum):
    CR = "CR"
    PR = "PR"
    SD = "SD"
    PD = "PD"
    ERROR = "ERROR"
    UNDEFINED = "UNDEFINED"


class RecistResult(BaseModel):
    category: str
    reason: str


class LesionAnalysis(BaseModel):
    true_new_lesions_mm: List[float] = Field(default_factory=list)
    reappeared_lesions_mm: List[float] = Field(default_factory=list)
    current_lesion_count: int = 0
    previous_lesion_count: int = 0
    lesion_matches: List[Dict[str, Any]] = Field(default_factory=list)
    history_sods: List[float] = Field(default_factory=list)
    current_sod: float = 0.0


class TrajectoryPrediction(BaseModel):
    predicted_future: List[List[float]] = Field(default_factory=list)
    variable_names: List[str] = Field(default_factory=list)
    forecast_horizon: int = 0
    dominant_profile_index: int = -1
    confidence_intervals: Optional[Dict[str, List[List[float]]]] = None
    mean_historical_weights: List[float] = Field(default_factory=list)
    reconstruction_r_squared: float = 0.0


# ---------------------------------------------------------------------------
# LangGraph workflow state (7-node pipeline)
# ---------------------------------------------------------------------------

class State(TypedDict, total=False):
    """Full state flowing through the 7-node LangGraph pipeline.

    Populated at each stage:
      Input         → patient_id, study_id, findings, latest_analysis, penultimate_analysis
      encode_reports → patient_matrix, matrix_variables, encoder_backend
      extract_lesions → extracted_t1, extracted_t2
      analyze_imagery → algo_findings
      reconcile      → recist_result, analysis, discrepancies
      retrieve_similar → similar_patients
      predict_trajectory → trajectory_prediction
      build_report   → final_output
    """

    # --- Input ---
    patient_id: str
    study_id: str
    findings: List[Dict[str, Any]]
    latest_analysis: str
    penultimate_analysis: str
    previous_studies: List[str]
    prior_studies: List[Dict[str, Any]]
    baseline_accession: Optional[str]

    # --- Node 1: encode_reports ---
    patient_matrix: List[List[float]]
    matrix_variables: List[str]
    encoder_backend: str

    # --- Node 2: extract_lesions ---
    extracted_t1: Dict[str, Any]
    extracted_t2: Dict[str, Any]
    extracted_history: List[Dict[str, Any]]

    # --- Node 3: analyze_imagery ---
    algo_findings: List[Dict[str, Any]]

    # --- Node 4: reconcile ---
    recist_result: Dict[str, Any]
    analysis: Dict[str, Any]
    discrepancies: List[Dict[str, Any]]

    # --- Node 5: retrieve_similar ---
    similar_patients: List[Dict[str, Any]]

    # --- Node 6: predict_trajectory ---
    trajectory_prediction: Dict[str, Any]

    # --- Node 7: build_report ---
    final_output: Dict[str, Any]
