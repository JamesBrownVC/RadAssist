"""
Data schemas for the RadAssist pipeline.

Defines typed structures for workflow state, LLM extraction output,
and RECIST classification results.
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
    """RECIST 1.1 response categories."""

    CR = "CR"   # Complete Response — all target lesions resolved
    PR = "PR"   # Partial Response — >=30% decrease from baseline
    SD = "SD"   # Stable Disease — neither PR nor PD
    PD = "PD"   # Progressive Disease — >=20% increase or new lesions
    ERROR = "ERROR"
    UNDEFINED = "UNDEFINED"


class RecistResult(BaseModel):
    """Result of a RECIST 1.1 classification."""

    category: str  # One of RecistCategory values
    reason: str


class LesionAnalysis(BaseModel):
    """Detailed lesion-level analysis produced alongside a RECIST result."""

    true_new_lesions_mm: List[float] = Field(default_factory=list)
    reappeared_lesions_mm: List[float] = Field(default_factory=list)
    current_lesion_count: int = 0
    previous_lesion_count: int = 0
    match_confidences: List[float] = Field(
        default_factory=list,
        description="0.0–1.0 confidence score per matched lesion pair",
    )


class TrajectoryPrediction(BaseModel):
    """Output of the patient trajectory prediction module."""

    predicted_future: List[List[float]] = Field(
        description="Predicted future states matrix (N_vars × H), row-major"
    )
    variable_names: List[str] = Field(default_factory=list)
    forecast_horizon: int = Field(description="Number of future time steps predicted")
    dominant_profile_index: int = Field(
        default=-1,
        description="Index of the most influential reference profile for the forecast",
    )
    confidence_intervals: Optional[Dict[str, List[List[float]]]] = Field(
        default=None,
        description="'lower' and 'upper' bound matrices (N_vars × H), row-major",
    )
    mean_historical_weights: List[float] = Field(
        default_factory=list,
        description="Average weight assigned to each reference profile during fitting",
    )
    reconstruction_r_squared: float = Field(
        default=0.0,
        description="R² score of the historical reconstruction (0–1)",
    )


# ---------------------------------------------------------------------------
# LangGraph workflow state
# ---------------------------------------------------------------------------

class State(TypedDict, total=False):
    """Full state dictionary flowing through the LangGraph pipeline.

    Fields populated at each stage:
        - Input: patient_id, study_id, findings, latest_analysis,
          penultimate_analysis, previous_studies, baseline_accession
        - After extract_previous: extracted_t1, extracted_t2
        - After detect_and_classify: recist_result, analysis
        - After build_output: final_output
    """

    # --- Input fields (set before pipeline runs) ---
    patient_id: str
    study_id: str
    findings: List[Dict[str, Any]]
    latest_analysis: str       # T-1 report text
    penultimate_analysis: str  # T-2 report text
    previous_studies: List[str]

    # Full history: ordered list of prior study dicts, each with
    # at least {"report_text": str} and optionally {"accession": str}.
    # When provided, ALL timepoints are extracted (not just T-1/T-2).
    prior_studies: List[Dict[str, Any]]

    # Explicit baseline — the accession number of the baseline study.
    # If not set, the earliest available timepoint is used.
    baseline_accession: Optional[str]

    # --- Computed by pipeline nodes ---
    extracted_t1: Dict[str, Any]
    extracted_t2: Dict[str, Any]
    # Full extracted history (when prior_studies provided)
    extracted_history: List[Dict[str, Any]]
    history_sods: List[float]
    recist_result: Dict[str, Any]
    analysis: Dict[str, Any]
    final_output: Dict[str, Any]

    # --- Trajectory prediction (optional, added by prediction node) ---
    trajectory_prediction: Dict[str, Any]
