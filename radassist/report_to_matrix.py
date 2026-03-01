"""
Clinical Report → Matrix Converter (Placeholder)
=================================================

This module will house the fine-tuned LLM that converts free-text clinical
reports into structured numerical matrices suitable for
`PatientTrajectoryPredictor`.

Pipeline (future):
    1. Receive N clinical reports (one per timepoint)
    2. LLM extracts structured clinical variables from each report
    3. Assemble into matrix A ∈ R^{N_vars × T} for the target patient
    4. Optionally build reference profile matrices X_k from cohort data

Status: PLACEHOLDER — awaiting fine-tuned LLM integration.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Clinical variable registry
# ---------------------------------------------------------------------------

#: Default clinical variables extracted from reports.
#: These will be the rows of the patient matrix A.
DEFAULT_CLINICAL_VARIABLES = [
    "tumor_size_mm",           # Longest diameter of target lesion
    "sum_of_diameters_mm",     # SOD across all target lesions
    "lesion_count",            # Number of measurable lesions
    "non_target_status",       # 0 = absent/stable, 1 = progressed
    "new_lesion_flag",         # 0 = no new lesions, 1 = new lesions detected
    "performance_status",      # ECOG score (0-4)
    "tumor_density_hu",        # CT Hounsfield units (when available)
    "enhancement_pattern",     # 0 = none, 1 = rim, 2 = heterogeneous, 3 = homogeneous
]


# ---------------------------------------------------------------------------
# Placeholder functions
# ---------------------------------------------------------------------------

def extract_patient_matrix(
    reports: List[str],
    variable_names: Optional[List[str]] = None,
    *,
    model_name: str = "radassist-report-encoder-v1",
) -> Tuple[np.ndarray, List[str]]:
    """
    Convert a chronological list of clinical reports into a patient matrix.

    Parameters
    ----------
    reports : list of str
        Chronologically ordered clinical report texts (one per timepoint).
        reports[0] is the earliest, reports[-1] is the most recent.
    variable_names : list of str or None
        Clinical variables to extract. Defaults to DEFAULT_CLINICAL_VARIABLES.
    model_name : str
        Identifier for the fine-tuned LLM to use for extraction.

    Returns
    -------
    A : np.ndarray, shape (N_vars, T)
        Patient state matrix where each column is a timepoint and each
        row is a clinical variable. May contain NaN for missing values.
    variable_names : list of str
        Names of the clinical variables (row labels).

    Raises
    ------
    NotImplementedError
        Always — this is a placeholder awaiting the fine-tuned LLM.
    """
    if variable_names is None:
        variable_names = DEFAULT_CLINICAL_VARIABLES

    raise NotImplementedError(
        f"Report-to-matrix conversion is not yet implemented. "
        f"This requires the fine-tuned LLM '{model_name}' which is "
        f"currently in development. Expected input: {len(reports)} reports "
        f"→ matrix of shape ({len(variable_names)}, {len(reports)})."
    )


def extract_reference_profiles(
    cohort_reports: Dict[str, List[str]],
    variable_names: Optional[List[str]] = None,
    *,
    model_name: str = "radassist-report-encoder-v1",
) -> Tuple[List[np.ndarray], List[str], List[str]]:
    """
    Convert a cohort of patient report histories into reference profile matrices.

    Parameters
    ----------
    cohort_reports : dict of {patient_id: list of str}
        Mapping from patient ID to chronological list of reports.
    variable_names : list of str or None
        Clinical variables to extract. Defaults to DEFAULT_CLINICAL_VARIABLES.
    model_name : str
        Identifier for the fine-tuned LLM.

    Returns
    -------
    X_profiles : list of np.ndarray
        K reference profile matrices, each shape (N_vars, T_k).
    variable_names : list of str
        Column labels.
    patient_ids : list of str
        Patient IDs corresponding to each profile.

    Raises
    ------
    NotImplementedError
        Always — placeholder.
    """
    if variable_names is None:
        variable_names = DEFAULT_CLINICAL_VARIABLES

    raise NotImplementedError(
        f"Reference profile extraction is not yet implemented. "
        f"This requires the fine-tuned LLM '{model_name}'. "
        f"Expected input: {len(cohort_reports)} patient histories."
    )


def generate_synthetic_matrix(
    n_variables: int = 8,
    n_timepoints: int = 10,
    archetype: str = "stable",
    noise_level: float = 0.1,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a synthetic patient matrix for testing and development.

    This allows the prediction pipeline to be tested end-to-end before
    the fine-tuned LLM is ready.

    Parameters
    ----------
    n_variables : int
        Number of clinical variables (rows).
    n_timepoints : int
        Number of time steps (columns).
    archetype : str
        One of 'improving', 'stable', 'deteriorating'.
    noise_level : float
        Standard deviation of Gaussian noise added to the signal.
    random_state : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (n_variables, n_timepoints)
    """
    rng = np.random.RandomState(random_state)
    t = np.linspace(0, 1, n_timepoints)

    A = np.zeros((n_variables, n_timepoints))
    for n in range(n_variables):
        base = rng.uniform(1, 5)
        if archetype == "improving":
            trend = -2 * t  # decreasing
        elif archetype == "deteriorating":
            trend = 3 * t   # increasing
        elif archetype == "stable":
            trend = np.zeros_like(t)
        else:
            raise ValueError(f"Unknown archetype '{archetype}'. Use 'improving', 'stable', or 'deteriorating'.")

        A[n, :] = base + trend + rng.normal(0, noise_level, n_timepoints)

    return np.maximum(A, 0)
