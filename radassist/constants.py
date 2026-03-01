"""
RECIST 1.1 clinical thresholds and application configuration constants.

References:
    Eisenhauer et al. "New response evaluation criteria in solid tumours:
    Revised RECIST guideline (version 1.1)." European Journal of Cancer 45.2
    (2009): 228-247.
"""

# ---------------------------------------------------------------------------
# RECIST 1.1 thresholds
# ---------------------------------------------------------------------------

# Progressive Disease (PD): minimum percentage increase from nadir SOD
RECIST_PD_PCT_INCREASE: float = 20.0

# Progressive Disease (PD): minimum absolute increase in mm from nadir SOD
RECIST_PD_ABS_INCREASE_MM: float = 5.0

# Partial Response (PR): minimum percentage decrease from baseline SOD
RECIST_PR_PCT_DECREASE: float = -30.0

# ---------------------------------------------------------------------------
# Lesion matching
# ---------------------------------------------------------------------------

# Default diameter tolerance (mm) for matching lesions across time points.
# Lesions within this tolerance of each other are considered the same lesion.
LESION_MATCH_TOLERANCE_MM: float = 5.0

# ---------------------------------------------------------------------------
# LLM configuration
# ---------------------------------------------------------------------------

DEFAULT_LLM_MODEL: str = "google/gemini-2.0-flash-001"
DEFAULT_LLM_BASE_URL: str = "https://openrouter.ai/api/v1"
DEFAULT_LLM_TEMPERATURE: float = 0.0

# ---------------------------------------------------------------------------
# LLM retry configuration
# ---------------------------------------------------------------------------

LLM_MAX_RETRIES: int = 3
LLM_MIN_WAIT_SECONDS: float = 1.0
LLM_MAX_WAIT_SECONDS: float = 30.0
