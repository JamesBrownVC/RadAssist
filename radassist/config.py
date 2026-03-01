"""
Configuration loader — reads secrets and settings from environment variables.

Usage:
    from radassist.config import get_config
    cfg = get_config()
    print(cfg.orthanc_url)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Config:
    """Immutable application configuration loaded from environment."""

    # Orthanc DICOM server
    orthanc_url: str = ""
    orthanc_user: str = ""
    orthanc_password: str = ""

    # Encrypted Excel
    excel_file: str = "data.xlsx"
    excel_password: str = ""

    # OpenRouter / LLM (cloud fallback)
    openrouter_api_key: str = ""
    openai_model: str = "google/gemini-2.0-flash-001"
    openai_api_key: str = ""
    openai_base_url: str = "https://openrouter.ai/api/v1"

    # Local GGUF model (cyprien124/radassist)
    hf_token: str = ""
    hf_model_repo: str = "cyprien124/radassist"
    gguf_model_path: str = ""
    use_local_model: bool = True

    # Paths
    patients_folder: Path = field(default_factory=lambda: Path("input/PATIENTS_FOLDER"))
    output_file: Path = field(default_factory=lambda: Path("output_results.json"))
    results_dir: Path = field(default_factory=lambda: Path("results"))

    @property
    def orthanc_auth(self) -> tuple[str, str]:
        return (self.orthanc_user, self.orthanc_password)

    def validate(self, require_orthanc: bool = True, require_llm: bool = True) -> None:
        """Check that all required fields are populated."""
        missing: list[str] = []

        if require_orthanc:
            if not self.orthanc_url:
                missing.append("ORTHANC_URL")
            if not self.orthanc_user:
                missing.append("ORTHANC_USER")
            if not self.orthanc_password:
                missing.append("ORTHANC_PASSWORD")

        if require_llm:
            if not self.use_local_model and not self.openai_api_key:
                missing.append("OPENAI_API_KEY or OPENROUTER_API_KEY")

        if missing:
            raise ConfigError(
                f"Missing required environment variables: {', '.join(missing)}. "
                f"Copy .env.example to .env and fill in your values."
            )


def get_config(
    env_path: str | Path | None = None,
    *,
    validate: bool = False,
    require_orthanc: bool = True,
    require_llm: bool = True,
) -> Config:
    """Load configuration from environment variables (and optional .env file)."""
    load_dotenv(dotenv_path=env_path or ".env")

    api_key = os.getenv("OPENROUTER_API_KEY", os.getenv("OPENAI_API_KEY", ""))

    cfg = Config(
        orthanc_url=os.getenv("ORTHANC_URL", ""),
        orthanc_user=os.getenv("ORTHANC_USER", ""),
        orthanc_password=os.getenv("ORTHANC_PASSWORD", ""),
        excel_file=os.getenv("EXCEL_FILE", "data.xlsx"),
        excel_password=os.getenv("EXCEL_PASSWORD", ""),
        openrouter_api_key=api_key,
        openai_model=os.getenv("OPENAI_MODEL", "google/gemini-2.0-flash-001"),
        openai_api_key=api_key,
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
        hf_token=os.getenv("HF_TOKEN", ""),
        hf_model_repo=os.getenv("HF_MODEL_REPO", "cyprien124/radassist"),
        gguf_model_path=os.getenv("GGUF_MODEL_PATH", ""),
        use_local_model=os.getenv("USE_LOCAL_MODEL", "true").lower() in ("1", "true", "yes"),
        patients_folder=Path(os.getenv("PATIENTS_FOLDER", "input/PATIENTS_FOLDER")),
        output_file=Path(os.getenv("OUTPUT_FILE", "output_results.json")),
        results_dir=Path(os.getenv("RESULTS_DIR", "results")),
    )

    if validate:
        cfg.validate(require_orthanc=require_orthanc, require_llm=require_llm)

    return cfg
