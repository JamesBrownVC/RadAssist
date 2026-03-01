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

    # OpenRouter / LLM
    openrouter_api_key: str = ""

    # Paths
    patients_folder: Path = field(default_factory=lambda: Path("input/PATIENTS_FOLDER"))
    output_file: Path = field(default_factory=lambda: Path("output_results.json"))

    @property
    def orthanc_auth(self) -> tuple[str, str]:
        return (self.orthanc_user, self.orthanc_password)

    def validate(self, require_orthanc: bool = True, require_llm: bool = True) -> None:
        """Check that all required fields are populated.

        Args:
            require_orthanc: If True, validate Orthanc credentials are present.
            require_llm: If True, validate OpenRouter API key is present.

        Raises:
            ConfigError: With a message listing all missing variables.
        """
        missing: list[str] = []

        if require_orthanc:
            if not self.orthanc_url:
                missing.append("ORTHANC_URL")
            if not self.orthanc_user:
                missing.append("ORTHANC_USER")
            if not self.orthanc_password:
                missing.append("ORTHANC_PASSWORD")

        if require_llm:
            if not self.openrouter_api_key:
                missing.append("OPENROUTER_API_KEY")

        if not self.excel_password:
            missing.append("EXCEL_PASSWORD")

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
    """Load configuration from environment variables (and optional .env file).

    Args:
        env_path: Path to a .env file. Defaults to '.env' in the current directory.
        validate: If True, immediately validate that required vars are set.
        require_orthanc: Whether Orthanc credentials are required (for validation).
        require_llm: Whether the LLM API key is required (for validation).

    Returns:
        Populated Config instance.

    Raises:
        ConfigError: If validate=True and required variables are missing.
    """
    load_dotenv(dotenv_path=env_path or ".env")

    cfg = Config(
        orthanc_url=os.getenv("ORTHANC_URL", ""),
        orthanc_user=os.getenv("ORTHANC_USER", ""),
        orthanc_password=os.getenv("ORTHANC_PASSWORD", ""),
        excel_file=os.getenv("EXCEL_FILE", "data.xlsx"),
        excel_password=os.getenv("EXCEL_PASSWORD", ""),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
        patients_folder=Path(os.getenv("PATIENTS_FOLDER", "input/PATIENTS_FOLDER")),
        output_file=Path(os.getenv("OUTPUT_FILE", "output_results.json")),
    )

    if validate:
        cfg.validate(require_orthanc=require_orthanc, require_llm=require_llm)

    return cfg
