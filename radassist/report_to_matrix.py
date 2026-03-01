"""
Clinical Report → Matrix Converter
====================================

Uses the fine-tuned GGUF model (cyprien124/radassist) to transform
free-text clinical reports into structured numerical vectors.

Architecture:
    - RadAssistEncoder: loads GGUF locally via llama-cpp-python
    - Fallback: OpenRouter/Gemini if local model unavailable
    - Each report → one column vector of clinical variables
    - Stack columns → patient matrix A ∈ R^{N_vars × T}

This module is an MCP-style TOOL: it does ONE thing (encode text → numbers)
with a minimal, focused prompt to avoid hallucination.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Clinical variables we extract (rows of the matrix)
CLINICAL_VARIABLES = [
    "tumor_size_mm",
    "sum_of_diameters_mm",
    "lesion_count",
    "non_target_status",
    "new_lesion_flag",
    "performance_status",
    "tumor_density_hu",
    "enhancement_pattern",
]

# Minimal, focused extraction prompt — ask for ONLY numbers, no prose
EXTRACTION_PROMPT = """You are a structured data extractor. Given a radiology report, extract ONLY these 8 numeric values. Output ONLY valid JSON, nothing else.

Variables:
1. tumor_size_mm: largest target lesion diameter in mm (float, 0 if not mentioned)
2. sum_of_diameters_mm: sum of all target lesion diameters in mm (float, 0 if not mentioned)
3. lesion_count: number of measurable target lesions (int, 0 if not mentioned)
4. non_target_status: 0=absent/stable, 1=progressed (int)
5. new_lesion_flag: 0=no new lesions, 1=new lesions detected (int)
6. performance_status: ECOG score 0-4 (int, -1 if not mentioned)
7. tumor_density_hu: Hounsfield units (float, -1 if not available)
8. enhancement_pattern: 0=none, 1=rim, 2=heterogeneous, 3=homogeneous (int, -1 if not mentioned)

Report:
{report_text}

JSON output:"""


class RadAssistEncoder:
    """
    MCP-style tool: Report Text → Numeric Vector.

    Loads cyprien124/radassist GGUF model for local inference.
    Falls back to cloud LLM if local model unavailable.
    """

    def __init__(
        self,
        gguf_path: Optional[str] = None,
        hf_token: Optional[str] = None,
        hf_repo: str = "cyprien124/radassist",
        use_local: bool = True,
        cloud_api_key: Optional[str] = None,
        cloud_base_url: str = "https://openrouter.ai/api/v1",
        cloud_model: str = "google/gemini-2.0-flash-001",
    ):
        self._model = None
        self._cloud_client = None
        self._use_local = use_local
        self._cloud_model = cloud_model

        if use_local:
            self._init_local(gguf_path, hf_token, hf_repo)

        if self._model is None and cloud_api_key:
            self._init_cloud(cloud_api_key, cloud_base_url)

    def _init_local(self, gguf_path: Optional[str], hf_token: Optional[str], hf_repo: str):
        """Try to load the GGUF model locally."""
        try:
            from llama_cpp import Llama
        except ImportError:
            logger.warning("llama-cpp-python not installed. Falling back to cloud LLM.")
            return

        # Resolve GGUF path
        model_path = self._resolve_gguf_path(gguf_path, hf_token, hf_repo)
        if not model_path:
            logger.warning("GGUF model not found. Falling back to cloud LLM.")
            return

        try:
            logger.info(f"Loading GGUF model: {model_path}")
            self._model = Llama(
                model_path=str(model_path),
                n_ctx=2048,
                n_gpu_layers=-1,
                verbose=False,
            )
            logger.info("Local GGUF model loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load GGUF model: {e}. Falling back to cloud.")
            self._model = None

    def _resolve_gguf_path(self, gguf_path: Optional[str], hf_token: Optional[str], hf_repo: str) -> Optional[Path]:
        """Find or download the GGUF file."""
        # 1. Explicit path
        if gguf_path and Path(gguf_path).exists():
            return Path(gguf_path)

        # 2. Check common local paths
        search_dirs = [
            Path("model"),
            Path("model_cache"),
            Path.home() / ".cache" / "radassist",
            Path.home() / ".cache" / "huggingface",
        ]
        for base in search_dirs:
            if not base.exists():
                continue
            # Direct file
            for name in ["radassist.gguf", "model.gguf"]:
                if (base / name).exists():
                    return base / name
            # Recursive search (HF hub cache structure)
            for gguf in base.rglob("*.gguf"):
                logger.info(f"Found GGUF model: {gguf}")
                return gguf

        # 3. Try downloading from HuggingFace
        if hf_token:
            try:
                from huggingface_hub import hf_hub_download, list_repo_files

                # List repo files to find the actual GGUF filename
                try:
                    files = list_repo_files(hf_repo, token=hf_token)
                    gguf_files = [f for f in files if f.endswith(".gguf")]
                    target = gguf_files[0] if gguf_files else "radassist.gguf"
                except Exception:
                    target = "radassist.gguf"

                logger.info(f"Downloading {target} from {hf_repo}...")
                path = hf_hub_download(
                    repo_id=hf_repo,
                    filename=target,
                    token=hf_token,
                    cache_dir=str(Path.home() / ".cache" / "radassist"),
                )
                logger.info(f"Model downloaded to: {path}")
                return Path(path)
            except Exception as e:
                logger.warning(f"Failed to download model from HF: {e}")

        return None

    def _init_cloud(self, api_key: str, base_url: str):
        """Initialize OpenAI-compatible cloud client as fallback."""
        try:
            from openai import OpenAI
            self._cloud_client = OpenAI(api_key=api_key, base_url=base_url)
            logger.info("Cloud LLM fallback initialized.")
        except ImportError:
            logger.warning("openai package not installed. No LLM available.")

    @property
    def is_ready(self) -> bool:
        return self._model is not None or self._cloud_client is not None

    @property
    def backend(self) -> str:
        if self._model is not None:
            return "local_gguf"
        elif self._cloud_client is not None:
            return "cloud_llm"
        return "none"

    def encode_report(self, report_text: str) -> np.ndarray:
        """
        Encode a single clinical report → numeric vector.

        Returns:
            np.ndarray of shape (N_vars,) = (8,)
        """
        prompt = EXTRACTION_PROMPT.format(report_text=report_text)

        if self._model is not None:
            raw = self._run_local(prompt)
        elif self._cloud_client is not None:
            raw = self._run_cloud(prompt)
        else:
            logger.warning("No LLM available. Returning zeros.")
            return np.zeros(len(CLINICAL_VARIABLES))

        return self._parse_response(raw)

    def encode_reports(self, reports: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        Encode multiple reports → patient matrix.

        Returns:
            A: np.ndarray of shape (N_vars, T)
            variable_names: list of variable names
        """
        columns = []
        for i, report in enumerate(reports):
            logger.info(f"Encoding report {i + 1}/{len(reports)}...")
            col = self.encode_report(report)
            columns.append(col)

        A = np.column_stack(columns) if columns else np.zeros((len(CLINICAL_VARIABLES), 0))
        return A, CLINICAL_VARIABLES.copy()

    def _run_local(self, prompt: str) -> str:
        """Run inference on the local GGUF model."""
        output = self._model(
            prompt,
            max_tokens=256,
            temperature=0.0,
            stop=["```", "\n\n"],
        )
        return output["choices"][0]["text"].strip()

    def _run_cloud(self, prompt: str) -> str:
        """Run inference on the cloud LLM."""
        response = self._cloud_client.chat.completions.create(
            model=self._cloud_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=256,
        )
        return response.choices[0].message.content.strip()

    def _parse_response(self, raw: str) -> np.ndarray:
        """Parse JSON response into numeric vector. Robust to LLM formatting."""
        # Strip markdown code fences if present
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
        text = text.strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON object in the response
            import re
            match = re.search(r'\{[^}]+\}', text, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse LLM response: {text[:200]}")
                    return np.zeros(len(CLINICAL_VARIABLES))
            else:
                logger.warning(f"No JSON found in LLM response: {text[:200]}")
                return np.zeros(len(CLINICAL_VARIABLES))

        vector = []
        for var in CLINICAL_VARIABLES:
            val = data.get(var, 0)
            try:
                vector.append(float(val))
            except (ValueError, TypeError):
                vector.append(0.0)

        return np.array(vector)


# ---------------------------------------------------------------------------
# Convenience function for synthetic testing
# ---------------------------------------------------------------------------

def generate_synthetic_matrix(
    n_variables: int = 8,
    n_timepoints: int = 10,
    archetype: str = "stable",
    noise_level: float = 0.1,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Generate a synthetic patient matrix for testing."""
    rng = np.random.RandomState(random_state)
    t = np.linspace(0, 1, n_timepoints)

    A = np.zeros((n_variables, n_timepoints))
    for n in range(n_variables):
        base = rng.uniform(1, 5)
        if archetype == "improving":
            trend = -2 * t
        elif archetype == "deteriorating":
            trend = 3 * t
        elif archetype == "stable":
            trend = np.zeros_like(t)
        else:
            raise ValueError(f"Unknown archetype '{archetype}'.")

        A[n, :] = base + trend + rng.normal(0, noise_level, n_timepoints)

    return np.maximum(A, 0)
