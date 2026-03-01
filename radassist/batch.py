"""
Batch processing — run the RECIST pipeline for multiple patients in parallel.

Usage:
    from radassist.batch import run_batch

    results = run_batch(
        patients=[{"patient_id": "P001", ...}, {"patient_id": "P002", ...}],
        config=get_config(),
        max_workers=4,
    )
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional

from radassist.config import Config, get_config
from radassist.graph import build_graph

logger = logging.getLogger(__name__)


def run_batch(
    patients: List[Dict[str, Any]],
    config: Config | None = None,
    *,
    max_workers: int = 4,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> List[Dict[str, Any]]:
    """Process multiple patients through the RECIST pipeline in parallel.

    Each patient dict must contain the fields expected by the LangGraph
    pipeline (see ``State`` in ``schemas.py``).

    Args:
        patients: List of patient state dicts.
        config: Application configuration. If None, loads from environment.
        max_workers: Maximum number of concurrent LLM invocations.
        on_progress: Optional callback ``(completed, total, patient_id) → None``
            invoked after each patient finishes.

    Returns:
        List of result dicts, one per patient.  Each contains either
        ``final_output`` on success or ``error`` on failure.  Order matches
        the input list.
    """
    if config is None:
        config = get_config()

    graph = build_graph(config)
    results: List[Dict[str, Any]] = [{}] * len(patients)
    completed = 0

    def _process_one(idx: int, patient: Dict[str, Any]) -> Dict[str, Any]:
        pid = patient.get("patient_id", f"unknown-{idx}")
        try:
            result = graph.invoke(patient)
            return {"index": idx, "patient_id": pid, "final_output": result.get("final_output")}
        except Exception as exc:
            logger.exception("Batch: patient %s failed", pid)
            return {"index": idx, "patient_id": pid, "error": str(exc)}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_process_one, i, p): i
            for i, p in enumerate(patients)
        }

        for future in as_completed(futures):
            result = future.result()
            idx = result["index"]
            results[idx] = result
            completed += 1

            if on_progress:
                on_progress(completed, len(patients), result.get("patient_id", ""))

            logger.info(
                "Batch progress: %d/%d complete (patient=%s)",
                completed, len(patients), result.get("patient_id"),
            )

    return results
