"""
LangGraph workflow for RECIST analysis.

Defines the agentic pipeline:
    extract_previous → detect_and_classify → build_output

Each node reads from and writes to the shared State dictionary.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from radassist.audit import emit_audit
from radassist.config import Config, get_config
from radassist.constants import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TEMPERATURE,
    LLM_MAX_RETRIES,
    LLM_MAX_WAIT_SECONDS,
    LLM_MIN_WAIT_SECONDS,
)
from radassist.prompts import ACTIVE_EXTRACTION_PROMPT
from radassist.recist import (
    compute_recist,
    detect_true_new_lesions,
    match_by_diameter_optimal,
)
from radassist.rules import RECIST_V1_1
from radassist.schemas import ExtractedReport, State

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def _build_llm(config: Config) -> ChatOpenAI:
    """Create the LLM client with structured output for lesion extraction."""
    base = ChatOpenAI(
        model=DEFAULT_LLM_MODEL,
        temperature=DEFAULT_LLM_TEMPERATURE,
        api_key=config.openrouter_api_key,
        base_url=DEFAULT_LLM_BASE_URL,
    )
    return base.with_structured_output(ExtractedReport)


@retry(
    stop=stop_after_attempt(LLM_MAX_RETRIES),
    wait=wait_exponential(min=LLM_MIN_WAIT_SECONDS, max=LLM_MAX_WAIT_SECONDS),
    retry=retry_if_exception_type((TimeoutError, ConnectionError, OSError)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _extract_report(llm: Any, text: str) -> Dict[str, Any]:
    """Invoke the LLM to extract structured lesion data from a report.

    Retries with exponential backoff on transient failures (rate limits,
    timeouts, connection errors).

    Args:
        llm: ChatOpenAI instance with structured output.
        text: Raw radiological report text.

    Returns:
        Dict with keys ``accession``, ``targets``, and
        ``non_target_progression``.
    """
    prompt = ACTIVE_EXTRACTION_PROMPT.render(report_text=text)
    out: ExtractedReport = llm.invoke(prompt)
    return out.model_dump()


def _get_diameters(targets: list, key: str = "size") -> list[float]:
    """Extract numeric diameter values from a list of target dicts.

    Non-numeric or missing values are silently skipped. If any values are
    dropped, a warning is logged.

    Args:
        targets: List of dicts, each expected to have ``key`` as a numeric field.
        key: The dict key containing the diameter value.

    Returns:
        List of float diameter values.
    """
    result: list[float] = []
    skipped = 0
    for t in targets:
        val = t.get(key)
        if isinstance(val, (int, float)):
            result.append(float(val))
        else:
            skipped += 1
    if skipped:
        logger.warning("Skipped %d targets with non-numeric '%s' values", skipped, key)
    return result


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def node_extract_previous(state: State, *, llm: Any) -> Dict[str, Any]:
    """Extract structured lesion data from prior reports via LLM.

    Supports two modes:
        1. **Full history** (``prior_studies`` provided): extracts all
           timepoints and builds a complete ``history_sods`` list.
        2. **Legacy** (``latest_analysis`` + ``penultimate_analysis``):
           extracts T-1 and T-2 only.
    """
    prior_studies: List[Dict[str, Any]] = state.get("prior_studies", [])

    if prior_studies:
        # Full history mode — extract all prior timepoints
        extracted_history: List[Dict[str, Any]] = []
        for study in prior_studies:
            report_text = study.get("report_text", "")
            if report_text:
                extracted = _extract_report(llm, report_text)
                extracted["accession"] = study.get("accession", extracted.get("accession"))
                extracted_history.append(extracted)
            else:
                logger.warning("Skipping study with empty report_text: %s",
                               study.get("accession", "unknown"))

        # Build SOD history (oldest → newest)
        history_sods = [
            sum(_get_diameters(ex.get("targets", [])))
            for ex in extracted_history
        ]

        # T-1 and T-2 for backward compatibility
        t1 = extracted_history[-1] if len(extracted_history) >= 1 else {}
        t2 = extracted_history[-2] if len(extracted_history) >= 2 else {}

        emit_audit(
            "extract_previous",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={"mode": "full_history", "num_studies": len(prior_studies)},
            outputs={
                "num_extracted": len(extracted_history),
                "history_sods": history_sods,
            },
            prompt_version=ACTIVE_EXTRACTION_PROMPT.version,
        )

        return {
            "extracted_t1": t1,
            "extracted_t2": t2,
            "extracted_history": extracted_history,
            "history_sods": history_sods,
        }

    else:
        # Legacy mode — T-1 and T-2 only
        t1 = _extract_report(llm, state["latest_analysis"])
        t2 = _extract_report(llm, state["penultimate_analysis"])

        # Build SOD history from available timepoints
        history_sods: list[float] = []
        t2_diams = _get_diameters(t2.get("targets", []))
        t1_diams = _get_diameters(t1.get("targets", []))
        if t2_diams:
            history_sods.append(sum(t2_diams))
        if t1_diams:
            history_sods.append(sum(t1_diams))

        emit_audit(
            "extract_previous",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={"mode": "legacy", "num_studies": 2},
            outputs={
                "t1_targets": len(t1.get("targets", [])),
                "t2_targets": len(t2.get("targets", [])),
                "history_sods": history_sods,
            },
            prompt_version=ACTIVE_EXTRACTION_PROMPT.version,
        )

        return {
            "extracted_t1": t1,
            "extracted_t2": t2,
            "extracted_history": [],
            "history_sods": history_sods,
        }


def node_detect_and_classify(state: State) -> Dict[str, Any]:
    """Run lesion matching and RECIST classification.

    Baseline selection:
        Uses the earliest available timepoint from history.
        Falls back to T-2 → T-1 if no full history is available.

    Non-target progression:
        1. Manual override from ``state["findings"]["flags"]`` (highest priority)
        2. LLM extraction from T-1 report (via ``extracted_t1["non_target_progression"]``)
        3. Default: False
    """
    try:
        t1 = _get_diameters(state.get("extracted_t1", {}).get("targets", []))
        t2 = _get_diameters(state.get("extracted_t2", {}).get("targets", []))
        t_current = _get_diameters(state.get("findings", []), key="diameter_mm")

        true_new, reappeared = detect_true_new_lesions(t2, t1, t_current)

        # Full match with confidence scoring
        match_result = match_by_diameter_optimal(t1, t_current)

        # Use precomputed history_sods if available, otherwise build from T-1/T-2
        history_sods: list[float] = list(state.get("history_sods", []))
        if not history_sods:
            if t2:
                history_sods.append(sum(t2))
            if t1:
                history_sods.append(sum(t1))

        # Baseline: earliest available timepoint
        extracted_history = state.get("extracted_history", [])
        if extracted_history:
            baseline_diams = _get_diameters(extracted_history[0].get("targets", []))
        else:
            baseline_diams = t2 if t2 else t1

        # --- Non-target progression detection ---
        # Priority 1: manual override from findings flags
        non_target_prog = False
        findings_raw = state.get("findings", [])
        if isinstance(findings_raw, dict):
            manual_flag = findings_raw.get("flags", {}).get(
                "unequivocal_non_target_progression"
            )
            if manual_flag is not None:
                non_target_prog = bool(manual_flag)
            else:
                # Priority 2: LLM extraction from T-1 report
                non_target_prog = bool(
                    state.get("extracted_t1", {}).get("non_target_progression", False)
                )
        else:
            # Priority 2: LLM extraction from T-1 report
            non_target_prog = bool(
                state.get("extracted_t1", {}).get("non_target_progression", False)
            )

        category, reason = compute_recist(
            baseline_targets=baseline_diams,
            history_sods=history_sods,
            current_targets=t_current,
            true_new_count=len(true_new),
            non_target_progression=non_target_prog,
        )

        analysis = {
            "true_new_lesions_mm": true_new,
            "reappeared_lesions_mm": reappeared,
            "current_lesion_count": len(t_current),
            "previous_lesion_count": len(t1),
            "match_confidences": match_result.confidences,
        }

        # Structured audit record for the clinical decision
        emit_audit(
            "detect_and_classify",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={
                "sod_baseline": sum(baseline_diams) if baseline_diams else 0,
                "sod_current": sum(t_current) if t_current else 0,
                "sod_nadir": min(history_sods) if history_sods else 0,
                "t_current": t_current,
                "t1": t1,
                "t2": t2,
                "baseline_source": (
                    f"T-{len(extracted_history)}"
                    if extracted_history
                    else ("T-2" if t2 else "T-1")
                ),
                "non_target_progression": non_target_prog,
            },
            outputs=analysis,
            decision=category,
            reasoning=reason,
        )

        return {
            "recist_result": {"category": category, "reason": reason},
            "analysis": analysis,
        }

    except Exception as exc:
        logger.exception("Classification failed for patient=%s study=%s",
                         state.get("patient_id"), state.get("study_id"))
        emit_audit(
            "detect_and_classify",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            error=str(exc),
        )
        return {
            "recist_result": {"category": "ERROR", "reason": str(exc)},
            "analysis": {
                "true_new_lesions_mm": [],
                "reappeared_lesions_mm": [],
                "current_lesion_count": 0,
                "previous_lesion_count": 0,
                "match_confidences": [],
            },
        }


def node_build_json_output(state: State) -> Dict[str, Any]:
    """Assemble the final structured JSON output."""
    output = {
        "patient_id": state.get("patient_id"),
        "study_id": state.get("study_id"),
        "recist_assessment": state.get("recist_result"),
        "analysis": state.get("analysis"),
    }
    return {"final_output": output}


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(config: Config | None = None) -> Any:
    """Construct and compile the LangGraph RECIST pipeline.

    Args:
        config: Application configuration. If None, loads from environment.

    Returns:
        Compiled LangGraph ready to be invoked with ``graph.invoke(state)``.
    """
    if config is None:
        config = get_config()

    llm = _build_llm(config)

    g = StateGraph(State)

    # Bind the LLM to the extraction node
    g.add_node("extract_previous", lambda s: node_extract_previous(s, llm=llm))
    g.add_node("detect_and_classify", node_detect_and_classify)
    g.add_node("build_output", node_build_json_output)

    g.set_entry_point("extract_previous")
    g.add_edge("extract_previous", "detect_and_classify")
    g.add_edge("detect_and_classify", "build_output")
    g.add_edge("build_output", END)

    return g.compile()
