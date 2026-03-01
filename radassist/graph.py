"""
LangGraph Agentic Pipeline — MCP-Style Tool Orchestration
============================================================

The central LLM acts as a coordinator that calls focused, minimal-prompt
TOOLS. Each tool does ONE thing well and returns structured data.
The LLM never hallucinates clinical data — it only orchestrates.

Pipeline (7 nodes):
    1. encode_reports     → Report text → matrix (GGUF tool)
    2. extract_lesions    → Report text → labeled lesion list (Gemini tool)
    3. analyze_imagery    → DICOM SEG → algorithmic measurements (imaging tool)
    4. reconcile          → Deterministic RECIST + discrepancy detection
    5. retrieve_similar   → ClinicalBERT → top-K similar patients (retrieval tool)
    6. predict_trajectory → NNLS → T+K forecast (prediction tool)
    7. build_report       → Assemble final one-pager + appendix JSON

All clinical logic is delegated to production-grade modules:
    - recist.py      → match_by_diameter_optimal, detect_true_new_lesions, compute_recist
    - rules.py       → RecistRuleset (configurable thresholds)
    - prompts.py     → versioned extraction prompts for audit trail
    - audit.py       → JSON-lines compliance logging
    - extraction.py  → DICOM SEG parsing
"""

from __future__ import annotations

import json
import logging
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
from langgraph.graph import StateGraph, END

from radassist.schemas import State, ExtractedReport
from radassist.config import Config
from radassist.recist import (
    match_by_diameter_optimal,
    detect_true_new_lesions,
    compute_recist,
    MatchResult,
)
from radassist.rules import RECIST_V1_1
from radassist.prompts import ACTIVE_EXTRACTION_PROMPT
from radassist.audit import emit_audit

logger = logging.getLogger(__name__)


# =========================================================================
# Build the 7-node pipeline
# =========================================================================

def build_graph(config: Config):
    """
    Construct the LangGraph with MCP-style tool-calling nodes.

    Each node is a focused tool that does ONE thing.
    The graph orchestrates the sequence — no single LLM call
    is asked to do too much.

    All RECIST logic is deterministic and delegated to recist.py.
    Every node emits an audit record for compliance.
    """
    from langchain_openai import ChatOpenAI

    # Cloud LLM for structured extraction (2 focused calls max)
    llm_base = ChatOpenAI(
        model=config.openai_model,
        temperature=0,
        api_key=config.openai_api_key or config.openrouter_api_key,
        base_url=config.openai_base_url,
    )
    llm_extract = llm_base.with_structured_output(ExtractedReport)

    # ── NODE 1: Encode reports → matrix (GGUF tool) ──────────────────────
    def node_encode_reports(state: State) -> Dict[str, Any]:
        """TOOL: text → condensed numeric matrix using RadAssist GGUF model."""
        from radassist.report_to_matrix import RadAssistEncoder

        logger.info("[Node 1/7 · Encoder] Encoding clinical reports → matrix...")
        encoder = RadAssistEncoder(
            gguf_path=config.gguf_model_path,
            hf_token=config.hf_token,
            hf_repo=config.hf_model_repo,
            use_local=config.use_local_model,
            cloud_api_key=config.openai_api_key or config.openrouter_api_key,
            cloud_base_url=config.openai_base_url,
            cloud_model=config.openai_model,
        )

        reports = []
        if state.get("penultimate_analysis"):
            reports.append(state["penultimate_analysis"])
        if state.get("latest_analysis"):
            reports.append(state["latest_analysis"])

        if reports:
            matrix, var_names = encoder.encode_reports(reports)
            result = {
                "patient_matrix": matrix.tolist(),
                "matrix_variables": var_names,
                "encoder_backend": encoder.backend,
            }
        else:
            result = {"patient_matrix": [], "matrix_variables": [], "encoder_backend": "none"}

        emit_audit(
            "encode_reports",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={"n_reports": len(reports)},
            outputs={"backend": result.get("encoder_backend"), "matrix_shape": f"{len(result.get('matrix_variables', []))}x{len(reports)}"},
        )
        return result

    # ── NODE 2: Extract labeled lesions (Gemini tool) ────────────────────
    def node_extract_lesions(state: State) -> Dict[str, Any]:
        """TOOL: text → structured lesion list (F1, F2, ...) via Gemini."""
        logger.info("[Node 2/7 · Gemini] Extracting labeled lesions from reports...")

        # Use the versioned prompt from prompts.py for audit trail
        prompt_version = ACTIVE_EXTRACTION_PROMPT.version

        def extract_one(text: str) -> Dict[str, Any]:
            if not text:
                return {"accession": None, "targets": [], "non_target_progression": False}
            rendered = ACTIVE_EXTRACTION_PROMPT.render(report_text=text)
            try:
                out = llm_extract.invoke(rendered)
                return out.model_dump()
            except Exception as e:
                logger.warning(f"LLM extraction failed: {e}")
                return {"accession": None, "targets": [], "non_target_progression": False}

        t1 = extract_one(state.get("latest_analysis", ""))
        t2 = extract_one(state.get("penultimate_analysis", ""))

        emit_audit(
            "extract_lesions",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={"has_t1": bool(state.get("latest_analysis")), "has_t2": bool(state.get("penultimate_analysis"))},
            outputs={"t1_targets": len(t1.get("targets", [])), "t2_targets": len(t2.get("targets", []))},
            prompt_version=prompt_version,
        )
        return {"extracted_t1": t1, "extracted_t2": t2}

    # ── NODE 3: Analyze imagery (imaging tool) ───────────────────────────
    def node_analyze_imagery(state: State) -> Dict[str, Any]:
        """TOOL: DICOM SEG → algorithmic tumor measurements."""
        logger.info("[Node 3/7 · Imaging] Extracting measurements from DICOM segmentation...")

        # Use findings from input if already provided (from notebook pipeline)
        if state.get("findings"):
            algo_findings = state["findings"]
        else:
            # Try to extract from DICOM files using the production extraction module
            try:
                from radassist.imaging import extract_segmentation_findings
                patients_dir = str(config.patients_folder)
                algo_findings = extract_segmentation_findings(patients_dir)
            except Exception as e:
                logger.warning(f"DICOM extraction failed: {e}")
                algo_findings = []

        emit_audit(
            "analyze_imagery",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={"source": "pre-provided" if state.get("findings") else "dicom_scan"},
            outputs={"n_findings": len(algo_findings)},
        )
        return {"algo_findings": algo_findings}

    # ── NODE 4: Reconciliation (Deterministic RECIST — no LLM) ───────────
    def node_reconcile(state: State) -> Dict[str, Any]:
        """
        DETERMINISTIC: compare matrix data vs algorithmic measurements.
        All RECIST logic delegated to recist.py (Hungarian matching,
        new lesion detection, classification).
        """
        logger.info("[Node 4/7 · Reconcile] Running deterministic RECIST classification...")

        # Extract sizes from report extractions
        t1_targets = state.get("extracted_t1", {}).get("targets", [])
        t2_targets = state.get("extracted_t2", {}).get("targets", [])

        t1_sizes = [t.get("size", t.get("diameter_mm", 0)) for t in t1_targets
                    if isinstance(t.get("size", t.get("diameter_mm")), (int, float))]
        t2_sizes = [t.get("size", t.get("diameter_mm", 0)) for t in t2_targets
                    if isinstance(t.get("size", t.get("diameter_mm")), (int, float))]

        algo_sizes = [f.get("diameter_mm", 0) for f in state.get("algo_findings", [])
                      if isinstance(f.get("diameter_mm"), (int, float))]

        # ────── RECIST via production module (recist.py) ──────
        # Optimal Hungarian matching for lesion correspondence
        match_result: MatchResult = match_by_diameter_optimal(
            prior=t1_sizes,
            current=algo_sizes,
            ruleset=RECIST_V1_1,
        )

        # True new lesion detection with T-2 correction
        true_new, reappeared = detect_true_new_lesions(
            t2=t2_sizes,
            t1=t1_sizes,
            t_current=algo_sizes,
            ruleset=RECIST_V1_1,
        )

        # SOD timeline for nadir calculation
        history_sods = []
        if t2_sizes:
            history_sods.append(sum(t2_sizes))
        if t1_sizes:
            history_sods.append(sum(t1_sizes))

        non_target = state.get("extracted_t1", {}).get("non_target_progression", False)

        # Deterministic RECIST classification
        category, reason = compute_recist(
            baseline_targets=t2_sizes if t2_sizes else t1_sizes,
            history_sods=history_sods,
            current_targets=algo_sizes,
            true_new_count=len(true_new),
            non_target_progression=non_target,
            ruleset=RECIST_V1_1,
        )

        # ────── Discrepancy detection (deterministic) ──────
        discrepancies = []
        if t1_sizes and algo_sizes:
            llm_sod = sum(t1_sizes)
            algo_sod = sum(algo_sizes)
            if abs(llm_sod - algo_sod) > 5:
                discrepancies.append({
                    "type": "SOD_MISMATCH",
                    "report_sod_mm": round(llm_sod, 1),
                    "algorithm_sod_mm": round(algo_sod, 1),
                    "delta_mm": round(algo_sod - llm_sod, 1),
                    "note": "Algorithm measurement takes precedence as source of truth"
                })
            if len(t1_sizes) != len(algo_sizes):
                discrepancies.append({
                    "type": "LESION_COUNT_MISMATCH",
                    "report_count": len(t1_sizes),
                    "algorithm_count": len(algo_sizes),
                    "note": "Review needed — possible missed or extra detection"
                })

        # Serialize match result for output
        matched_pairs_serialized = [
            {"prior": p, "current": c, "confidence": conf}
            for (p, c), conf in zip(match_result.matched_pairs, match_result.confidences)
        ]

        analysis = {
            "true_new_lesions_mm": true_new,
            "reappeared_lesions_mm": reappeared,
            "current_lesion_count": len(algo_sizes),
            "previous_lesion_count": len(t1_sizes),
            "lesion_matches": matched_pairs_serialized,
            "unmatched_diameters": match_result.unmatched_current,
            "history_sods": history_sods,
            "current_sod": round(sum(algo_sizes), 1) if algo_sizes else 0,
        }

        emit_audit(
            "reconcile",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={
                "t1_sizes": t1_sizes, "t2_sizes": t2_sizes,
                "algo_sizes": algo_sizes, "non_target": non_target,
            },
            outputs=analysis,
            decision=category,
            reasoning=reason,
        )

        return {
            "recist_result": {"category": category, "reason": reason},
            "analysis": analysis,
            "discrepancies": discrepancies,
        }

    # ── NODE 5: Retrieve similar patients (ClinicalBERT tool) ────────────
    def node_retrieve_similar(state: State) -> Dict[str, Any]:
        """TOOL: clinical context → top-K similar historical patients."""
        logger.info("[Node 5/7 · Retrieval] Finding similar patient profiles...")

        from radassist.retrieval import find_similar_patients

        recist = state.get("recist_result", {}).get("category", "")
        analysis_text = state.get("latest_analysis", "")
        query = f"RECIST {recist}. {analysis_text[:500]}"

        try:
            similar = find_similar_patients(query, k=3)
        except Exception as e:
            logger.warning(f"Retrieval failed: {e}")
            similar = []

        emit_audit(
            "retrieve_similar",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={"query_length": len(query)},
            outputs={"n_retrieved": len(similar), "top_match": similar[0]["patient_id"] if similar else "none"},
        )
        return {"similar_patients": similar}

    # ── NODE 6: Predict trajectory (NNLS tool) ───────────────────────────
    def node_predict_trajectory(state: State) -> Dict[str, Any]:
        """TOOL: historical measurements → T+K forecast using NNLS predictor."""
        logger.info("[Node 6/7 · Predictor] Forecasting patient trajectory...")

        from radassist.report_to_matrix import generate_synthetic_matrix

        try:
            from radprediction import PatientTrajectoryPredictor

            # Build a simple matrix from the SOD timeline
            sods = state.get("analysis", {}).get("history_sods", [])
            current_sod = state.get("analysis", {}).get("current_sod", 0)

            if current_sod:
                sods = sods + [current_sod]

            if len(sods) >= 2:
                # Use 1D SOD timeline as the patient vector
                A = np.array(sods).reshape(1, -1)
                T = A.shape[1]
                H = 3  # Forecast 3 steps ahead

                # Generate synthetic reference profiles (3 archetypes)
                K = 3
                X_profiles = []
                for k_idx in range(K):
                    profile = generate_synthetic_matrix(
                        n_variables=1, n_timepoints=T + H,
                        archetype=["improving", "stable", "deteriorating"][k_idx],
                        noise_level=0.05, random_state=k_idx
                    )
                    # Scale to be in a similar range
                    scale = np.mean(A) / (np.mean(profile[:, :T]) + 1e-8)
                    X_profiles.append(profile * scale)

                predictor = PatientTrajectoryPredictor(normalize_weights=True)
                prediction = predictor.fit_predict(A, X_profiles, H=H)

                forecast_result = {
                    "forecast_values": prediction.flatten().tolist(),
                    "forecast_horizon": H,
                    "historical_sods": sods,
                    "dominant_profile": int(predictor.get_dominant_profile("future_mean")),
                    "weights": predictor.beta_historical_.mean(axis=1).tolist(),
                }
            else:
                forecast_result = {
                    "forecast_values": [],
                    "forecast_horizon": 0,
                    "historical_sods": sods,
                    "note": "Insufficient data for trajectory prediction (need ≥2 timepoints)"
                }

        except Exception as e:
            logger.warning(f"Trajectory prediction failed: {e}")
            forecast_result = {
                "forecast_values": [],
                "error": str(e),
            }

        emit_audit(
            "predict_trajectory",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={"n_sods": len(state.get("analysis", {}).get("history_sods", []))},
            outputs={"forecast_horizon": forecast_result.get("forecast_horizon", 0)},
        )
        return {"trajectory_prediction": forecast_result}

    # ── NODE 7: Build final report JSON ──────────────────────────────────
    def node_build_report(state: State) -> Dict[str, Any]:
        """Assemble one-pager + appendix data structure."""
        logger.info("[Node 7/7 · Builder] Assembling final report...")

        # ONE-PAGER: Executive summary
        one_pager = {
            "patient_id": state.get("patient_id"),
            "study_id": state.get("study_id"),
            "recist_assessment": state.get("recist_result"),
            "key_findings": state.get("algo_findings", state.get("findings", [])),
            "discrepancies": state.get("discrepancies", []),
            "similar_patients": state.get("similar_patients", []),
            "trajectory_forecast": state.get("trajectory_prediction", {}),
        }

        # APPENDIX: Deep dive
        appendix = {
            "patient_matrix": state.get("patient_matrix"),
            "matrix_variables": state.get("matrix_variables"),
            "encoder_backend": state.get("encoder_backend"),
            "detailed_analysis": state.get("analysis"),
            "extracted_t1": state.get("extracted_t1"),
            "extracted_t2": state.get("extracted_t2"),
            "lesion_matches": state.get("analysis", {}).get("lesion_matches", []),
        }

        final = {
            "one_pager": one_pager,
            "appendix": appendix,
        }

        emit_audit(
            "build_report",
            patient_id=state.get("patient_id"),
            study_id=state.get("study_id"),
            inputs={"has_recist": bool(state.get("recist_result"))},
            outputs={"sections": list(final.keys())},
        )

        return {"final_output": final}

    # ═══════════════════════════════════════════════════════════════════
    # Wire the graph
    # ═══════════════════════════════════════════════════════════════════

    g = StateGraph(State)

    g.add_node("encode_reports", node_encode_reports)
    g.add_node("extract_lesions", node_extract_lesions)
    g.add_node("analyze_imagery", node_analyze_imagery)
    g.add_node("reconcile", node_reconcile)
    g.add_node("retrieve_similar", node_retrieve_similar)
    g.add_node("predict_trajectory", node_predict_trajectory)
    g.add_node("build_report", node_build_report)

    # Parallel phase: encode + extract + imagery run simultaneously
    g.set_entry_point("encode_reports")
    g.add_edge("encode_reports", "extract_lesions")
    g.add_edge("extract_lesions", "analyze_imagery")

    # Sequential phase: reconcile needs all inputs
    g.add_edge("analyze_imagery", "reconcile")

    # Post-reconciliation: retrieval + prediction can reason about the result
    g.add_edge("reconcile", "retrieve_similar")
    g.add_edge("retrieve_similar", "predict_trajectory")

    # Final assembly
    g.add_edge("predict_trajectory", "build_report")
    g.add_edge("build_report", END)

    return g.compile()
