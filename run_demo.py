"""
RadAssist Live Demo Runner
============================

Single-command launcher that starts the entire RadAssist pipeline:
  1. FastAPI backend on port 8000
  2. Node.js frontend on port 3000 (if available)
  3. Runs a sample patient analysis through the full 7-node pipeline
  4. Opens the result in the browser

Usage:
    python run_demo.py
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)-20s] %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("radassist.demo")

# ANSI colors for terminal
G = "\033[92m"  # Green
B = "\033[94m"  # Blue
Y = "\033[93m"  # Yellow
C = "\033[96m"  # Cyan
W = "\033[97m"  # White
R = "\033[0m"   # Reset
BOLD = "\033[1m"


def banner():
    print(f"""
{C}{BOLD}
    ╔══════════════════════════════════════════════════════╗
    ║                                                      ║
    ║   ██████   █████  ██████                             ║
    ║   ██   ██ ██   ██ ██   ██                            ║
    ║   ██████  ███████ ██   ██  █████  ███████ ███████    ║
    ║   ██   ██ ██   ██ ██   ██ ██   ██ ██      ██        ║
    ║   ██   ██ ██   ██ ██████  ██████  ███████ ███████   ║
    ║                                                      ║
    ║   AI-Powered RECIST 1.1 Clinical Analysis System     ║
    ║                                                      ║
    ╚══════════════════════════════════════════════════════╝
{R}""")


def step(msg: str, icon: str = "▸"):
    print(f"  {G}{icon}{R} {msg}")


def step_done(msg: str):
    print(f"  {G}✓{R} {msg}")


def step_warn(msg: str):
    print(f"  {Y}⚠{R} {msg}")


# Demo patient data (from the notebook's successful run)
DEMO_STATE = {
    "patient_id": "0301B7D6",
    "study_id": "11092835",
    "findings": [
        {"id": "F1", "diameter_mm": 55.0, "location": "Right paravertebral apical nodule"}
    ],
    "latest_analysis": (
        "Scanner thoraco-abdomino-pelvien du 15/01/2026.\n"
        "Lésions cibles:\n"
        "F1: Nodule pulmonaire apical droit paravertébral mesurant 55mm de grand axe "
        "(antérieurement 43mm), en augmentation significative.\n"
        "Pas de nouvelle lésion identifiée.\n"
        "Conclusion: progression tumorale."
    ),
    "penultimate_analysis": (
        "Scanner thoraco-abdomino-pelvien du 10/10/2025.\n"
        "Lésions cibles:\n"
        "F1: Nodule pulmonaire apical droit paravertébral mesurant 43mm de grand axe "
        "(antérieurement 38mm).\n"
        "Pas de nouvelle lésion identifiée.\n"
        "Conclusion: maladie stable."
    ),
    "previous_studies": [],
}


def run_pipeline():
    """Execute the full 7-node pipeline on the demo patient."""
    from radassist.config import get_config
    from radassist.graph import build_graph

    step("Loading configuration from .env...")
    config = get_config(validate=False, require_orthanc=False, require_llm=False)
    step_done(f"Config loaded (GGUF: {config.use_local_model}, Model: {config.hf_model_repo})")

    step("Compiling 7-node LangGraph pipeline...")
    graph = build_graph(config)
    step_done("Pipeline compiled: encode → extract → imagery → reconcile → retrieve → predict → report")

    print()
    print(f"  {B}{BOLD}═══ Running Analysis on Patient {DEMO_STATE['patient_id']} ═══{R}")
    print()

    step("Invoking pipeline...")
    start = time.time()
    result = graph.invoke(DEMO_STATE)
    elapsed = time.time() - start

    step_done(f"Pipeline complete in {elapsed:.1f}s")

    # Extract results
    output = result.get("final_output", {})
    one_pager = output.get("one_pager", {})
    appendix = output.get("appendix", {})

    # Display summary
    recist = one_pager.get("recist_assessment", {})
    category = recist.get("category", "?")
    reason = recist.get("reason", "")

    color = {"PD": "\033[91m", "PR": G, "SD": B, "CR": C}.get(category, W)

    print()
    print(f"  {BOLD}RECIST Assessment:{R} {color}{BOLD}{category}{R} — {reason}")

    # Discrepancies
    discs = one_pager.get("discrepancies", [])
    if discs:
        for d in discs:
            step_warn(f"Discrepancy: {d.get('type')} — {d.get('note', '')}")
    else:
        step_done("No discrepancies between matrix and algorithm data")

    # Similar patients
    similar = one_pager.get("similar_patients", [])
    if similar:
        print(f"\n  {BOLD}Similar Historical Patients:{R}")
        for s in similar:
            print(f"    {C}•{R} {s['patient_id']} ({s['recist_history']}) — "
                  f"similarity: {s['similarity_score']:.2f} [{s.get('retrieval_method', '?')}]")

    # Trajectory
    trajectory = one_pager.get("trajectory_forecast", {})
    forecast = trajectory.get("forecast_values", [])
    if forecast:
        print(f"\n  {BOLD}Trajectory Forecast (T+3):{R} {[round(v, 1) for v in forecast]}")

    # Encoder backend
    encoder_backend = appendix.get("encoder_backend", "unknown")
    print(f"\n  {BOLD}Encoder:{R} {encoder_backend}")

    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    output_path = results_dir / "demo_output.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    step_done(f"Full results saved to {output_path}")

    return output


def start_backend():
    """Start FastAPI backend in background."""
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "radassist.api:create_app",
             "--factory", "--host", "0.0.0.0", "--port", "8000", "--log-level", "warning"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1)
        if proc.poll() is None:
            step_done("FastAPI backend running on http://localhost:8000")
            return proc
        else:
            step_warn("FastAPI backend failed to start")
            return None
    except Exception as e:
        step_warn(f"Could not start backend: {e}")
        return None


def start_frontend():
    """Start Node.js frontend in background."""
    demo_dir = Path("demo")
    if not demo_dir.exists():
        step_warn("demo/ directory not found. Skipping frontend.")
        return None

    try:
        proc = subprocess.Popen(
            ["node", "server.js"],
            cwd=str(demo_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1)
        if proc.poll() is None:
            step_done("Node.js frontend running on http://localhost:3000")
            return proc
        else:
            step_warn("Node.js frontend failed to start")
            return None
    except FileNotFoundError:
        step_warn("Node.js not found. Skipping frontend.")
        return None


def main():
    banner()

    print(f"  {BOLD}Phase 1: System Initialization{R}")
    print(f"  {'─' * 45}")

    backend_proc = start_backend()
    frontend_proc = start_frontend()

    print()
    print(f"  {BOLD}Phase 2: Full Pipeline Execution{R}")
    print(f"  {'─' * 45}")

    try:
        output = run_pipeline()
    except Exception as e:
        logger.exception("Pipeline failed")
        print(f"\n  {Y}⚠ Pipeline error: {e}{R}")
        print(f"  {Y}  This is expected if dependencies are still being installed.{R}")
        output = None

    # Generate plots if possible
    if output:
        print()
        print(f"  {BOLD}Phase 3: Visualization{R}")
        print(f"  {'─' * 45}")

        try:
            from radassist.imaging import plot_tumor_kinetics

            one_pager = output.get("one_pager", {})
            trajectory = one_pager.get("trajectory_forecast", {})
            sods = trajectory.get("historical_sods", [])
            forecast_vals = trajectory.get("forecast_values", [])

            if sods:
                forecast_dict = {"SOD": forecast_vals} if forecast_vals else None
                plot_path = plot_tumor_kinetics(
                    diameter_history={"SOD": sods},
                    patient_id=one_pager.get("patient_id", "DEMO"),
                    forecast=forecast_dict,
                    output_path="results/demo_kinetics.png",
                )
                if plot_path:
                    step_done(f"Kinetics plot saved: {plot_path}")
        except Exception as e:
            step_warn(f"Plot generation skipped: {e}")

    # Open browser
    print()
    print(f"  {BOLD}Phase 4: Launch{R}")
    print(f"  {'─' * 45}")

    if frontend_proc:
        step("Opening browser to http://localhost:3000...")
        webbrowser.open("http://localhost:3000")
    elif backend_proc:
        step("Opening API docs at http://localhost:8000/docs...")
        webbrowser.open("http://localhost:8000/docs")
    else:
        step_done("Results available in results/demo_output.json")

    print()
    print(f"  {G}{BOLD}✓ RadAssist Demo Ready{R}")
    print(f"  Press Ctrl+C to stop all services.\n")

    # Keep alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print(f"\n  {Y}Shutting down...{R}")
        if backend_proc:
            backend_proc.terminate()
        if frontend_proc:
            frontend_proc.terminate()
        print(f"  {G}✓ Done.{R}")


if __name__ == "__main__":
    main()
