"""
DICOM segmentation and report extraction utilities.

Handles:
- Parsing nodule findings from DICOM SEG summary text
- Decrypting and reading password-protected Excel files
- Looking up clinical reports by accession number
"""

from __future__ import annotations

import io
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DICOM SEG parsing
# ---------------------------------------------------------------------------

def parse_seg_summary(summary_text: str) -> List[Dict[str, Any]]:
    """Extract nodule IDs and diameters from DICOM SEG summary text.

    Expects lines formatted as ``- FindingX: diameter Y.Ymm``.

    Args:
        summary_text: Raw text output from ``extract_seg()``.

    Returns:
        List of dicts with keys ``id`` (str) and ``diameter_mm`` (float).
    """
    findings: List[Dict[str, Any]] = []
    matches = re.findall(r"- (Finding\d+): diameter ([\d.]+)mm", summary_text)
    for name, diam in matches:
        findings.append({"id": name, "diameter_mm": float(diam)})
    return findings


def find_and_extract_seg(
    patient_id: str,
    study_name: str,
    patients_folder: Path,
) -> Optional[Dict[str, Any]]:
    """Locate and extract segmentation data for a patient study.

    Searches recursively under ``patients_folder`` for the patient/study
    directory, then looks for DICOM SEG files to extract nodule measurements.

    Args:
        patient_id: The patient identifier prefix.
        study_name: The study identifier prefix.
        patients_folder: Root folder containing patient directories.

    Returns:
        Dict with keys ``patient_id``, ``study_id``, ``findings`` on success,
        or None if no segmentation was found.
    """
    # Late import — only needed when actually extracting segmentation
    from dcm_seg_nodules import extract_seg  # type: ignore[import-untyped]

    patient_dir = next(
        (f for f in patients_folder.iterdir() if f.is_dir() and f.name.startswith(patient_id)),
        None,
    )
    if not patient_dir:
        logger.error("Patient %s not found in %s", patient_id, patients_folder)
        return None

    study_dir = next(
        (f for f in patient_dir.iterdir() if f.is_dir() and f.name.startswith(study_name)),
        None,
    )
    if not study_dir:
        logger.error("Study %s not found for patient %s", study_name, patient_id)
        return None

    logger.info("Scanning directory: %s", study_dir.name)
    for item in study_dir.rglob("*"):
        if item.is_dir() and any(item.glob("*.dcm")):
            try:
                _, summary_text = extract_seg(item)
                findings = parse_seg_summary(summary_text)
                logger.info("Extracted %d findings from %s", len(findings), item.name)
                return {
                    "patient_id": patient_id,
                    "study_id": study_name,
                    "findings": findings,
                }
            except FileNotFoundError:
                continue
            except Exception:
                logger.exception("Unexpected error processing %s", item.name)

    logger.warning("No segmentation found for study %s", study_name)
    return None


# ---------------------------------------------------------------------------
# Excel report extraction
# ---------------------------------------------------------------------------

def load_decrypted_excel(path: str | Path, password: str) -> pd.DataFrame:
    """Decrypt and load a password-protected Excel file.

    Args:
        path: Path to the encrypted .xlsx file.
        password: Decryption password.

    Returns:
        DataFrame with cleaned column names (stripped whitespace, no newlines).

    Raises:
        FileNotFoundError: If the Excel file does not exist.
        msoffcrypto.exceptions.DecryptionError: If the password is wrong.
    """
    import msoffcrypto

    buf = io.BytesIO()
    with open(path, "rb") as f:
        office_file = msoffcrypto.OfficeFile(f)
        office_file.load_key(password=password)
        office_file.decrypt(buf)

    df = pd.read_excel(buf)
    df.columns = df.columns.str.strip().str.replace("\n", " ")
    return df


class ReportNotFoundError(Exception):
    """Raised when a clinical report cannot be found for a given accession number."""


def get_report_text(
    df_excel: pd.DataFrame,
    accession_number: str | None,
    acc_col: str = "AccessionNumber",
    report_col: str = "Clinical information data (Pseudo reports)",
) -> str:
    """Look up a clinical report by accession number.

    Args:
        df_excel: Decrypted Excel DataFrame.
        accession_number: The accession number to search for.
        acc_col: Column name containing accession numbers.
        report_col: Column name containing report text.

    Returns:
        Report text string.

    Raises:
        ReportNotFoundError: If the accession number is missing, "N/A",
            or not found in the Excel data.
    """
    if not accession_number or accession_number == "N/A":
        raise ReportNotFoundError(
            f"No valid accession number provided (got {accession_number!r})"
        )

    if acc_col not in df_excel.columns:
        raise ReportNotFoundError(
            f"Column '{acc_col}' not found in Excel data. "
            f"Available columns: {list(df_excel.columns)}"
        )

    mask = df_excel[acc_col].astype(str).str.strip() == str(accession_number)
    matches = df_excel[mask]
    if matches.empty:
        raise ReportNotFoundError(
            f"No report found for accession number '{accession_number}'"
        )
    return str(matches.iloc[0][report_col])
