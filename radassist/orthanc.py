"""
Orthanc DICOM server client.

Provides functions to query patient studies and retrieve metadata from
an Orthanc REST API instance.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

logger = logging.getLogger(__name__)


def get_all_studies(
    orthanc_url: str,
    auth: Tuple[str, str],
    patient_id: str,
    timeout: int = 10,
) -> pd.DataFrame:
    """Retrieve all studies for a patient from Orthanc, sorted newest-first.

    Args:
        orthanc_url: Base URL of the Orthanc server (e.g. ``http://host:8042``).
        auth: Tuple of (username, password) for HTTP basic auth.
        patient_id: The DICOM PatientID to query.
        timeout: HTTP request timeout in seconds.

    Returns:
        DataFrame with columns: AccessionNumber, Date, Time, Description.
        Sorted by Date descending (most recent first).

    Raises:
        requests.HTTPError: If the Orthanc API returns an error status.
    """
    query: Dict[str, Any] = {
        "Level": "Study",
        "Query": {"PatientID": patient_id},
        "Limit": 0,
    }

    resp = requests.post(
        f"{orthanc_url}/tools/find",
        auth=auth,
        json=query,
        timeout=timeout,
    )
    resp.raise_for_status()
    study_ids: List[str] = resp.json()

    studies: List[Dict[str, str]] = []
    for sid in study_ids:
        study_resp = requests.get(
            f"{orthanc_url}/studies/{sid}",
            auth=auth,
            timeout=timeout,
        )
        study_resp.raise_for_status()
        info = study_resp.json()
        tags = info.get("MainDicomTags", {})
        studies.append({
            "AccessionNumber": str(tags.get("AccessionNumber", "")).strip(),
            "Date": tags.get("StudyDate", "00000000"),
            "Time": tags.get("StudyTime", "000000"),
            "Description": tags.get("StudyDescription", ""),
        })

    df = (
        pd.DataFrame(studies)
        .sort_values(["Date", "Time"], ascending=False)
        .reset_index(drop=True)
    )
    logger.info("Retrieved %d studies for patient %s", len(df), patient_id)
    return df


def check_connection(
    orthanc_url: str,
    auth: Tuple[str, str],
    timeout: int = 5,
) -> Optional[Dict[str, Any]]:
    """Test connectivity to an Orthanc server.

    Args:
        orthanc_url: Base URL of the Orthanc server.
        auth: (username, password) tuple.
        timeout: Request timeout in seconds.

    Returns:
        Server system info dict on success, or None on failure.
    """
    try:
        resp = requests.get(f"{orthanc_url}/system", auth=auth, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except (requests.ConnectionError, requests.Timeout) as exc:
        logger.warning("Orthanc connection failed: %s", exc)
    return None
