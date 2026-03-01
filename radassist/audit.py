"""
Structured clinical audit logging.

Every RECIST decision and LLM extraction is recorded as a JSON-lines audit
record for medical compliance and reproducibility.

Usage:
    from radassist.audit import configure_audit_log, emit_audit

    configure_audit_log(Path("audit.jsonl"))
    emit_audit("detect_and_classify", patient_id="P001", ...)
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Optional

AUDIT_LOGGER_NAME = "radassist.audit"
audit_logger = logging.getLogger(AUDIT_LOGGER_NAME)


# ---------------------------------------------------------------------------
# Audit record
# ---------------------------------------------------------------------------

@dataclass
class AuditRecord:
    """A single auditable event in the RadAssist pipeline.

    Captures everything needed to reconstruct *why* a clinical decision
    was made — inputs, outputs, configuration, and timing.
    """

    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    node_name: str = ""
    patient_id: Optional[str] = None
    study_id: Optional[str] = None
    inputs: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    decision: Optional[str] = None
    reasoning: Optional[str] = None
    prompt_version: Optional[str] = None
    error: Optional[str] = None

    def to_json(self) -> str:
        """Serialize to a single JSON line (no newlines)."""
        return json.dumps(asdict(self), default=str, ensure_ascii=False)


# ---------------------------------------------------------------------------
# JSON-lines formatter
# ---------------------------------------------------------------------------

class AuditFormatter(logging.Formatter):
    """Formats audit log records as JSON lines.

    Expects the log record's ``msg`` to be an ``AuditRecord`` instance.
    Falls back to standard formatting for plain string messages.
    """

    def format(self, record: logging.LogRecord) -> str:
        if isinstance(record.msg, AuditRecord):
            return record.msg.to_json()
        # Fallback for plain messages (e.g. legacy audit_logger.info("..."))
        return super().format(record)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def configure_audit_log(
    path: Path,
    max_bytes: int = 50 * 1024 * 1024,  # 50 MB
    backup_count: int = 5,
) -> None:
    """Set up the audit logger with a rotating JSON-lines file handler.

    Args:
        path: Destination file for audit records.
        max_bytes: Maximum size per log file before rotation.
        backup_count: Number of rotated backups to keep.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    handler = RotatingFileHandler(
        str(path),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    handler.setFormatter(AuditFormatter())
    handler.setLevel(logging.INFO)

    logger = logging.getLogger(AUDIT_LOGGER_NAME)
    # Avoid duplicate handlers on repeated calls
    logger.handlers = [h for h in logger.handlers if not isinstance(h, RotatingFileHandler)]
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def emit_audit(
    node_name: str,
    *,
    patient_id: str | None = None,
    study_id: str | None = None,
    inputs: Dict[str, Any] | None = None,
    outputs: Dict[str, Any] | None = None,
    decision: str | None = None,
    reasoning: str | None = None,
    prompt_version: str | None = None,
    error: str | None = None,
) -> AuditRecord:
    """Create and emit an audit record through the audit logger.

    Returns:
        The emitted AuditRecord (useful for testing).
    """
    record = AuditRecord(
        node_name=node_name,
        patient_id=patient_id,
        study_id=study_id,
        inputs=inputs or {},
        outputs=outputs or {},
        decision=decision,
        reasoning=reasoning,
        prompt_version=prompt_version,
        error=error,
    )
    audit_logger.info(record)
    return record
