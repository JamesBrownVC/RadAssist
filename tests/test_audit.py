"""Unit tests for radassist.audit — structured audit logging."""

import json
import tempfile
from pathlib import Path

from radassist.audit import AuditFormatter, AuditRecord, configure_audit_log, emit_audit


class TestAuditRecord:
    """Tests for the AuditRecord dataclass."""

    def test_defaults(self):
        r = AuditRecord()
        assert r.node_name == ""
        assert r.patient_id is None
        assert r.inputs == {}
        assert r.outputs == {}
        assert r.timestamp  # should be populated

    def test_to_json(self):
        r = AuditRecord(
            node_name="test_node",
            patient_id="P001",
            decision="SD",
            reasoning="Stable disease",
        )
        j = json.loads(r.to_json())
        assert j["node_name"] == "test_node"
        assert j["patient_id"] == "P001"
        assert j["decision"] == "SD"

    def test_json_is_single_line(self):
        r = AuditRecord(
            inputs={"nested": {"key": "value"}},
            outputs={"list": [1, 2, 3]},
        )
        assert "\n" not in r.to_json()

    def test_to_json_handles_non_serializable(self):
        r = AuditRecord(inputs={"path": Path("/tmp")})
        j = json.loads(r.to_json())
        assert "tmp" in j["inputs"]["path"]


class TestAuditFormatter:
    """Tests for the JSON-lines formatter."""

    def test_formats_audit_record(self):
        import logging

        formatter = AuditFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg=AuditRecord(node_name="test"), args=None, exc_info=None,
        )
        output = formatter.format(record)
        parsed = json.loads(output)
        assert parsed["node_name"] == "test"

    def test_formats_plain_string(self):
        import logging

        formatter = AuditFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="plain message", args=None, exc_info=None,
        )
        output = formatter.format(record)
        assert "plain message" in output


class TestConfigureAuditLog:
    """Tests for the audit log file configuration."""

    def test_creates_log_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            configure_audit_log(path)
            emit_audit("test_node", patient_id="P001", decision="SD")

            # Flush and close handlers to release the file lock on Windows
            import logging
            logger = logging.getLogger("radassist.audit")
            for handler in logger.handlers[:]:
                handler.flush()
                handler.close()
                logger.removeHandler(handler)

            assert path.exists()
            content = path.read_text()
            assert "test_node" in content
            parsed = json.loads(content.strip())
            assert parsed["patient_id"] == "P001"


class TestEmitAudit:
    """Tests for the emit_audit helper."""

    def test_returns_audit_record(self):
        record = emit_audit("my_node", patient_id="P123", decision="PD")
        assert isinstance(record, AuditRecord)
        assert record.node_name == "my_node"
        assert record.patient_id == "P123"

    def test_with_all_fields(self):
        record = emit_audit(
            "classify",
            patient_id="P001",
            study_id="S001",
            inputs={"sod": 50.0},
            outputs={"category": "SD"},
            decision="SD",
            reasoning="Stable disease",
            prompt_version="1.0",
        )
        assert record.prompt_version == "1.0"
        assert record.inputs["sod"] == 50.0
