"""Unit tests for radassist.config — configuration loading and validation."""

import os

import pytest

from radassist.config import Config, ConfigError, get_config


class TestConfigValidation:
    """Tests for Config.validate() method."""

    def test_valid_config_passes(self):
        cfg = Config(
            orthanc_url="http://localhost:8042",
            orthanc_user="user",
            orthanc_password="pass",
            excel_password="secret",
            openrouter_api_key="sk-test",
        )
        cfg.validate()  # Should not raise

    def test_missing_orthanc_url_raises(self):
        cfg = Config(
            orthanc_url="",
            orthanc_user="user",
            orthanc_password="pass",
            excel_password="secret",
            openrouter_api_key="sk-test",
        )
        with pytest.raises(ConfigError, match="ORTHANC_URL"):
            cfg.validate()

    def test_missing_api_key_raises(self):
        cfg = Config(
            orthanc_url="http://localhost:8042",
            orthanc_user="user",
            orthanc_password="pass",
            excel_password="secret",
            openrouter_api_key="",
        )
        with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
            cfg.validate()

    def test_missing_excel_password_raises(self):
        cfg = Config(
            orthanc_url="http://localhost:8042",
            orthanc_user="user",
            orthanc_password="pass",
            excel_password="",
            openrouter_api_key="sk-test",
        )
        with pytest.raises(ConfigError, match="EXCEL_PASSWORD"):
            cfg.validate()

    def test_multiple_missing_vars_listed(self):
        cfg = Config()
        with pytest.raises(ConfigError) as exc_info:
            cfg.validate()
        msg = str(exc_info.value)
        assert "ORTHANC_URL" in msg
        assert "OPENROUTER_API_KEY" in msg
        assert "EXCEL_PASSWORD" in msg

    def test_skip_orthanc_validation(self):
        cfg = Config(
            excel_password="secret",
            openrouter_api_key="sk-test",
        )
        cfg.validate(require_orthanc=False)  # Should not raise

    def test_skip_llm_validation(self):
        cfg = Config(
            orthanc_url="http://localhost:8042",
            orthanc_user="user",
            orthanc_password="pass",
            excel_password="secret",
        )
        cfg.validate(require_llm=False)  # Should not raise

    def test_orthanc_auth_property(self):
        cfg = Config(orthanc_user="alice", orthanc_password="pw123")
        assert cfg.orthanc_auth == ("alice", "pw123")


class TestGetConfig:
    """Tests for the get_config() loader."""

    def test_loads_from_env(self, monkeypatch):
        monkeypatch.setenv("ORTHANC_URL", "http://test:8042")
        monkeypatch.setenv("ORTHANC_USER", "testuser")
        monkeypatch.setenv("ORTHANC_PASSWORD", "testpass")
        monkeypatch.setenv("EXCEL_PASSWORD", "excelpass")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-key")

        cfg = get_config(env_path="/dev/null")
        assert cfg.orthanc_url == "http://test:8042"
        assert cfg.orthanc_user == "testuser"
        assert cfg.openrouter_api_key == "sk-test-key"

    def test_validate_flag_raises_on_missing(self, monkeypatch):
        # Clear all relevant env vars
        for var in ["ORTHANC_URL", "ORTHANC_USER", "ORTHANC_PASSWORD",
                     "EXCEL_PASSWORD", "OPENROUTER_API_KEY"]:
            monkeypatch.delenv(var, raising=False)

        with pytest.raises(ConfigError):
            get_config(env_path="/dev/null", validate=True)

    def test_defaults_when_env_empty(self, monkeypatch):
        for var in ["ORTHANC_URL", "ORTHANC_USER", "ORTHANC_PASSWORD",
                     "EXCEL_PASSWORD", "OPENROUTER_API_KEY"]:
            monkeypatch.delenv(var, raising=False)

        cfg = get_config(env_path="/dev/null", validate=False)
        assert cfg.orthanc_url == ""
        assert cfg.excel_file == "data.xlsx"
