from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from scripts import freeze_rag_baseline as freeze

ROOT = Path(__file__).resolve().parents[1]


def test_build_context_is_allowlisted():
    rules = (ROOT / ".dockerignore").read_text().splitlines()
    assert rules[0] == "**"
    assert {"!requirements.txt", "!app/**/*.py", "!scripts/*.py", "!tests/*.py"} <= set(rules)
    assert not any(line.startswith(("!data", "!.env", "!.git", "!tmp")) for line in rules)
    assert "COPY . ." not in (ROOT / "Dockerfile").read_text()


def test_data_root_and_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert settings.eval_report_dir == tmp_path / "evals" / "reports"
    assert Settings(_env_file=None).eval_data_dir == ROOT / "data" / "evals"


def test_freeze_reads_configured_directory_and_rejects_escape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None, eval_report_dir=tmp_path / "custom")
    settings.eval_report_dir.mkdir()
    monkeypatch.setattr(freeze, "get_settings", lambda: settings)
    metadata = tmp_path / "run.json"
    metadata.write_text(json.dumps({"report_id": "ok"}))
    stored = {"report_id": "ok", "report": {"summary": {}}}
    (settings.eval_report_dir / "ok.json").write_text(json.dumps(stored))
    assert freeze._load_inputs([str(metadata)])[0] == [stored]
    for unsafe in ("../run", r"..\run", str(tmp_path / "run")):
        metadata.write_text(json.dumps({"report_id": unsafe}))
        with pytest.raises(ValueError):
            freeze._load_inputs([str(metadata)])
