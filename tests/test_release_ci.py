from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_pr_is_offline_and_release_requires_signed_evidence():
    workflows = ROOT / ".github" / "workflows"
    offline = (workflows / "offline.yml").read_text()
    release = (workflows / "release.yml").read_text()
    assert "pull_request:" in offline and "workflow_call:" in offline
    assert "python -m pytest tests" in offline and "python -m pip check" in offline
    assert "python-version: '3.11'" in offline
    assert "secrets." not in offline and "/data" not in offline
    assert "workflow_dispatch:" in release and "needs: offline" in release
    assert "release_attestation.py verify" in release and "github.sha" in release
    assert "environment: release" in release and "github.ref_protected" in release
    for workflow in (offline, release):
        for forbidden in ("pull_request_target", "self-hosted", "continue-on-error", "upload-artifact"):
            assert forbidden not in workflow


def test_signature_is_bound_to_sha_and_all_checks(tmp_path):
    from scripts.release_attestation import select_openssl, verify

    openssl = select_openssl()

    private, public = tmp_path / "private.pem", tmp_path / "public.pem"
    subprocess.run([openssl, "genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256",
                    "-out", private], check=True)
    subprocess.run([openssl, "pkey", "-in", private, "-pubout", "-out", public], check=True)
    key = public.read_text()
    commit = "1" * 40
    payload = dict(schema=1, commit=commit, gate="pass", speedup=True, refusal_scored=12,
                   evidence_sha256="e" * 64)

    def signed(obj):
        raw = json.dumps(obj).encode()
        signature = subprocess.run([openssl, "dgst", "-sha256", "-sign", private], input=raw,
                                   check=True, capture_output=True).stdout
        return base64.b64encode(raw).decode(), base64.b64encode(signature).decode()

    data, signature = signed(payload)
    verify(data, signature, key, commit)
    for bad in (dict(speedup=False), dict(gate="skipped"), dict(refusal_scored=11), dict(commit="2" * 40)):
        with pytest.raises(ValueError):
            verify(*signed(dict(payload, **bad)), key, commit)
    with pytest.raises(ValueError):
        verify(data, "AAAA", key, commit)
    with pytest.raises(ValueError):
        verify("", "", "", commit)


def test_openssl_selection_requires_real_key_and_rejects_legacy_success(tmp_path, monkeypatch):
    from scripts import release_attestation as att

    legacy = tmp_path / "legacy"
    current = att.select_openssl()
    original = subprocess.run

    def pretend_success(args, **kwargs):
        if args[0] == legacy:
            return subprocess.CompletedProcess(args, 0, b"", b"invalid command")
        return original(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", pretend_success)
    assert att.select_openssl([legacy, current]) == current
    with pytest.raises(RuntimeError, match="OpenSSL"):
        att.select_openssl([legacy])
    with pytest.raises(RuntimeError, match="OpenSSL"):
        att.select_openssl([])
