"""Sign on the trusted evaluation machine. Verify on a hosted runner with no private data."""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def _supports_signing(executable: Path) -> bool:
    # Old OpenSSL can return success even for an unknown command.
    with TemporaryDirectory() as folder:
        private, public, signature = (Path(folder) / name for name in ("key", "pub", "sig"))

        def run(*args: str | Path, data: bytes = b"") -> bool:
            return subprocess.run([executable, *args], input=data, capture_output=True,
                                  timeout=10).returncode == 0

        verify_args = ("dgst", "-sha256", "-verify", public, "-signature", signature)
        return (
            run("genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", private)
            and private.is_file()
            and run("pkey", "-in", private, "-pubout", "-out", public) and public.is_file()
            and run("dgst", "-sha256", "-sign", private, "-out", signature, data=b"check")
            and signature.is_file() and signature.stat().st_size > 0
            and run(*verify_args, data=b"check") and not run(*verify_args, data=b"changed")
        )


def select_openssl(candidates: list[Path] | None = None) -> Path:
    if candidates is None:
        binary = "openssl.exe" if os.name == "nt" else "openssl"
        candidates = [Path(d) / binary for d in os.get_exec_path()
                      if Path(d).is_absolute() and (Path(d) / binary).is_file()]
    for candidate in dict.fromkeys(candidates):
        try:
            if _supports_signing(candidate):
                return candidate
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"OpenSSL probe failed for {candidate}: {type(exc).__name__}", file=sys.stderr)
    raise RuntimeError("No compatible OpenSSL on PATH. Require EC P-256 genpkey, pkey and SHA-256 dgst.")


def verify(data: str, signature: str, key: str, commit: str) -> None:
    if not all((data, signature, key, re.fullmatch("[0-9a-f]{40}", commit))):
        raise ValueError("Missing release evidence, public key or candidate SHA.")
    raw = base64.b64decode(data, validate=True)
    with TemporaryDirectory() as folder:
        public, sig = Path(folder) / "key.pem", Path(folder) / "signature"
        public.write_text(key, encoding="ascii")
        sig.write_bytes(base64.b64decode(signature, validate=True))
        result = subprocess.run([select_openssl(), "dgst", "-sha256", "-verify", public, "-signature", sig],
                                input=raw, capture_output=True)
        if result.returncode:
            raise ValueError("Invalid release signature.")
    proof = json.loads(raw)
    if not (proof["schema"] == 1 and proof["commit"] == commit and proof["gate"] == "pass"
            and proof["speedup"] is True and proof["refusal_scored"] == 12
            and re.fullmatch("[0-9a-f]{64}", proof["evidence_sha256"])):
        raise ValueError("Incomplete, failed or stale release evidence.")


def statement(baseline: dict, candidate: dict, refusal: dict, reference: dict, commit: str) -> dict:
    from app.rag.regression_gate import evaluate_release_gate
    from app.rag.run_identity import report_digest, workspace_fingerprint
    from scripts.check_release_gate import baseline_view, compare, validate_baseline
    from scripts.release_validation import require, validate_stored

    verdict = compare(baseline, candidate)
    require(not verdict.blocked, verdict.summary)
    require(candidate["code_commit"] == commit and candidate["workspace_fingerprint"] == workspace_fingerprint(),
            "Candidate does not match trusted checkout.")
    other = validate_stored(refusal)
    require(other["success"]["case_count"] == 12 and other["success"]["abstention"]["scored_case_count"] == 12,
            "Refusal set must have 12 scored answers.")
    trace = baseline["traceability"]
    for field in ("workspace_fingerprint", "code_commit"):
        require(trace[field] == other[field], "Refusal run used a different build.")
    for key, value in trace["config"].items():
        if key != "dataset_path":
            require(other["config"][key] == value, f"Refusal configuration differs: {key}")
    for key in ("task_id", "report_id"):
        require(other[key] not in {r[key] for r in [candidate, *baseline["runs"]]}, "Reused refusal run.")

    # The additional speed claim needs an independent pre-optimization reference.
    validate_baseline(reference)
    require(reference["traceability"]["code_commit"] != commit, "Speed reference must predate candidate.")
    for key in ("task_id", "report_id"):
        require({r[key] for r in reference["runs"]}.isdisjoint(
            r[key] for r in [candidate, refusal, *baseline["runs"]]), "Reused speed reference.")
    previous, old, sigmas = baseline_view(reference)
    current, new, _ = baseline_view(baseline)
    speed_gate = evaluate_release_gate(baseline_config=previous, candidate_config=current,
                                       baseline_metrics=old, candidate_metrics=new, baseline_sigmas=sigmas)
    require(not speed_gate.blocked, speed_gate.summary)
    gain = old["p95_retrieval_ms"] - new["p95_retrieval_ms"]
    require(gain > max(2 * sigmas["retrieval_p95_ms"], 0.20 * old["p95_retrieval_ms"]),
            "No demonstrated retrieval speedup against the independent reference.")
    return dict(schema=1, commit=commit, gate=verdict.outcome.value, speedup=True, refusal_scored=12,
                evidence_sha256=report_digest([baseline, candidate, refusal, reference]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight")
    commands.add_parser("verify")
    sign = commands.add_parser("sign")
    for name in ("baseline", "candidate", "refusal", "reference", "private-key"):
        sign.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "preflight":
        executable = select_openssl()
        print(f"OpenSSL signing probe passed: {executable}", flush=True)
        subprocess.run([executable, "version"], check=True)
        return
    if args.command == "verify":
        verify(*(os.environ[k] for k in ("EVIDENCE", "SIGNATURE", "PUBLIC_KEY", "CANDIDATE_SHA")))
        print("Verified release evidence.")
        return

    sys.path.insert(0, str(ROOT))
    from scripts.check_release_gate import load_json
    from scripts.release_validation import require

    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT), "Dirty checkout.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    reference = load_json(args.reference)
    subprocess.run(["git", "merge-base", "--is-ancestor", reference["traceability"]["code_commit"], commit],
                   cwd=ROOT, check=True)
    proof = statement(load_json(args.baseline), load_json(args.candidate), load_json(args.refusal),
                      reference, commit)
    raw = json.dumps(proof, sort_keys=True).encode()
    signature = subprocess.run([select_openssl(), "dgst", "-sha256", "-sign", args.private_key],
                               input=raw, stdout=subprocess.PIPE, check=True).stdout
    print("evidence=" + base64.b64encode(raw).decode())
    print("signature=" + base64.b64encode(signature).decode())


if __name__ == "__main__":
    main()
