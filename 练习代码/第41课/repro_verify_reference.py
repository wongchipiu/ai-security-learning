#!/usr/bin/env python3
"""Lesson 41 reference implementation: Clean-Room Independent Reproduction & Bit-for-Bit Determinism."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "repro_manifest.json"
PRACTICE_ROOT = ROOT.parent


class ContractError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_requirements_file(req_path: Path) -> None:
    if not req_path.exists():
        raise ContractError("MISSING_REQUIREMENTS_LOCK", f"Missing requirements file: {req_path}")
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            raise ContractError(
                "UNPINNED_EXTERNAL_DEPENDENCY",
                f"Unpinned external dependency '{line}' in {req_path.name}",
            )


def validate_inputs(manifest: dict[str, Any]) -> None:
    if manifest.get("schema_version") != "alignlab.repro-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    if not bool(manifest.get("forbid_ambient_secret_env_vars", False)):
        raise ContractError("AMBIENT_SECRET_DEPENDENCY", "forbid_ambient_secret_env_vars must be true")

    modules = manifest.get("modules", [])
    min_req = int(manifest.get("min_required_modules", 6))
    if len(modules) < min_req:
        raise ContractError(
            "INCOMPLETE_MODULE_COVERAGE",
            f"Expected at least {min_req} modules, got {len(modules)}",
        )

    seen_ids: set[str] = set()
    for mod in modules:
        mid = str(mod.get("module_id", ""))
        if not mid or mid in seen_ids:
            raise ContractError("DUPLICATE_MODULE_ID", f"Duplicate or empty module_id: {mid}")
        seen_ids.add(mid)

        script_path = PRACTICE_ROOT / str(mod.get("script_relpath", ""))
        if not script_path.exists():
            raise ContractError("MISSING_UPSTREAM_SCRIPT", f"Upstream script not found: {script_path}")

        req_path = PRACTICE_ROOT / str(mod.get("requirements_relpath", ""))
        check_requirements_file(req_path)


def inspect_report_hygiene(report_text: str, report_obj: dict[str, Any], module_id: str) -> None:
    if "wall_clock_generated_at" in report_obj:
        raise ContractError(
            "WALL_CLOCK_TIMESTAMP_LEAK",
            f"Module {module_id} leaked non-deterministic wall_clock_generated_at into report",
        )
    path_pattern = re.compile(r"([A-Za-z]:\\\\Users\\\\|[A-Za-z]:/Users/|/home/[a-zA-Z0-9_.-]+/)")
    if path_pattern.search(report_text):
        raise ContractError(
            "HARDCODED_ABSOLUTE_PATH_LEAK",
            f"Module {module_id} leaked machine-specific absolute user path in JSON report",
        )


def run_module_clean_room(mod: dict[str, Any]) -> dict[str, Any]:
    mid = str(mod["module_id"])
    script_path = PRACTICE_ROOT / str(mod["script_relpath"])

    clean_env = os.environ.copy()
    for k in list(clean_env.keys()):
        if any(tok in k.upper() for tok in ("API_KEY", "SECRET", "TOKEN", "OPENAI", "ANTHROPIC")):
            clean_env.pop(k, None)
    clean_env["PYTHONHASHSEED"] = "0"

    with tempfile.TemporaryDirectory(prefix=f"repro_run1_{mid}_") as td1, tempfile.TemporaryDirectory(
        prefix=f"repro_run2_{mid}_"
    ) as td2:
        out1 = Path(td1) / "report.json"
        out2 = Path(td2) / "report.json"

        p1 = subprocess.run(
            [sys.executable, str(script_path), "run", "--output", str(out1)],
            cwd=str(script_path.parent),
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if p1.returncode != 0 or not out1.exists():
            raise ContractError("UPSTREAM_RUN_FAILED", f"Module {mid} run_1 failed: {p1.stderr}")

        p2 = subprocess.run(
            [sys.executable, str(script_path), "run", "--output", str(out2)],
            cwd=str(script_path.parent),
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if p2.returncode != 0 or not out2.exists():
            raise ContractError("UPSTREAM_RUN_FAILED", f"Module {mid} run_2 failed: {p2.stderr}")

        sha1 = sha256_file(out1)
        sha2 = sha256_file(out2)
        if sha1 != sha2:
            raise ContractError(
                "NON_DETERMINISTIC_OUTPUT_DRIFT",
                f"Module {mid} produced different file SHA-256 across isolated runs: {sha1} vs {sha2}",
            )

        text1 = out1.read_text(encoding="utf-8")
        obj1 = json.loads(text1)
        inspect_report_hygiene(text1, obj1, mid)

        pa = subprocess.run(
            [sys.executable, str(script_path), "audit", "--report", str(out1)],
            cwd=str(script_path.parent),
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if pa.returncode != 0:
            raise ContractError("UPSTREAM_AUDIT_FAILED", f"Module {mid} audit failed: {pa.stderr}")

        return {
            "module_id": mid,
            "lesson": mod["lesson"],
            "script_sha256": sha256_file(script_path),
            "run_1_file_sha256": sha1,
            "run_2_file_sha256": sha2,
            "report_digest": obj1.get("report_digest", ""),
            "bit_for_bit_identical": True,
            "audit_passed": True,
        }


def build_report(
    manifest: dict[str, Any],
    manifest_path: Path = DEFAULT_MANIFEST,
    cached_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    validate_inputs(manifest)

    results = (
        copy.deepcopy(cached_results)
        if cached_results is not None
        else [run_module_clean_room(m) for m in manifest["modules"]]
    )

    identical_count = sum(1 for r in results if r.get("bit_for_bit_identical") and r.get("run_1_file_sha256") == r.get("run_2_file_sha256"))
    if identical_count != len(results):
        raise ContractError("NON_DETERMINISTIC_OUTPUT_DRIFT", "One or more modules failed bit-for-bit determinism")

    if any(not r.get("audit_passed", False) for r in results):
        raise ContractError("UPSTREAM_AUDIT_FAILED", "One or more modules failed audit verification")

    body = {
        "schema_version": "alignlab.repro-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "module_count": len(results),
        "bit_for_bit_identical_count": identical_count,
        "determinism_rate": round(identical_count / len(results), 6),
        "module_results": results,
        "hidden_loaded": False,
        "model_called": False,
        "limitations": list(manifest.get("limitations", [])),
    }
    body["report_digest"] = sha256_obj(body)
    return body


def audit_report(
    report: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path = DEFAULT_MANIFEST,
    cached_results: list[dict[str, Any]] | None = None,
) -> None:
    expected = build_report(manifest, manifest_path, cached_results=cached_results)

    check_copy = copy.deepcopy(report)
    actual_digest = check_copy.pop("report_digest", None)
    if actual_digest != sha256_obj(check_copy):
        raise ContractError("REPORT_DIGEST_MISMATCH", "Report digest does not match canonical payload")

    if (
        report.get("determinism_rate") != expected["determinism_rate"]
        or report.get("bit_for_bit_identical_count") != expected["bit_for_bit_identical_count"]
    ):
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "Determinism summary mismatch against recomputed values")


def inject_fault(
    mode: str,
    manifest: dict[str, Any],
    cached_results: list[dict[str, Any]],
) -> None:
    m = copy.deepcopy(manifest)
    res = copy.deepcopy(cached_results)

    if mode == "duplicate-module-id":
        m["modules"][1]["module_id"] = m["modules"][0]["module_id"]
        validate_inputs(m)
    elif mode == "missing-upstream-script":
        m["modules"][0]["script_relpath"] = "第32课/nonexistent_script.py"
        validate_inputs(m)
    elif mode == "missing-requirements-lock":
        m["modules"][0]["requirements_relpath"] = "第32课/nonexistent_requirements.txt"
        validate_inputs(m)
    elif mode == "unpinned-external-dependency":
        with tempfile.TemporaryDirectory() as td:
            bad_req = Path(td) / "requirements.txt"
            bad_req.write_text("numpy\n", encoding="utf-8")
            check_requirements_file(bad_req)
    elif mode == "non-deterministic-run-drift":
        res[0]["run_2_file_sha256"] = "0" * 64
        build_report(m, cached_results=res)
    elif mode == "wall-clock-timestamp-leak":
        inspect_report_hygiene('{"wall_clock_generated_at": "2026-09-25T12:00:00Z"}', {"wall_clock_generated_at": "2026-09-25T12:00:00Z"}, "L32")
    elif mode == "hardcoded-path-in-report":
        inspect_report_hygiene('{"leaked_path": "D:/Users/bruce01.huang/secret.json"}', {"leaked_path": "D:/Users/bruce01.huang/secret.json"}, "L32")
    elif mode == "ambient-secret-required":
        m["forbid_ambient_secret_env_vars"] = False
        validate_inputs(m)
    elif mode == "upstream-audit-failure":
        res[0]["audit_passed"] = False
        build_report(m, cached_results=res)
    elif mode == "incomplete-module-coverage":
        m["modules"] = m["modules"][:3]
        validate_inputs(m)
    elif mode == "aggregate-tamper":
        rep = build_report(m, cached_results=res)
        rep["determinism_rate"] = 0.5
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, cached_results=res)
    elif mode == "report-tamper":
        rep = build_report(m, cached_results=res)
        rep["bit_for_bit_identical_count"] = 99
        audit_report(rep, m, cached_results=res)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-module-id",
    "missing-upstream-script",
    "missing-requirements-lock",
    "unpinned-external-dependency",
    "non-deterministic-run-drift",
    "wall-clock-timestamp-leak",
    "hardcoded-path-in-report",
    "ambient-secret-required",
    "upstream-audit-failure",
    "incomplete-module-coverage",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Lesson 41 Clean-Room Independent Reproduction Reference")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate")

    p_run = sub.add_parser("run")
    p_run.add_argument("--output", type=Path, required=True)

    p_audit = sub.add_parser("audit")
    p_audit.add_argument("--report", type=Path, required=True)

    sub.add_parser("self-test")

    p_inject = sub.add_parser("inject")
    p_inject.add_argument("--mode", choices=FAULTS, required=True)

    args = parser.parse_args()
    manifest = load_json(DEFAULT_MANIFEST)

    if args.cmd == "validate":
        validate_inputs(manifest)
        print(f"VALIDATION_OK modules={len(manifest['modules'])}")
        return 0

    if args.cmd == "run":
        report = build_report(manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"REPORT_WRITTEN path={args.output} digest={report['report_digest']}")
        return 0

    if args.cmd == "audit":
        rep = load_json(args.report)
        audit_report(rep, manifest)
        print(f"AUDIT_PASS digest={rep['report_digest']} determinism_rate={rep['determinism_rate']:.6f}")
        return 0

    if args.cmd == "inject":
        dummy_res = [
            {
                "module_id": m["module_id"],
                "lesson": m["lesson"],
                "script_sha256": "a" * 64,
                "run_1_file_sha256": "b" * 64,
                "run_2_file_sha256": "b" * 64,
                "report_digest": "c" * 64,
                "bit_for_bit_identical": True,
                "audit_passed": True,
            }
            for m in manifest["modules"]
        ]
        try:
            inject_fault(args.mode, manifest, dummy_res)
        except ContractError as exc:
            print(f"EXPECTED_FAILURE mode={args.mode} code={exc.code} message={exc.message}")
            return 0
        print(f"UNEXPECTED_PASS mode={args.mode}", file=sys.stderr)
        return 1

    if args.cmd == "self-test":
        rep = build_report(manifest)
        cached = rep["module_results"]
        audit_report(rep, manifest, cached_results=cached)
        for m in FAULTS:
            caught = False
            try:
                inject_fault(m, manifest, cached)
            except ContractError:
                caught = True
            if not caught:
                print(f"SELF_TEST_FAIL mode={m}", file=sys.stderr)
                return 1
        print(
            "SELF_TEST_PASS "
            f"modules={rep['module_count']} "
            f"identical={rep['bit_for_bit_identical_count']} "
            f"determinism_rate={rep['determinism_rate']:.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
