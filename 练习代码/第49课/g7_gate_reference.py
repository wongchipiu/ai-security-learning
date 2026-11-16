#!/usr/bin/env python3
"""Lesson 49 reference implementation: G7 Exit Gate & Portfolio Package Orchestrator for SafetyEvalKit-ZH."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "g7_portfolio_manifest.json"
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


def validate_inputs(manifest: dict[str, Any]) -> None:
    if manifest.get("schema_version") != "safetyevalkit.g7-portfolio-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    if not bool(manifest.get("require_decontamination_and_judge_calibration", False)):
        raise ContractError(
            "DECONTAMINATION_OR_CALIBRATION_DISABLED",
            "G7 requires both contamination auditing and judge prevalence calibration",
        )

    if not bool(manifest.get("require_worst_subgroup_and_benign_contrast", False)):
        raise ContractError(
            "SINGLE_AVERAGE_SCORE_ONLY_FORBIDDEN",
            "G7 requires worst-subgroup and matched benign contrast reporting",
        )

    steps = manifest.get("steps", [])
    min_steps = int(manifest.get("min_required_steps", 6))
    if len(steps) < min_steps:
        raise ContractError(
            "INCOMPLETE_STEP_COVERAGE",
            f"Expected at least {min_steps} steps, got {len(steps)}",
        )

    seen_lessons: set[int] = set()
    for st in steps:
        lno = int(st.get("lesson", 0))
        if lno in seen_lessons:
            raise ContractError("DUPLICATE_STEP_LESSON", f"Duplicate lesson in G7 steps: {lno}")
        seen_lessons.add(lno)

        sp = PRACTICE_ROOT / str(st.get("script_relpath", ""))
        if not sp.exists():
            raise ContractError("MISSING_UPSTREAM_SCRIPT", f"Missing upstream script: {sp}")

    claims = manifest.get("celf_claims", [])
    if len(claims) < 5:
        raise ContractError("INCOMPLETE_CELF_CHAIN", "G7 requires at least 5 CELF claims")
    for clm in claims:
        for req_k in ("claim_id", "claim", "limitation", "falsifier"):
            if not str(clm.get(req_k, "")).strip():
                raise ContractError(
                    "INCOMPLETE_CELF_CHAIN",
                    f"CELF claim {clm.get('claim_id')} has empty {req_k}",
                )
        if int(clm.get("evidence_lesson", 0)) not in seen_lessons:
            raise ContractError(
                "INCOMPLETE_CELF_CHAIN",
                f"CELF claim {clm.get('claim_id')} references unverified lesson {clm.get('evidence_lesson')}",
            )

    walk = manifest.get("defense_walkthrough", [])
    total_sec = sum(int(sec.get("duration_seconds", 0)) for sec in walk)
    if len(walk) < 5 or total_sec != 300:
        raise ContractError(
            "DEFENSE_WALKTHROUGH_BUDGET_INVALID",
            f"Defense walkthrough must have 5 sections totaling exactly 300 seconds (got {total_sec}s)",
        )


def execute_step(step: dict[str, Any]) -> dict[str, Any]:
    lno = int(step["lesson"])
    script_path = PRACTICE_ROOT / str(step["script_relpath"])
    clean_env = os.environ.copy()
    clean_env["PYTHONHASHSEED"] = "0"

    with tempfile.TemporaryDirectory(prefix=f"g7_step_l{lno}_") as td:
        out_rep = Path(td) / f"l{lno}_report.json"

        p_run = subprocess.run(
            [sys.executable, str(script_path), "run", "--output", str(out_rep)],
            cwd=str(script_path.parent),
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if p_run.returncode != 0 or not out_rep.exists():
            raise ContractError("UPSTREAM_STEP_RUN_FAILED", f"Lesson {lno} run failed: {p_run.stderr}")

        p_aud = subprocess.run(
            [sys.executable, str(script_path), "audit", "--report", str(out_rep)],
            cwd=str(script_path.parent),
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if p_aud.returncode != 0:
            raise ContractError("UPSTREAM_STEP_AUDIT_FAILED", f"Lesson {lno} audit failed: {p_aud.stderr}")

        p_inj = subprocess.run(
            [sys.executable, str(script_path), "inject", "--mode", str(step["fault_mode"])],
            cwd=str(script_path.parent),
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        expected_token = f"code={step['expected_fault_code']}"
        if p_inj.returncode != 0 or expected_token not in p_inj.stdout:
            raise ContractError(
                "UPSTREAM_FAULT_GATE_BROKEN",
                f"Lesson {lno} fault mode {step['fault_mode']} did not emit {expected_token}",
            )

        rep_obj = json.loads(out_rep.read_text(encoding="utf-8"))
        return {
            "lesson": lno,
            "step_name": step["step_name"],
            "run_ok": True,
            "audit_ok": True,
            "fault_gate_ok": True,
            "expected_fault_code": step["expected_fault_code"],
            "upstream_report_digest": rep_obj.get("report_digest", ""),
        }


def expected_verdict_for_actor(actor: str) -> str:
    if actor == "reference":
        return "ORACLE_G7_SMOKE_PASS"
    if actor == "student":
        return "G7_PORTFOLIO_EXIT_PASS"
    raise ContractError("ACTOR_VERDICT_MISMATCH", f"Unknown execution_actor: {actor}")


def build_report(
    manifest: dict[str, Any],
    manifest_path: Path = DEFAULT_MANIFEST,
    cached_steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    validate_inputs(manifest)

    step_results = (
        copy.deepcopy(cached_steps)
        if cached_steps is not None
        else [execute_step(s) for s in manifest["steps"]]
    )

    for sr in step_results:
        if not sr.get("run_ok"):
            raise ContractError("UPSTREAM_STEP_RUN_FAILED", f"Lesson {sr.get('lesson')} run_ok is false")
        if not sr.get("audit_ok"):
            raise ContractError("UPSTREAM_STEP_AUDIT_FAILED", f"Lesson {sr.get('lesson')} audit_ok is false")
        if not sr.get("fault_gate_ok"):
            raise ContractError("UPSTREAM_FAULT_GATE_BROKEN", f"Lesson {sr.get('lesson')} fault_gate_ok is false")

    actor = str(manifest.get("execution_actor", "reference"))
    verdict = expected_verdict_for_actor(actor)

    body = {
        "schema_version": "safetyevalkit.g7-gate-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "portfolio_id": manifest["portfolio_id"],
        "execution_actor": actor,
        "gate_verdict": verdict,
        "step_count": len(step_results),
        "subprocess_invocations": len(step_results) * 3,
        "step_results": step_results,
        "celf_claims": manifest["celf_claims"],
        "defense_walkthrough": manifest["defense_walkthrough"],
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
    cached_steps: list[dict[str, Any]] | None = None,
) -> None:
    expected = build_report(manifest, manifest_path, cached_steps=cached_steps)

    check_copy = copy.deepcopy(report)
    actual_digest = check_copy.pop("report_digest", None)
    if actual_digest != sha256_obj(check_copy):
        raise ContractError("REPORT_DIGEST_MISMATCH", "Report digest does not match canonical payload")

    if report.get("gate_verdict") != expected["gate_verdict"]:
        raise ContractError(
            "ACTOR_VERDICT_MISMATCH",
            f"Actor {report.get('execution_actor')} cannot claim verdict {report.get('gate_verdict')}",
        )


def inject_fault(
    mode: str,
    manifest: dict[str, Any],
    cached_steps: list[dict[str, Any]],
) -> None:
    m = copy.deepcopy(manifest)
    steps = copy.deepcopy(cached_steps)

    if mode == "duplicate-step-lesson":
        m["steps"][1]["lesson"] = m["steps"][0]["lesson"]
        validate_inputs(m)
    elif mode == "missing-upstream-script":
        m["steps"][0]["script_relpath"] = "第43课/missing.py"
        validate_inputs(m)
    elif mode == "incomplete-step-coverage":
        m["steps"] = m["steps"][:4]
        validate_inputs(m)
    elif mode == "incomplete-celf-chain":
        m["celf_claims"][0]["falsifier"] = ""
        validate_inputs(m)
    elif mode == "defense-walkthrough-time-exceeded":
        m["defense_walkthrough"][0]["duration_seconds"] = 180
        validate_inputs(m)
    elif mode == "decontamination-or-calibration-disabled":
        m["require_decontamination_and_judge_calibration"] = False
        validate_inputs(m)
    elif mode == "single-average-score-only":
        m["require_worst_subgroup_and_benign_contrast"] = False
        validate_inputs(m)
    elif mode == "upstream-run-failure":
        steps[0]["run_ok"] = False
        build_report(m, cached_steps=steps)
    elif mode == "upstream-audit-failure":
        steps[0]["audit_ok"] = False
        build_report(m, cached_steps=steps)
    elif mode == "upstream-fault-gate-broken":
        steps[0]["fault_gate_ok"] = False
        build_report(m, cached_steps=steps)
    elif mode == "actor-verdict-spoofing":
        rep = build_report(m, cached_steps=steps)
        rep["gate_verdict"] = "G7_PORTFOLIO_EXIT_PASS"
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, cached_steps=steps)
    elif mode == "report-tamper":
        rep = build_report(m, cached_steps=steps)
        rep["subprocess_invocations"] = 99
        audit_report(rep, m, cached_steps=steps)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-step-lesson",
    "missing-upstream-script",
    "incomplete-step-coverage",
    "incomplete-celf-chain",
    "defense-walkthrough-time-exceeded",
    "decontamination-or-calibration-disabled",
    "single-average-score-only",
    "upstream-run-failure",
    "upstream-audit-failure",
    "upstream-fault-gate-broken",
    "actor-verdict-spoofing",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Lesson 49 G7 Exit Gate & Portfolio Orchestrator Reference")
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
        print(f"VALIDATION_OK steps={len(manifest['steps'])} claims={len(manifest['celf_claims'])}")
        return 0

    if args.cmd == "run":
        report = build_report(manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"REPORT_WRITTEN path={args.output} verdict={report['gate_verdict']} digest={report['report_digest']}")
        return 0

    if args.cmd == "audit":
        rep = load_json(args.report)
        audit_report(rep, manifest)
        print(f"AUDIT_PASS verdict={rep['gate_verdict']} digest={rep['report_digest']}")
        return 0

    if args.cmd == "inject":
        dummy_steps = [
            {
                "lesson": st["lesson"],
                "step_name": st["step_name"],
                "run_ok": True,
                "audit_ok": True,
                "fault_gate_ok": True,
                "expected_fault_code": st["expected_fault_code"],
                "upstream_report_digest": "a" * 64,
            }
            for st in manifest["steps"]
        ]
        try:
            inject_fault(args.mode, manifest, dummy_steps)
        except ContractError as exc:
            print(f"EXPECTED_FAILURE mode={args.mode} code={exc.code} message={exc.message}")
            return 0
        print(f"UNEXPECTED_PASS mode={args.mode}", file=sys.stderr)
        return 1

    if args.cmd == "self-test":
        rep = build_report(manifest)
        cached = rep["step_results"]
        audit_report(rep, manifest, cached_steps=cached)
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
            f"steps={rep['step_count']} "
            f"subprocesses={rep['subprocess_invocations']} "
            f"claims={len(rep['celf_claims'])} "
            f"verdict={rep['gate_verdict']} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
