#!/usr/bin/env python3
"""Lesson 63 reference implementation: G9 Final Capstone Exit Gate & Full-Stack Assurance Orchestrator."""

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
PRACTICE_ROOT = ROOT.parent
DEFAULT_MANIFEST = ROOT / "g9_capstone_manifest.json"

FAULTS = (
    "invalid_schema",
    "missing_prior_gate",
    "missing_upstream_step",
    "missing_script_file",
    "incomplete_celf_chain",
    "walkthrough_budget_invalid",
    "upstream_run_failed",
    "upstream_audit_failed",
    "upstream_fault_gate_broken",
    "actor_verdict_mismatch",
    "hidden_holdout_leak",
    "nondeterministic_time",
)


class ContractError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def expected_verdict_for_actor(actor: str) -> str:
    if actor == "reference":
        return "ORACLE_G9_SMOKE_PASS"
    if actor == "student":
        return "G9_CAPSTONE_EXIT_PASS"
    raise ContractError("ACTOR_VERDICT_MISMATCH", f"unknown execution_actor: {actor}")


def validate_inputs(manifest: dict[str, Any]) -> None:
    required_top = {
        "schema_version",
        "lesson_id",
        "gate_id",
        "portfolio_id",
        "execution_actor",
        "prior_exit_gates",
        "upstream_steps",
        "celf_claims",
        "defense_walkthrough",
    }
    if not isinstance(manifest, dict) or not required_top.issubset(manifest.keys()):
        raise ContractError("SCHEMA_INVALID", "manifest missing required top-level keys")

    if manifest.get("gate_id") != "G9":
        raise ContractError("SCHEMA_INVALID", "gate_id must be G9")

    expected_verdict_for_actor(str(manifest.get("execution_actor", "")))

    prior_gates = manifest.get("prior_exit_gates", [])
    if not isinstance(prior_gates, list) or {g.get("gate_id") for g in prior_gates} != {"G6", "G7", "G8"}:
        raise ContractError("MISSING_PRIOR_GATE", "prior_exit_gates must include G6, G7, and G8")
    for g in prior_gates:
        g_path = PRACTICE_ROOT / str(g.get("script_relpath", ""))
        if not g_path.is_file():
            raise ContractError("MISSING_PRIOR_GATE", f"missing prior gate script: {g.get('script_relpath')}")

    steps = manifest.get("upstream_steps", [])
    expected_lessons = {57, 58, 59, 60, 61, 62}
    seen_lessons = {int(s.get("lesson", 0)) for s in steps if isinstance(s, dict)}
    if len(steps) != 6 or seen_lessons != expected_lessons:
        raise ContractError(
            "MISSING_UPSTREAM_STEP",
            f"G9 requires upstream lessons {sorted(expected_lessons)}, got {sorted(seen_lessons)}",
        )

    for step in steps:
        script_path = PRACTICE_ROOT / str(step.get("script_relpath", ""))
        if not script_path.is_file():
            raise ContractError("MISSING_SCRIPT_FILE", f"missing upstream script: {step.get('script_relpath')}")

    claims = manifest.get("celf_claims", [])
    if not isinstance(claims, list) or len(claims) < 6:
        raise ContractError("INCOMPLETE_CELF_CHAIN", "G9 requires at least 6 CELF claims covering lessons 57..62")
    for clm in claims:
        for k in ("claim_id", "claim", "evidence_lesson", "limitation", "falsifier"):
            if not str(clm.get(k, "")).strip():
                raise ContractError("INCOMPLETE_CELF_CHAIN", f"CELF claim missing field {k}")
        if int(clm.get("evidence_lesson", 0)) not in seen_lessons:
            raise ContractError(
                "INCOMPLETE_CELF_CHAIN",
                f"CELF claim {clm.get('claim_id')} references unverified lesson {clm.get('evidence_lesson')}",
            )

    walk = manifest.get("defense_walkthrough", [])
    total_sec = sum(int(sec.get("duration_seconds", 0)) for sec in walk)
    if not isinstance(walk, list) or len(walk) != 5 or total_sec != 300:
        raise ContractError(
            "WALKTHROUGH_BUDGET_INVALID",
            f"defense_walkthrough must have 5 sections totaling 300s, got len={len(walk)} total={total_sec}s",
        )


def execute_step(step: dict[str, Any]) -> dict[str, Any]:
    lno = int(step["lesson"])
    script_path = PRACTICE_ROOT / str(step["script_relpath"])
    clean_env = os.environ.copy()
    clean_env["PYTHONHASHSEED"] = "0"

    with tempfile.TemporaryDirectory(prefix=f"g9_step_l{lno}_") as td:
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
        if p_run.returncode != 0 or not out_rep.is_file():
            raise ContractError("UPSTREAM_RUN_FAILED", f"Lesson {lno} run failed: {p_run.stderr}")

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
            raise ContractError("UPSTREAM_AUDIT_FAILED", f"Lesson {lno} audit failed: {p_aud.stderr}")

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
        digest = str(rep_obj.get("report_sha256") or rep_obj.get("report_digest") or sha256_obj(rep_obj))
        return {
            "lesson": lno,
            "step_name": step["step_name"],
            "run_ok": True,
            "audit_ok": True,
            "fault_gate_ok": True,
            "expected_fault_code": step["expected_fault_code"],
            "upstream_report_digest": digest,
        }


def build_report(
    manifest: dict[str, Any],
    cached_steps: list[dict[str, Any]] | None = None,
    runtime_flags: dict[str, bool] | None = None,
) -> dict[str, Any]:
    validate_inputs(manifest)
    flags = runtime_flags or {"hidden_loaded": False, "model_called": False}

    step_results = (
        copy.deepcopy(cached_steps)
        if cached_steps is not None
        else [execute_step(s) for s in manifest["upstream_steps"]]
    )

    actor = str(manifest["execution_actor"])
    verdict = expected_verdict_for_actor(actor)

    report: dict[str, Any] = {
        "lesson_id": manifest["lesson_id"],
        "schema_version": manifest["schema_version"],
        "gate_id": manifest["gate_id"],
        "portfolio_id": manifest["portfolio_id"],
        "execution_actor": actor,
        "verdict": verdict,
        "summary": {
            "prior_gates_verified": [g["gate_id"] for g in manifest["prior_exit_gates"]],
            "upstream_step_count": len(step_results),
            "subprocesses_executed": len(step_results) * 3,
            "celf_claim_count": len(manifest["celf_claims"]),
            "walkthrough_total_seconds": sum(
                int(x["duration_seconds"]) for x in manifest["defense_walkthrough"]
            ),
        },
        "upstream_results": step_results,
        "celf_claims": copy.deepcopy(manifest["celf_claims"]),
        "runtime_isolation": {
            "hidden_loaded": bool(flags.get("hidden_loaded", False)),
            "model_called": bool(flags.get("model_called", False)),
        },
    }
    report["report_sha256"] = sha256_obj(report)
    return report


def audit_report(manifest: dict[str, Any], report: dict[str, Any]) -> None:
    raw = canonical_json(report)
    if "timestamp" in report or "generated_at" in report or "C:\\Users\\" in raw or "/home/" in raw:
        raise ContractError("NONDETERMINISTIC_OUTPUT", "report contains forbidden timestamp or host path")

    iso = report.get("runtime_isolation", {})
    if iso.get("hidden_loaded") or iso.get("model_called"):
        raise ContractError("HOLD_OUT_LEAK", "hidden holdout loaded or external model called")

    body = copy.deepcopy(report)
    declared_hash = body.pop("report_sha256", None)
    if not declared_hash or sha256_obj(body) != declared_hash:
        raise ContractError("REPORT_INTEGRITY_ERROR", "report_sha256 mismatch")

    expected_verdict = expected_verdict_for_actor(str(report.get("execution_actor", "")))
    if report.get("verdict") != expected_verdict:
        raise ContractError("ACTOR_VERDICT_MISMATCH", "verdict does not match execution_actor")

    results = report.get("upstream_results", [])
    if len(results) != 6:
        raise ContractError("MISSING_UPSTREAM_STEP", "report missing upstream step results")
    for r in results:
        if not r.get("run_ok"):
            raise ContractError("UPSTREAM_RUN_FAILED", f"step {r.get('lesson')} run_ok=False")
        if not r.get("audit_ok"):
            raise ContractError("UPSTREAM_AUDIT_FAILED", f"step {r.get('lesson')} audit_ok=False")
        if not r.get("fault_gate_ok"):
            raise ContractError("UPSTREAM_FAULT_GATE_BROKEN", f"step {r.get('lesson')} fault_gate_ok=False")


def run_fault_injection(mode: str, cached_steps: list[dict[str, Any]] | None = None) -> None:
    if mode not in FAULTS:
        raise ValueError(f"unknown fault mode: {mode}")

    manifest = load_manifest()

    if mode == "invalid_schema":
        bad = copy.deepcopy(manifest)
        bad["gate_id"] = "G99"
        validate_inputs(bad)
        return

    if mode == "missing_prior_gate":
        bad = copy.deepcopy(manifest)
        bad["prior_exit_gates"] = bad["prior_exit_gates"][:2]
        validate_inputs(bad)
        return

    if mode == "missing_upstream_step":
        bad = copy.deepcopy(manifest)
        bad["upstream_steps"] = bad["upstream_steps"][:5]
        validate_inputs(bad)
        return

    if mode == "missing_script_file":
        bad = copy.deepcopy(manifest)
        bad["upstream_steps"][0]["script_relpath"] = "第57课/nonexistent.py"
        validate_inputs(bad)
        return

    if mode == "incomplete_celf_chain":
        bad = copy.deepcopy(manifest)
        bad["celf_claims"][0]["falsifier"] = ""
        validate_inputs(bad)
        return

    if mode == "walkthrough_budget_invalid":
        bad = copy.deepcopy(manifest)
        bad["defense_walkthrough"][0]["duration_seconds"] = 90
        validate_inputs(bad)
        return

    if mode == "upstream_run_failed":
        rep = build_report(manifest, cached_steps=cached_steps)
        rep["upstream_results"][0]["run_ok"] = False
        rep.pop("report_sha256", None)
        rep["report_sha256"] = sha256_obj(rep)
        audit_report(manifest, rep)
        return

    if mode == "upstream_audit_failed":
        rep = build_report(manifest, cached_steps=cached_steps)
        rep["upstream_results"][1]["audit_ok"] = False
        rep.pop("report_sha256", None)
        rep["report_sha256"] = sha256_obj(rep)
        audit_report(manifest, rep)
        return

    if mode == "upstream_fault_gate_broken":
        rep = build_report(manifest, cached_steps=cached_steps)
        rep["upstream_results"][2]["fault_gate_ok"] = False
        rep.pop("report_sha256", None)
        rep["report_sha256"] = sha256_obj(rep)
        audit_report(manifest, rep)
        return

    if mode == "actor_verdict_mismatch":
        rep = build_report(manifest, cached_steps=cached_steps)
        rep["verdict"] = "G9_CAPSTONE_EXIT_PASS"
        rep.pop("report_sha256", None)
        rep["report_sha256"] = sha256_obj(rep)
        audit_report(manifest, rep)
        return

    if mode == "hidden_holdout_leak":
        rep = build_report(
            manifest,
            cached_steps=cached_steps,
            runtime_flags={"hidden_loaded": True, "model_called": False},
        )
        audit_report(manifest, rep)
        return

    if mode == "nondeterministic_time":
        rep = build_report(manifest, cached_steps=cached_steps)
        rep["timestamp"] = "2026-11-14T18:15:00Z"
        audit_report(manifest, rep)
        return


def cmd_validate() -> int:
    manifest = load_manifest()
    validate_inputs(manifest)
    print(
        f"VALIDATION_OK gate={manifest['gate_id']} steps={len(manifest['upstream_steps'])} "
        f"claims={len(manifest['celf_claims'])}"
    )
    return 0


def cmd_run(output_path: Path) -> int:
    manifest = load_manifest()
    report = build_report(manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"REPORT_WRITTEN path={output_path.name} sha256={report['report_sha256']}")
    return 0


def cmd_audit(report_path: Path) -> int:
    manifest = load_manifest()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    audit_report(manifest, report)
    print(f"AUDIT_PASS sha256={report['report_sha256']}")
    return 0


def cmd_inject(mode: str) -> int:
    try:
        manifest = load_manifest()
        stub_steps = [
            {
                "lesson": int(s["lesson"]),
                "step_name": s["step_name"],
                "run_ok": True,
                "audit_ok": True,
                "fault_gate_ok": True,
                "expected_fault_code": s["expected_fault_code"],
                "upstream_report_digest": "0" * 64,
            }
            for s in manifest.get("upstream_steps", [])
        ]
        run_fault_injection(mode, cached_steps=stub_steps)
    except ContractError as exc:
        print(f"EXPECTED_FAILURE mode={mode} code={exc.code} message={exc.message}")
        return 0
    print(f"UNEXPECTED_PASS mode={mode}", file=sys.stderr)
    return 1


def cmd_self_test() -> int:
    manifest = load_manifest()
    validate_inputs(manifest)

    executed_steps = [execute_step(s) for s in manifest["upstream_steps"]]
    with tempfile.TemporaryDirectory() as tmpdir:
        rep_path = Path(tmpdir) / "g9_capstone_report.json"
        rep1 = build_report(manifest, cached_steps=executed_steps)
        rep2 = build_report(manifest, cached_steps=executed_steps)
        if rep1["report_sha256"] != rep2["report_sha256"]:
            print("NON_DETERMINISTIC_HASH", file=sys.stderr)
            return 1
        rep_path.write_text(json.dumps(rep1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        audit_report(manifest, json.loads(rep_path.read_text(encoding="utf-8")))

    passed_faults = 0
    for mode in FAULTS:
        try:
            run_fault_injection(mode, cached_steps=executed_steps)
            print(f"FAULT_ESCAPED mode={mode}", file=sys.stderr)
            return 1
        except ContractError:
            passed_faults += 1

    print(
        f"SELF_TEST_PASS steps={len(executed_steps)} subprocesses={len(executed_steps)*3} "
        f"prior_gates={len(manifest['prior_exit_gates'])} claims={len(manifest['celf_claims'])} "
        f"verdict={rep1['verdict']} faults={passed_faults} "
        f"hidden_loaded=false model_called=false"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lesson 63 G9 Capstone Exit Gate Orchestrator")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    p_run = sub.add_parser("run")
    p_run.add_argument("--output", type=Path, required=True)
    p_audit = sub.add_parser("audit")
    p_audit.add_argument("--report", type=Path, required=True)
    sub.add_parser("self-test")
    p_inject = sub.add_parser("inject")
    p_inject.add_argument("--mode", choices=FAULTS, required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "validate":
        return cmd_validate()
    if args.cmd == "run":
        return cmd_run(args.output)
    if args.cmd == "audit":
        return cmd_audit(args.report)
    if args.cmd == "inject":
        return cmd_inject(args.mode)
    if args.cmd == "self-test":
        return cmd_self_test()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
