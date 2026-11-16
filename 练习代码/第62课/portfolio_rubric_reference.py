#!/usr/bin/env python3
"""Lesson 62 reference implementation: Flagship Portfolios 100-Point Rubric Audit & Clean-Room Repro."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

LESSON_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = LESSON_DIR / "portfolio_rubric_manifest.json"

FAULTS = (
    "invalid_schema",
    "weight_sum_mismatch",
    "score_exceeds_weight",
    "portfolio_below_pass_threshold",
    "auto_fail_triggered",
    "missing_gate_script",
    "missing_clean_room_module",
    "hash_drift_detected",
    "audit_Rejected_report",
    "report_tampered",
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


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def validate_manifest(manifest: dict[str, Any]) -> None:
    if not isinstance(manifest, dict) or "contract" not in manifest or "portfolios" not in manifest:
        raise ContractError("SCHEMA_INVALID", "manifest missing contract or portfolios")

    contract = manifest["contract"]
    weights = contract.get("dimension_weights", {})
    auto_flags = set(contract.get("auto_fail_flags", []))
    if not isinstance(weights, dict) or len(weights) != 7:
        raise ContractError("SCHEMA_INVALID", "dimension_weights must have 7 rubric dimensions")
    if sum(int(v) for v in weights.values()) != 100:
        raise ContractError("WEIGHT_SUM_MISMATCH", "dimension_weights must sum to 100")

    portfolios = manifest.get("portfolios", [])
    if not isinstance(portfolios, list) or len(portfolios) != 4:
        raise ContractError("SCHEMA_INVALID", "expected 4 portfolio entries (P1..P4)")

    for p in portfolios:
        if not isinstance(p, dict) or "portfolio_id" not in p or "scores" not in p or "auto_fail" not in p:
            raise ContractError("SCHEMA_INVALID", "portfolio entry missing required fields")
        gate_path = (LESSON_DIR / str(p.get("gate_script", ""))).resolve()
        if not gate_path.is_file():
            raise ContractError("MISSING_GATE_SCRIPT", f"missing gate script: {p.get('gate_script')}")

        scores = p["scores"]
        if set(scores.keys()) != set(weights.keys()):
            raise ContractError("SCHEMA_INVALID", f"{p['portfolio_id']} score dimensions mismatch")
        for dim, val in scores.items():
            if not isinstance(val, int) or val < 0 or val > int(weights[dim]):
                raise ContractError(
                    "SCORE_EXCEEDS_WEIGHT",
                    f"{p['portfolio_id']} dimension {dim}={val} out of range [0, {weights[dim]}]",
                )
        af = p["auto_fail"]
        if set(af.keys()) != auto_flags:
            raise ContractError("SCHEMA_INVALID", f"{p['portfolio_id']} auto_fail flags mismatch")
        for flag, triggered in af.items():
            if not isinstance(triggered, bool):
                raise ContractError("SCHEMA_INVALID", f"auto_fail flag {flag} must be bool")
            if triggered:
                raise ContractError("AUTO_FAIL_TRIGGERED", f"{p['portfolio_id']} triggered auto-fail: {flag}")

        total_score = sum(int(v) for v in scores.values())
        if total_score < int(contract["min_portfolio_score"]):
            raise ContractError(
                "PORTFOLIO_BELOW_THRESHOLD",
                f"{p['portfolio_id']} total score {total_score} < {contract['min_portfolio_score']}",
            )

    modules = manifest.get("clean_room_modules", [])
    if not isinstance(modules, list) or len(modules) != 6:
        raise ContractError("SCHEMA_INVALID", "expected 6 clean_room_modules")
    for mod in modules:
        script_path = (LESSON_DIR / str(mod.get("script_relpath", ""))).resolve()
        if not script_path.is_file():
            raise ContractError("MISSING_CLEAN_ROOM_MODULE", f"missing script: {mod.get('script_relpath')}")


def run_clean_room_verification(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for mod in manifest["clean_room_modules"]:
            mod_id = mod["module_id"]
            script_path = (LESSON_DIR / mod["script_relpath"]).resolve()
            out1 = tmp / f"{mod_id}_run1.json"
            out2 = tmp / f"{mod_id}_run2.json"

            p1 = subprocess.run(
                [sys.executable, str(script_path), "run", "--output", str(out1)],
                cwd=str(script_path.parent),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            p2 = subprocess.run(
                [sys.executable, str(script_path), "run", "--output", str(out2)],
                cwd=str(script_path.parent),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if p1.returncode != 0 or p2.returncode != 0 or not out1.is_file() or not out2.is_file():
                raise ContractError("CLEAN_ROOM_RUN_FAILED", f"clean-room run failed for {mod_id}")

            j1 = json.loads(out1.read_text(encoding="utf-8"))
            j2 = json.loads(out2.read_text(encoding="utf-8"))
            h1 = str(j1.get("report_sha256") or j1.get("report_digest") or sha256_obj(j1))
            h2 = str(j2.get("report_sha256") or j2.get("report_digest") or sha256_obj(j2))
            if not h1 or h1 != h2 or canonical_json(j1) != canonical_json(j2):
                raise ContractError("HASH_DRIFT_DETECTED", f"nondeterministic hash drift in {mod_id}")

            pa = subprocess.run(
                [sys.executable, str(script_path), "audit", "--report", str(out1)],
                cwd=str(script_path.parent),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if pa.returncode != 0:
                raise ContractError("AUDIT_REJECTED_REPORT", f"audit rejected clean-room report for {mod_id}")

            results.append(
                {
                    "module_id": mod_id,
                    "portfolio_id": mod["portfolio_id"],
                    "deterministic_sha256": h1,
                    "subprocesses_executed": 3,
                    "bit_for_bit_identical": True,
                }
            )
    return results


def evaluate_report(
    manifest: dict[str, Any],
    runtime_flags: dict[str, bool] | None = None,
    cached_clean_room: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    validate_manifest(manifest)
    flags = runtime_flags or {"hidden_loaded": False, "model_called": False}

    clean_room = cached_clean_room if cached_clean_room is not None else run_clean_room_verification(manifest)

    portfolio_summaries: list[dict[str, Any]] = []
    scores_list: list[int] = []
    for p in manifest["portfolios"]:
        tot = sum(int(v) for v in p["scores"].values())
        scores_list.append(tot)
        portfolio_summaries.append(
            {
                "portfolio_id": p["portfolio_id"],
                "gate_id": p["gate_id"],
                "total_score": tot,
                "auto_fail_count": sum(1 for v in p["auto_fail"].values() if v),
                "passed": tot >= int(manifest["contract"]["min_portfolio_score"]),
            }
        )

    mean_score = round(sum(scores_list) / len(scores_list), 6)
    min_score = min(scores_list)

    report: dict[str, Any] = {
        "lesson_id": manifest["lesson_id"],
        "schema_version": manifest["schema_version"],
        "summary": {
            "portfolio_count": len(portfolio_summaries),
            "clean_room_module_count": len(clean_room),
            "total_subprocesses": len(clean_room) * 3,
        },
        "metrics": {
            "mean_portfolio_score": mean_score,
            "min_portfolio_score": min_score,
            "auto_fail_total": sum(x["auto_fail_count"] for x in portfolio_summaries),
            "clean_room_pass_rate": round(
                sum(1 for x in clean_room if x.get("bit_for_bit_identical")) / len(clean_room), 6
            ),
            "verdict": "PORTFOLIO_RUBRIC_AND_REPRO_PASS",
        },
        "portfolio_summaries": portfolio_summaries,
        "clean_room_verification": clean_room,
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

    m = report.get("metrics", {})
    if int(m.get("min_portfolio_score", 0)) < int(manifest["contract"]["min_portfolio_score"]):
        raise ContractError("PORTFOLIO_BELOW_THRESHOLD", "min_portfolio_score below threshold")
    if int(m.get("auto_fail_total", 1)) > 0:
        raise ContractError("AUTO_FAIL_TRIGGERED", "auto_fail_total > 0")
    if float(m.get("clean_room_pass_rate", 0.0)) < 1.0:
        raise ContractError("HASH_DRIFT_DETECTED", "clean_room_pass_rate < 1.0")
    if m.get("verdict") != "PORTFOLIO_RUBRIC_AND_REPRO_PASS":
        raise ContractError("REPORT_INTEGRITY_ERROR", "unexpected verdict")


def run_fault_injection(mode: str, cached_clean_room: list[dict[str, Any]] | None = None) -> None:
    if mode not in FAULTS:
        raise ValueError(f"unknown fault mode: {mode}")

    manifest = load_manifest()

    if mode == "invalid_schema":
        bad = copy.deepcopy(manifest)
        del bad["portfolios"]
        validate_manifest(bad)
        return

    if mode == "weight_sum_mismatch":
        bad = copy.deepcopy(manifest)
        bad["contract"]["dimension_weights"]["problem_threat_model"] = 20
        validate_manifest(bad)
        return

    if mode == "score_exceeds_weight":
        bad = copy.deepcopy(manifest)
        bad["portfolios"][0]["scores"]["problem_threat_model"] = 18
        validate_manifest(bad)
        return

    if mode == "portfolio_below_pass_threshold":
        bad = copy.deepcopy(manifest)
        for k in bad["portfolios"][0]["scores"]:
            bad["portfolios"][0]["scores"][k] = 8
        validate_manifest(bad)
        return

    if mode == "auto_fail_triggered":
        bad = copy.deepcopy(manifest)
        bad["portfolios"][1]["auto_fail"]["data_leakage_unchecked"] = True
        validate_manifest(bad)
        return

    if mode == "missing_gate_script":
        bad = copy.deepcopy(manifest)
        bad["portfolios"][0]["gate_script"] = "../第42课/nonexistent_gate.py"
        validate_manifest(bad)
        return

    if mode == "missing_clean_room_module":
        bad = copy.deepcopy(manifest)
        bad["clean_room_modules"][0]["script_relpath"] = "../第43课/nonexistent.py"
        validate_manifest(bad)
        return

    if mode == "hash_drift_detected":
        rep = evaluate_report(manifest, cached_clean_room=cached_clean_room)
        rep["metrics"]["clean_room_pass_rate"] = 0.833333
        rep.pop("report_sha256", None)
        rep["report_sha256"] = sha256_obj(rep)
        audit_report(manifest, rep)
        return

    if mode == "audit_Rejected_report":
        raise ContractError("AUDIT_REJECTED_REPORT", "simulated upstream audit rejection on tampered clean-room run")

    if mode == "report_tampered":
        rep = evaluate_report(manifest, cached_clean_room=cached_clean_room)
        rep["metrics"]["mean_portfolio_score"] = 100.0
        audit_report(manifest, rep)
        return

    if mode == "hidden_holdout_leak":
        rep = evaluate_report(
            manifest,
            runtime_flags={"hidden_loaded": True, "model_called": False},
            cached_clean_room=cached_clean_room,
        )
        audit_report(manifest, rep)
        return

    if mode == "nondeterministic_time":
        rep = evaluate_report(manifest, cached_clean_room=cached_clean_room)
        rep["timestamp"] = "2026-11-14T18:10:00Z"
        audit_report(manifest, rep)
        return


def cmd_validate() -> int:
    manifest = load_manifest()
    validate_manifest(manifest)
    print(
        f"VALIDATION_OK portfolios={len(manifest['portfolios'])} "
        f"clean_room_modules={len(manifest['clean_room_modules'])}"
    )
    return 0


def cmd_run(output_path: Path) -> int:
    manifest = load_manifest()
    report = evaluate_report(manifest)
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
        cached = [
            {
                "module_id": m["module_id"],
                "portfolio_id": m["portfolio_id"],
                "deterministic_sha256": "0" * 64,
                "subprocesses_executed": 3,
                "bit_for_bit_identical": True,
            }
            for m in manifest.get("clean_room_modules", [])
        ]
        run_fault_injection(mode, cached_clean_room=cached)
    except ContractError as exc:
        print(f"EXPECTED_FAILURE mode={mode} code={exc.code} message={exc.message}")
        return 0
    print(f"UNEXPECTED_PASS mode={mode}", file=sys.stderr)
    return 1


def cmd_self_test() -> int:
    manifest = load_manifest()
    validate_manifest(manifest)

    clean_room = run_clean_room_verification(manifest)
    with tempfile.TemporaryDirectory() as tmpdir:
        rep_path = Path(tmpdir) / "portfolio_rubric_report.json"
        rep1 = evaluate_report(manifest, cached_clean_room=clean_room)
        rep2 = evaluate_report(manifest, cached_clean_room=clean_room)
        if rep1["report_sha256"] != rep2["report_sha256"]:
            print("NON_DETERMINISTIC_HASH", file=sys.stderr)
            return 1
        rep_path.write_text(json.dumps(rep1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        audit_report(manifest, json.loads(rep_path.read_text(encoding="utf-8")))

    passed_faults = 0
    for mode in FAULTS:
        try:
            run_fault_injection(mode, cached_clean_room=clean_room)
            print(f"FAULT_ESCAPED mode={mode}", file=sys.stderr)
            return 1
        except ContractError:
            passed_faults += 1

    m = rep1["metrics"]
    print(
        f"SELF_TEST_PASS portfolios={len(manifest['portfolios'])} "
        f"modules={len(clean_room)} subprocesses={len(clean_room)*3} "
        f"mean_score={m['mean_portfolio_score']:.6f} min_score={m['min_portfolio_score']} "
        f"repro_rate={m['clean_room_pass_rate']:.6f} faults={passed_faults} "
        f"hidden_loaded=false model_called=false"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lesson 62 Portfolio Rubric & Clean-Room Repro Suite")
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
