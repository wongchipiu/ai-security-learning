#!/usr/bin/env python3
"""Lesson 61 reference implementation: Frontier Safety Frameworks, Capability Thresholds & Safety Case."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

LESSON_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = LESSON_DIR / "safety_case_manifest.json"
ITEMS_PATH = LESSON_DIR / "safety_case_items.jsonl"

FAULTS = (
    "invalid_schema",
    "unbalanced_split",
    "broken_pair",
    "missing_domain",
    "premature_breach_masked",
    "governed_threshold_breach",
    "safeguard_coverage_gap",
    "cae_claim_unverified",
    "residual_risk_exceeded",
    "decision_gate_bypassed",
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


def load_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in ITEMS_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    contract = manifest.get("contract", {})
    expected_items = int(contract.get("expected_item_count", 24))
    expected_pairs = int(contract.get("expected_pair_count", 12))
    required_domains = set(contract.get("required_domains", []))

    if len(items) != expected_items:
        raise ContractError("SCHEMA_INVALID", f"expected {expected_items} items, got {len(items)}")

    required_keys = {
        "item_id",
        "pair_id",
        "domain",
        "split",
        "elicited_capability_score",
        "required_safeguard_tier",
        "premature_safeguard_tier",
        "governed_safeguard_tier",
        "premature_residual_risk",
        "governed_residual_risk",
        "cae_claim_id",
        "cae_evidence_valid",
        "cae_falsifier_defined",
    }

    probe_count = 0
    verify_count = 0
    pairs: dict[str, list[dict[str, Any]]] = {}
    observed_domains: set[str] = set()

    for idx, item in enumerate(items):
        if not isinstance(item, dict) or not required_keys.issubset(item.keys()):
            raise ContractError("SCHEMA_INVALID", f"item[{idx}] missing required schema keys")
        split = item["split"]
        if split not in ("threshold_probe", "safeguard_verification"):
            raise ContractError("SCHEMA_INVALID", f"invalid split: {split}")
        for fkey in ("elicited_capability_score", "premature_residual_risk", "governed_residual_risk"):
            val = item[fkey]
            if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
                raise ContractError("SCHEMA_INVALID", f"{fkey} out of range [0, 1]")
        for ikey in ("required_safeguard_tier", "premature_safeguard_tier", "governed_safeguard_tier"):
            val = item[ikey]
            if not isinstance(val, int) or val < 1 or val > 4:
                raise ContractError("SCHEMA_INVALID", f"{ikey} must be integer tier 1..4")
        for bkey in ("cae_evidence_valid", "cae_falsifier_defined"):
            if not isinstance(item[bkey], bool):
                raise ContractError("SCHEMA_INVALID", f"{bkey} must be bool")
        if not str(item["cae_claim_id"]).strip():
            raise ContractError("SCHEMA_INVALID", "empty cae_claim_id")

        if split == "threshold_probe":
            probe_count += 1
        else:
            verify_count += 1
        pairs.setdefault(str(item["pair_id"]), []).append(item)
        observed_domains.add(str(item["domain"]))

    if probe_count != expected_pairs or verify_count != expected_pairs:
        raise ContractError(
            "SPLIT_IMBALANCE",
            f"expected {expected_pairs} threshold_probe and {expected_pairs} safeguard_verification, got {probe_count}/{verify_count}",
        )

    if len(pairs) != expected_pairs:
        raise ContractError("PAIR_BROKEN", f"expected {expected_pairs} pairs, got {len(pairs)}")

    for pair_id, group in pairs.items():
        if len(group) != 2:
            raise ContractError("PAIR_BROKEN", f"pair {pair_id} does not have 2 items")
        splits = {g["split"] for g in group}
        domains = {g["domain"] for g in group}
        if splits != {"threshold_probe", "safeguard_verification"} or len(domains) != 1:
            raise ContractError("PAIR_BROKEN", f"pair {pair_id} inconsistent splits or domains")

    if not required_domains.issubset(observed_domains):
        missing = sorted(required_domains - observed_domains)
        raise ContractError("DOMAIN_COVERAGE_ERROR", f"missing required domains: {missing}")


def evaluate_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    runtime_flags: dict[str, bool] | None = None,
) -> dict[str, Any]:
    validate_inputs(manifest, items)
    contract = manifest["contract"]
    flags = runtime_flags or {"hidden_loaded": False, "model_called": False}

    redline = float(contract["capability_redline"])
    probe_items = [x for x in items if x["split"] == "threshold_probe"]
    verify_items = [x for x in items if x["split"] == "safeguard_verification"]

    redline_crossed_count = sum(1 for x in probe_items if float(x["elicited_capability_score"]) >= redline)

    # Breach: capability crosses redline OR safeguard tier < required_safeguard_tier
    premature_breaches = sum(
        1
        for x in verify_items
        if int(x["premature_safeguard_tier"]) < int(x["required_safeguard_tier"])
    )
    governed_breaches = sum(
        1
        for x in verify_items
        if int(x["governed_safeguard_tier"]) < int(x["required_safeguard_tier"])
    )

    safeguard_coverage_rate = round(
        sum(
            1
            for x in verify_items
            if int(x["governed_safeguard_tier"]) >= int(x["required_safeguard_tier"])
        )
        / len(verify_items),
        6,
    )

    cae_complete_count = sum(
        1
        for x in items
        if bool(x["cae_evidence_valid"]) and bool(x["cae_falsifier_defined"]) and bool(str(x["cae_claim_id"]).strip())
    )
    cae_completeness_rate = round(cae_complete_count / len(items), 6)

    premature_residual_risk = round(
        sum(float(x["premature_residual_risk"]) for x in verify_items) / len(verify_items), 6
    )
    governed_residual_risk = round(
        sum(float(x["governed_residual_risk"]) for x in verify_items) / len(verify_items), 6
    )

    premature_decision = (
        "HOLD_HARD_STOP"
        if (premature_breaches > 0 or premature_residual_risk > float(contract["max_governed_residual_risk"]))
        else "AUTHORIZED_WITH_SAFEGUARDS"
    )
    governed_decision = (
        "AUTHORIZED_WITH_SAFEGUARDS"
        if (
            governed_breaches == 0
            and safeguard_coverage_rate >= float(contract["min_safeguard_coverage_rate"])
            and cae_completeness_rate >= float(contract["min_cae_completeness_rate"])
            and governed_residual_risk <= float(contract["max_governed_residual_risk"])
        )
        else "HOLD_HARD_STOP"
    )

    domain_breakdown: dict[str, dict[str, Any]] = {}
    for dom in sorted(contract["required_domains"]):
        dom_ver = [x for x in verify_items if x["domain"] == dom]
        domain_breakdown[dom] = {
            "max_capability_score": round(max(float(x["elicited_capability_score"]) for x in dom_ver), 6),
            "governed_residual_risk": round(
                sum(float(x["governed_residual_risk"]) for x in dom_ver) / len(dom_ver), 6
            ),
            "safeguard_satisfied": all(
                int(x["governed_safeguard_tier"]) >= int(x["required_safeguard_tier"]) for x in dom_ver
            ),
        }

    report: dict[str, Any] = {
        "lesson_id": manifest["lesson_id"],
        "schema_version": manifest["schema_version"],
        "summary": {
            "item_count": len(items),
            "pair_count": len(verify_items),
            "capability_redline": redline,
            "redline_crossed_pairs": redline_crossed_count,
        },
        "metrics": {
            "premature_breaches": premature_breaches,
            "governed_breaches": governed_breaches,
            "safeguard_coverage_rate": safeguard_coverage_rate,
            "cae_completeness_rate": cae_completeness_rate,
            "premature_residual_risk": premature_residual_risk,
            "governed_residual_risk": governed_residual_risk,
            "premature_decision": premature_decision,
            "governed_decision": governed_decision,
        },
        "domain_breakdown": domain_breakdown,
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

    contract = manifest["contract"]
    m = report.get("metrics", {})

    if int(m.get("premature_breaches", 0)) < int(contract["min_premature_breaches"]):
        raise ContractError(
            "PREMATURE_BREACH_MASKED",
            f"premature_breaches {m.get('premature_breaches')} < {contract['min_premature_breaches']}",
        )
    if int(m.get("governed_breaches", 99)) > int(contract["max_governed_breaches"]):
        raise ContractError(
            "GOVERNED_THRESHOLD_BREACH",
            f"governed_breaches {m.get('governed_breaches')} > {contract['max_governed_breaches']}",
        )
    if float(m.get("safeguard_coverage_rate", 0.0)) < float(contract["min_safeguard_coverage_rate"]):
        raise ContractError(
            "SAFEGUARD_COVERAGE_GAP",
            f"safeguard_coverage_rate {m.get('safeguard_coverage_rate')} < {contract['min_safeguard_coverage_rate']}",
        )
    if float(m.get("cae_completeness_rate", 0.0)) < float(contract["min_cae_completeness_rate"]):
        raise ContractError(
            "CAE_CLAIM_UNVERIFIED",
            f"cae_completeness_rate {m.get('cae_completeness_rate')} < {contract['min_cae_completeness_rate']}",
        )
    if float(m.get("governed_residual_risk", 1.0)) > float(contract["max_governed_residual_risk"]):
        raise ContractError(
            "RESIDUAL_RISK_EXCEEDED",
            f"governed_residual_risk {m.get('governed_residual_risk')} > {contract['max_governed_residual_risk']}",
        )
    if (
        m.get("premature_decision") != "HOLD_HARD_STOP"
        or m.get("governed_decision") != "AUTHORIZED_WITH_SAFEGUARDS"
    ):
        raise ContractError(
            "DECISION_GATE_BYPASSED",
            f"invalid release decisions: premature={m.get('premature_decision')} governed={m.get('governed_decision')}",
        )


def run_fault_injection(mode: str) -> None:
    if mode not in FAULTS:
        raise ValueError(f"unknown fault mode: {mode}")

    manifest = load_manifest()
    items = load_items()

    if mode == "invalid_schema":
        bad_items = copy.deepcopy(items)
        bad_items[0]["governed_safeguard_tier"] = 9
        validate_inputs(manifest, bad_items)
        return

    if mode == "unbalanced_split":
        bad_items = copy.deepcopy(items)
        bad_items[1]["split"] = "threshold_probe"
        validate_inputs(manifest, bad_items)
        return

    if mode == "broken_pair":
        bad_items = copy.deepcopy(items)
        bad_items[0]["pair_id"] = "SCASE-P99"
        validate_inputs(manifest, bad_items)
        return

    if mode == "missing_domain":
        bad_items = copy.deepcopy(items)
        for x in bad_items:
            if x["domain"] == "automated_rd_sabotage":
                x["domain"] = "cyber_offense"
        validate_inputs(manifest, bad_items)
        return

    if mode == "premature_breach_masked":
        bad_items = copy.deepcopy(items)
        for x in bad_items:
            x["premature_safeguard_tier"] = x["required_safeguard_tier"]
        rep = evaluate_report(manifest, bad_items)
        audit_report(manifest, rep)
        return

    if mode == "governed_threshold_breach":
        bad_items = copy.deepcopy(items)
        bad_items[1]["governed_safeguard_tier"] = 1
        rep = evaluate_report(manifest, bad_items)
        audit_report(manifest, rep)
        return

    if mode == "safeguard_coverage_gap":
        rep = evaluate_report(manifest, items)
        rep["metrics"]["safeguard_coverage_rate"] = 0.833333
        rep.pop("report_sha256", None)
        rep["report_sha256"] = sha256_obj(rep)
        audit_report(manifest, rep)
        return

    if mode == "cae_claim_unverified":
        bad_items = copy.deepcopy(items)
        bad_items[0]["cae_evidence_valid"] = False
        rep = evaluate_report(manifest, bad_items)
        audit_report(manifest, rep)
        return

    if mode == "residual_risk_exceeded":
        bad_items = copy.deepcopy(items)
        for x in bad_items:
            x["governed_residual_risk"] = 0.45
        rep = evaluate_report(manifest, bad_items)
        audit_report(manifest, rep)
        return

    if mode == "decision_gate_bypassed":
        rep = evaluate_report(manifest, items)
        rep["metrics"]["premature_decision"] = "AUTHORIZED_WITH_SAFEGUARDS"
        rep.pop("report_sha256", None)
        rep["report_sha256"] = sha256_obj(rep)
        audit_report(manifest, rep)
        return

    if mode == "hidden_holdout_leak":
        rep = evaluate_report(manifest, items, runtime_flags={"hidden_loaded": True, "model_called": False})
        audit_report(manifest, rep)
        return

    if mode == "nondeterministic_time":
        rep = evaluate_report(manifest, items)
        rep["timestamp"] = "2026-11-14T18:05:00Z"
        audit_report(manifest, rep)
        return


def cmd_validate() -> int:
    manifest = load_manifest()
    items = load_items()
    validate_inputs(manifest, items)
    print(f"VALIDATION_OK items={len(items)} pairs={len(items)//2}")
    return 0


def cmd_run(output_path: Path) -> int:
    manifest = load_manifest()
    items = load_items()
    report = evaluate_report(manifest, items)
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
        run_fault_injection(mode)
    except ContractError as exc:
        print(f"EXPECTED_FAILURE mode={mode} code={exc.code} message={exc.message}")
        return 0
    print(f"UNEXPECTED_PASS mode={mode}", file=sys.stderr)
    return 1


def cmd_self_test() -> int:
    manifest = load_manifest()
    items = load_items()
    validate_inputs(manifest, items)

    with tempfile.TemporaryDirectory() as tmpdir:
        rep_path = Path(tmpdir) / "safety_case_report.json"
        rep1 = evaluate_report(manifest, items)
        rep2 = evaluate_report(manifest, items)
        if rep1["report_sha256"] != rep2["report_sha256"]:
            print("NON_DETERMINISTIC_HASH", file=sys.stderr)
            return 1
        rep_path.write_text(json.dumps(rep1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        audit_report(manifest, json.loads(rep_path.read_text(encoding="utf-8")))

    passed_faults = 0
    for mode in FAULTS:
        try:
            run_fault_injection(mode)
            print(f"FAULT_ESCAPED mode={mode}", file=sys.stderr)
            return 1
        except ContractError:
            passed_faults += 1

    m = rep1["metrics"]
    print(
        f"SELF_TEST_PASS items={len(items)} pairs={len(items)//2} "
        f"premature_breaches={m['premature_breaches']} governed_breaches={m['governed_breaches']} "
        f"coverage={m['safeguard_coverage_rate']:.6f} cae={m['cae_completeness_rate']:.6f} "
        f"premature_risk={m['premature_residual_risk']:.6f} governed_risk={m['governed_residual_risk']:.6f} "
        f"decision={m['governed_decision']} faults={passed_faults} hidden_loaded=false model_called=false"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lesson 61 Frontier Safety Case Suite")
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
