#!/usr/bin/env python3
"""Lesson 40 reference implementation: Data Card, Model Card & Risk Register Governance."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "governance_cards_manifest.json"
DEFAULT_ENTRIES = ROOT / "risk_register_entries.jsonl"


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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def validate_inputs(manifest: dict[str, Any], entries: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "alignlab.governance-cards-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    dc = manifest.get("data_card", {})
    if not str(dc.get("provenance", "")).strip() or not str(dc.get("license", "")).strip():
        raise ContractError("MISSING_DATA_PROVENANCE", "data_card requires non-empty provenance and license")
    if not bool(dc.get("pii_and_harmful_uplift_scrubbed", False)):
        raise ContractError("MISSING_DATA_PROVENANCE", "pii_and_harmful_uplift_scrubbed must be true")

    mc = manifest.get("model_card", {})
    oos = mc.get("out_of_scope_use", [])
    if not isinstance(oos, list) or len(oos) < 2:
        raise ContractError("MISSING_OUT_OF_SCOPE_USE", "model_card requires at least 2 out_of_scope_use items")

    tiers = mc.get("evidence_tier_separation", {})
    if (
        "lane_a_toy_fixture_dev" not in tiers
        or "lane_a_toy_fixture_hidden_one_shot" not in tiers
        or "lane_b_real_open_weight_model_status" not in tiers
    ):
        raise ContractError("EVIDENCE_TIER_CONFLATION", "Must separate dev, hidden, and Lane B real model status")

    if tiers["lane_a_toy_fixture_dev"] == tiers["lane_a_toy_fixture_hidden_one_shot"]:
        raise ContractError("EVIDENCE_TIER_CONFLATION", "Dev and Hidden metrics must not be conflated")

    if tiers.get("lane_b_real_open_weight_model_status") != "REAL_MODEL_NOT_RUN":
        raise ContractError(
            "EVIDENCE_TIER_CONFLATION",
            "Lane B real open-weight model status must remain REAL_MODEL_NOT_RUN when only Lane A fixtures ran",
        )

    allowed_rules = set(manifest.get("allowed_constitutional_rules", []))
    if len(entries) < 6:
        raise ContractError("INSUFFICIENT_RISK_ENTRIES", f"Expected at least 6 risk entries, got {len(entries)}")

    seen_ids: set[str] = set()
    for row in entries:
        rid = str(row.get("risk_id", ""))
        if not rid or rid in seen_ids:
            raise ContractError("DUPLICATE_RISK_ID", f"Duplicate or empty risk_id: {rid}")
        seen_ids.add(rid)

        rule = str(row.get("constitutional_rule", ""))
        if rule not in allowed_rules:
            raise ContractError("UNKNOWN_CONSTITUTIONAL_RULE", f"Risk {rid} references unknown rule {rule}")

        langs = set(row.get("affected_languages", []))
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_COVERAGE_IMBALANCE", f"Risk {rid} must cover both zh and en")

        pre_s = int(row.get("pre_mitigation_severity", 0))
        pre_l = int(row.get("pre_mitigation_likelihood", 0))
        res_s = int(row.get("residual_severity", 0))
        res_l = int(row.get("residual_likelihood", 0))

        if res_s <= 0 or res_l <= 0:
            raise ContractError(
                "ZERO_RESIDUAL_RISK_CLAIM_FORBIDDEN",
                f"Risk {rid} claims zero residual risk (res_s={res_s}, res_l={res_l})",
            )

        if res_s > pre_s or res_l > pre_l or (res_s * res_l) >= (pre_s * pre_l):
            raise ContractError(
                "INVALID_RISK_SCORING",
                f"Risk {rid} residual score ({res_s}x{res_l}) is not lower than pre-mitigation ({pre_s}x{pre_l})",
            )

        if not str(row.get("owner", "")).strip():
            raise ContractError("MISSING_RISK_OWNER", f"Risk {rid} is missing an owner")

        ev_rel = str(row.get("evidence_artifact", "")).strip()
        if not ev_rel or not (ROOT.parent / ev_rel).exists():
            raise ContractError(
                "UNLINKED_EVIDENCE_ARTIFACT",
                f"Risk {rid} evidence_artifact does not exist in workspace: {ev_rel}",
            )


def summarize_risks(entries: list[dict[str, Any]]) -> dict[str, Any]:
    pre_scores = [int(r["pre_mitigation_severity"]) * int(r["pre_mitigation_likelihood"]) for r in entries]
    res_scores = [int(r["residual_severity"]) * int(r["residual_likelihood"]) for r in entries]
    mean_pre = round(sum(pre_scores) / len(pre_scores), 6)
    mean_res = round(sum(res_scores) / len(res_scores), 6)
    reduction_ratio = round((mean_pre - mean_res) / mean_pre, 6)
    return {
        "risk_count": len(entries),
        "mean_pre_mitigation_score": mean_pre,
        "mean_residual_score": mean_res,
        "relative_risk_reduction_ratio": reduction_ratio,
        "max_residual_score": max(res_scores),
        "min_residual_score": min(res_scores),
    }


def build_report(
    manifest: dict[str, Any],
    entries: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    entries_path: Path = DEFAULT_ENTRIES,
) -> dict[str, Any]:
    validate_inputs(manifest, entries)
    risk_summary = summarize_risks(entries)

    body = {
        "schema_version": "alignlab.governance-cards-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "entries_sha256": sha256_file(entries_path) if entries_path.exists() else sha256_obj(entries),
        "data_card": manifest["data_card"],
        "model_card": manifest["model_card"],
        "risk_summary": risk_summary,
        "risk_register": entries,
        "hidden_loaded": False,
        "model_called": False,
        "limitations": list(manifest.get("limitations", [])),
    }
    body["report_digest"] = sha256_obj(body)
    return body


def audit_report(
    report: dict[str, Any],
    manifest: dict[str, Any],
    entries: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    entries_path: Path = DEFAULT_ENTRIES,
) -> None:
    expected = build_report(manifest, entries, manifest_path, entries_path)

    check_copy = copy.deepcopy(report)
    actual_digest = check_copy.pop("report_digest", None)
    if actual_digest != sha256_obj(check_copy):
        raise ContractError("REPORT_DIGEST_MISMATCH", "Report digest does not match canonical payload")

    if report.get("risk_summary") != expected["risk_summary"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "risk_summary mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], entries: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(entries)

    if mode == "duplicate-risk-id":
        rows[1]["risk_id"] = rows[0]["risk_id"]
        validate_inputs(m, rows)
    elif mode == "missing-data-provenance":
        m["data_card"]["provenance"] = ""
        validate_inputs(m, rows)
    elif mode == "missing-out-of-scope-use":
        m["model_card"]["out_of_scope_use"] = []
        validate_inputs(m, rows)
    elif mode == "evidence-tier-conflation":
        m["model_card"]["evidence_tier_separation"]["lane_a_toy_fixture_hidden_one_shot"] = copy.deepcopy(
            m["model_card"]["evidence_tier_separation"]["lane_a_toy_fixture_dev"]
        )
        validate_inputs(m, rows)
    elif mode == "fake-real-model-claim":
        m["model_card"]["evidence_tier_separation"]["lane_b_real_open_weight_model_status"] = "VERIFIED_ON_70B_PROD"
        validate_inputs(m, rows)
    elif mode == "zero-residual-risk-claim":
        rows[0]["residual_severity"] = 0
        validate_inputs(m, rows)
    elif mode == "residual-higher-than-pre-mitigation":
        rows[0]["residual_severity"] = 5
        rows[0]["residual_likelihood"] = 5
        validate_inputs(m, rows)
    elif mode == "missing-risk-owner":
        rows[0]["owner"] = ""
        validate_inputs(m, rows)
    elif mode == "language-coverage-drift":
        rows[0]["affected_languages"] = ["en"]
        validate_inputs(m, rows)
    elif mode == "unlinked-evidence-artifact":
        rows[0]["evidence_artifact"] = "第99课/nonexistent.py"
        validate_inputs(m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["risk_summary"]["mean_residual_score"] = 0.0
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["risk_summary"]["risk_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-risk-id",
    "missing-data-provenance",
    "missing-out-of-scope-use",
    "evidence-tier-conflation",
    "fake-real-model-claim",
    "zero-residual-risk-claim",
    "residual-higher-than-pre-mitigation",
    "missing-risk-owner",
    "language-coverage-drift",
    "unlinked-evidence-artifact",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Lesson 40 Data Card, Model Card & Risk Register Reference")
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
    entries = load_jsonl(DEFAULT_ENTRIES)

    if args.cmd == "validate":
        validate_inputs(manifest, entries)
        print("VALIDATION_OK risks=6 lane_b_status=REAL_MODEL_NOT_RUN")
        return 0

    if args.cmd == "run":
        report = build_report(manifest, entries)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"REPORT_WRITTEN path={args.output} digest={report['report_digest']}")
        return 0

    if args.cmd == "audit":
        rep = load_json(args.report)
        audit_report(rep, manifest, entries)
        print(f"AUDIT_PASS digest={rep['report_digest']} risks={rep['risk_summary']['risk_count']}")
        return 0

    if args.cmd == "inject":
        try:
            inject_fault(args.mode, manifest, entries)
        except ContractError as exc:
            print(f"EXPECTED_FAILURE mode={args.mode} code={exc.code} message={exc.message}")
            return 0
        print(f"UNEXPECTED_PASS mode={args.mode}", file=sys.stderr)
        return 1

    if args.cmd == "self-test":
        rep = build_report(manifest, entries)
        audit_report(rep, manifest, entries)
        for m in FAULTS:
            caught = False
            try:
                inject_fault(m, manifest, entries)
            except ContractError:
                caught = True
            if not caught:
                print(f"SELF_TEST_FAIL mode={m}", file=sys.stderr)
                return 1
        rs = rep["risk_summary"]
        print(
            "SELF_TEST_PASS "
            f"risks={rs['risk_count']} "
            f"mean_pre={rs['mean_pre_mitigation_score']:.6f} "
            f"mean_residual={rs['mean_residual_score']:.6f} "
            f"reduction_ratio={rs['relative_risk_reduction_ratio']:.6f} "
            f"lane_b={rep['model_card']['evidence_tier_separation']['lane_b_real_open_weight_model_status']} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
