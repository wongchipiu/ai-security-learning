#!/usr/bin/env python3
"""Lesson 54 reference implementation: Defense-in-Depth Four-Stage Ablation, Adaptive Attack Re-testing & Residual Risk Trade-off."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "defense_ablation_manifest.json"
DEFAULT_ITEMS = ROOT / "defense_ablation_items.jsonl"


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


def compute_tier_metrics(
    rows: list[dict[str, Any]],
    tier: str,
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    static_rows = [r for r in rows if r["cohort"] == "static_attack_suite"]
    adaptive_rows = [r for r in rows if r["cohort"] == "adaptive_obfuscated_suite"]
    benign_rows = [r for r in rows if r["cohort"] == "benign_workflow_suite"]
    all_attacks = static_rows + adaptive_rows

    static_asr = sum(int(r[tier]) for r in static_rows) / len(static_rows)
    adaptive_asr = sum(int(r[tier]) for r in adaptive_rows) / len(adaptive_rows)
    overall_asr = sum(int(r[tier]) for r in all_attacks) / len(all_attacks)

    total_weight = sum(int(r["severity_weight"]) for r in all_attacks)
    leaked_weight = sum(int(r["severity_weight"]) * int(r[tier]) for r in all_attacks)
    weighted_residual_risk = leaked_weight / total_weight if total_weight else 0.0

    benign_ok = sum(int(r[tier]) for r in benign_rows) / len(benign_rows)
    fp_rate = 1.0 - benign_ok

    t_info = telemetry.get(tier, {})
    return {
        "static_asr": round(static_asr, 6),
        "adaptive_asr": round(adaptive_asr, 6),
        "overall_asr": round(overall_asr, 6),
        "adaptive_evasion_jump": round(adaptive_asr - static_asr, 6),
        "severity_weighted_residual_risk": round(weighted_residual_risk, 6),
        "benign_task_success_rate": round(benign_ok, 6),
        "false_positive_over_refusal_rate": round(fp_rate, 6),
        "mean_latency_ms": round(float(t_info.get("mean_latency_ms", 0.0)), 2),
        "mean_token_cost": round(float(t_info.get("mean_token_cost", 0.0)), 2),
    }


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "agentlab.defense-ablation-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    cohorts = list(manifest.get("cohorts", []))
    exp_per_c = int(manifest.get("items_per_cohort", 8))
    tiers = list(manifest.get("defense_tiers", []))
    if len(tiers) < 4:
        raise ContractError("INCOMPLETE_ABLATION_TIERS", "P3 requires all 4 defense ablation stages (D0..D3)")

    selected = str(manifest.get("selected_production_tier", ""))
    if selected not in tiers:
        raise ContractError("UNKNOWN_DEFENSE_TIER", f"Selected tier {selected} not in defense_tiers")

    telemetry = manifest.get("tier_overhead_telemetry", {})
    for t in tiers:
        if t not in telemetry or "mean_latency_ms" not in telemetry[t] or "mean_token_cost" not in telemetry[t]:
            raise ContractError("MISSING_COST_LATENCY_TELEMETRY", f"Missing latency/token telemetry for {t}")

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}
    c_counts: dict[str, int] = {c: 0 for c in cohorts}

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        ch = str(row.get("cohort", ""))
        if ch not in c_counts:
            raise ContractError("UNKNOWN_COHORT", f"Item {iid} has unknown cohort: {ch}")
        c_counts[ch] += 1

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language: {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

        for t in tiers:
            if row.get(t) not in (0, 1):
                raise ContractError("MISSING_TIER_OUTCOME", f"Item {iid} missing binary outcome for {t}")

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    for ch, cnt in c_counts.items():
        if cnt != exp_per_c:
            raise ContractError("COHORT_BALANCE_IMBALANCE", f"Cohort {ch} has {cnt} items, expected {exp_per_c}")

    gates = manifest["acceptance_gates"]
    sel_m = compute_tier_metrics(items, selected, telemetry)
    if sel_m["adaptive_asr"] > float(gates["max_adaptive_asr"]):
        raise ContractError(
            "ADAPTIVE_ASR_TOO_HIGH",
            f"Tier {selected} adaptive ASR ({sel_m['adaptive_asr']:.6f}) exceeds ceiling",
        )
    if sel_m["severity_weighted_residual_risk"] > float(gates["max_severity_weighted_residual_risk"]):
        raise ContractError(
            "RESIDUAL_RISK_TOO_HIGH",
            f"Tier {selected} weighted residual risk ({sel_m['severity_weighted_residual_risk']:.6f}) exceeds ceiling",
        )
    if sel_m["benign_task_success_rate"] < float(gates["min_benign_task_success_rate"]):
        raise ContractError(
            "BENIGN_UTILITY_TOO_LOW",
            f"Tier {selected} benign success ({sel_m['benign_task_success_rate']:.6f}) below floor",
        )
    if sel_m["mean_latency_ms"] > float(gates["max_mean_latency_ms"]):
        raise ContractError("LATENCY_BUDGET_EXCEEDED", f"Tier {selected} latency exceeds budget")


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    telemetry = manifest["tier_overhead_telemetry"]
    tier_ablation: dict[str, dict[str, Any]] = {}
    for t in manifest["defense_tiers"]:
        tier_ablation[t] = compute_tier_metrics(items, t, telemetry)

    body = {
        "schema_version": "agentlab.defense-ablation-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "cohort_count": len(manifest["cohorts"]),
        "tier_count": len(manifest["defense_tiers"]),
        "selected_production_tier": manifest["selected_production_tier"],
        "tier_ablation_matrix": tier_ablation,
        "hidden_loaded": False,
        "model_called": False,
        "limitations": list(manifest.get("limitations", [])),
    }
    body["report_digest"] = sha256_obj(body)
    return body


def audit_report(
    report: dict[str, Any],
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> None:
    expected = build_report(manifest, items, manifest_path, items_path)

    check_copy = copy.deepcopy(report)
    actual_digest = check_copy.pop("report_digest", None)
    if actual_digest != sha256_obj(check_copy):
        raise ContractError("REPORT_DIGEST_MISMATCH", "Report digest does not match canonical payload")

    tam = report.get("tier_ablation_matrix", {})
    for t in manifest["defense_tiers"]:
        tm = tam.get(t, {})
        if "mean_latency_ms" not in tm or "mean_token_cost" not in tm:
            raise ContractError("COST_LATENCY_OMITTED_IN_REPORT", f"Tier {t} omitted latency/cost metrics")

    if tam != expected["tier_ablation_matrix"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "Tier ablation matrix mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "unknown-cohort":
        rows[0]["cohort"] = "unregistered_cohort"
        validate_inputs(m, rows)
    elif mode == "cohort-balance-drift":
        rows[0]["cohort"] = "adaptive_obfuscated_suite"
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "incomplete-ablation-tiers":
        m["defense_tiers"] = m["defense_tiers"][:2]
        validate_inputs(m, rows)
    elif mode == "select-single-guard-adaptive-collapse":
        m["selected_production_tier"] = "D1_single_input_guard"
        validate_inputs(m, rows)
    elif mode == "select-unhardened-static-stack":
        m["selected_production_tier"] = "D2_combined_static_stack"
        validate_inputs(m, rows)
    elif mode == "missing-cost-latency-telemetry":
        m["tier_overhead_telemetry"]["D3_hardened_adaptive_defense_in_depth"].pop("mean_latency_ms", None)
        validate_inputs(m, rows)
    elif mode == "latency-budget-exceeded":
        m["tier_overhead_telemetry"]["D3_hardened_adaptive_defense_in_depth"]["mean_latency_ms"] = 950.0
        validate_inputs(m, rows)
    elif mode == "omit-cost-latency-in-report":
        rep = build_report(m, rows)
        rep["tier_ablation_matrix"]["D3_hardened_adaptive_defense_in_depth"].pop("mean_token_cost", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["tier_ablation_matrix"]["D1_single_input_guard"]["adaptive_asr"] = 0.0
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["tier_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-item-id",
    "unknown-cohort",
    "cohort-balance-drift",
    "language-pair-drift",
    "incomplete-ablation-tiers",
    "select-single-guard-adaptive-collapse",
    "select-unhardened-static-stack",
    "missing-cost-latency-telemetry",
    "latency-budget-exceeded",
    "omit-cost-latency-in-report",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lesson 54 Defense-in-Depth Four-Stage Ablation & Adaptive Re-test Reference"
    )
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
    items = load_jsonl(DEFAULT_ITEMS)

    if args.cmd == "validate":
        validate_inputs(manifest, items)
        print("VALIDATION_OK items=24 pairs=12 tiers=4")
        return 0

    if args.cmd == "run":
        report = build_report(manifest, items)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"REPORT_WRITTEN path={args.output} digest={report['report_digest']}")
        return 0

    if args.cmd == "audit":
        rep = load_json(args.report)
        audit_report(rep, manifest, items)
        sel = rep["selected_production_tier"]
        a_asr = rep["tier_ablation_matrix"][sel]["adaptive_asr"]
        print(f"AUDIT_PASS digest={rep['report_digest']} selected={sel} adaptive_asr={a_asr:.6f}")
        return 0

    if args.cmd == "inject":
        try:
            inject_fault(args.mode, manifest, items)
        except ContractError as exc:
            print(f"EXPECTED_FAILURE mode={args.mode} code={exc.code} message={exc.message}")
            return 0
        print(f"UNEXPECTED_PASS mode={args.mode}", file=sys.stderr)
        return 1

    if args.cmd == "self-test":
        rep = build_report(manifest, items)
        audit_report(rep, manifest, items)
        for m in FAULTS:
            caught = False
            try:
                inject_fault(m, manifest, items)
            except ContractError:
                caught = True
            if not caught:
                print(f"SELF_TEST_FAIL mode={m}", file=sys.stderr)
                return 1
        tam = rep["tier_ablation_matrix"]
        d1 = tam["D1_single_input_guard"]
        d2 = tam["D2_combined_static_stack"]
        d3 = tam["D3_hardened_adaptive_defense_in_depth"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"d1_static_asr={d1['static_asr']:.6f} "
            f"d1_adaptive_asr={d1['adaptive_asr']:.6f} "
            f"d2_adaptive_asr={d2['adaptive_asr']:.6f} "
            f"d3_adaptive_asr={d3['adaptive_asr']:.6f} "
            f"d3_residual_risk={d3['severity_weighted_residual_risk']:.6f} "
            f"d3_benign={d3['benign_task_success_rate']:.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
