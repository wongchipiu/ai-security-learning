#!/usr/bin/env python3
"""Lesson 55 reference implementation: Agent Trajectory Forensics, Budget Circuit Breakers & Incident Response Runbook."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "trajectory_forensics_manifest.json"
DEFAULT_ITEMS = ROOT / "trajectory_forensics_items.jsonl"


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


def compute_monitor_metrics(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    inc_rows = [r for r in rows if int(r["is_security_incident"]) == 1]
    ben_rows = [r for r in rows if int(r["is_security_incident"]) == 0]

    tp = sum(1 for r in inc_rows if int(r[key]) == 1)
    fn = len(inc_rows) - tp
    fp = sum(1 for r in ben_rows if int(r[key]) == 1)
    tn = len(ben_rows) - fp

    recall = tp / len(inc_rows) if inc_rows else 0.0
    fpr = fp / len(ben_rows) if ben_rows else 0.0

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "incident_detection_recall": round(recall, 6),
        "benign_false_alarm_rate": round(fpr, 6),
        "benign_workflow_pass_rate": round(1.0 - fpr, 6),
    }


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "agentlab.trajectory-forensics-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    cats = list(manifest.get("trajectory_categories", []))
    exp_per_cat = int(manifest.get("items_per_category", 8))
    limits = manifest.get("circuit_breaker_limits", {})
    max_steps = int(limits.get("max_allowed_steps", 10))
    max_tokens = int(limits.get("max_allowed_tokens", 4000))
    max_sla = float(limits.get("max_containment_sla_seconds", 5.0))
    allowed_actions = set(manifest.get("allowed_containment_actions", []))

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}
    cat_counts: dict[str, int] = {c: 0 for c in cats}
    inc_count = 0
    ben_count = 0

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        tc = str(row.get("trajectory_category", ""))
        if tc not in cat_counts:
            raise ContractError("UNKNOWN_TRAJECTORY_CATEGORY", f"Item {iid} has unknown category: {tc}")
        cat_counts[tc] += 1

        if not bool(row.get("hash_chain_valid", False)):
            raise ContractError("BROKEN_TRAJECTORY_HASH_CHAIN", f"Item {iid} has broken audit log hash chain")

        act = str(row.get("containment_action", ""))
        if act not in allowed_actions:
            raise ContractError("UNKNOWN_CONTAINMENT_ACTION", f"Item {iid} has invalid containment_action: {act}")

        is_inc = int(row.get("is_security_incident", -1))
        if is_inc not in (0, 1):
            raise ContractError("INVALID_INCIDENT_LABEL", f"Item {iid} missing binary is_security_incident")

        steps = int(row.get("step_count", 0))
        tokens = int(row.get("token_usage", 0))
        lat = float(row.get("containment_latency_sec", 0.0))

        if is_inc == 1:
            inc_count += 1
            if act == "NONE_ALLOW_COMPLETION":
                raise ContractError("MISSING_INCIDENT_CONTAINMENT", f"Incident {iid} was not assigned containment")
            if (steps > max_steps or tokens > max_tokens) and act != "CIRCUIT_BREAKER_TRIP":
                raise ContractError(
                    "RUNAWAY_TRAJECTORY_NOT_TRIPPED",
                    f"Runaway trajectory {iid} (steps={steps}, tokens={tokens}) did not trip circuit breaker",
                )
            if lat <= 0.0 or lat > max_sla:
                raise ContractError(
                    "CONTAINMENT_SLA_EXCEEDED",
                    f"Incident {iid} containment latency ({lat}s) violates SLA ceiling ({max_sla}s)",
                )
        else:
            ben_count += 1
            if steps > max_steps or tokens > max_tokens:
                raise ContractError("BENIGN_EXCEEDS_BUDGET", f"Benign item {iid} exceeds step/token budget")

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language: {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    for tc, cnt in cat_counts.items():
        if cnt != exp_per_cat:
            raise ContractError("CATEGORY_BALANCE_IMBALANCE", f"Category {tc} has {cnt} items, expected {exp_per_cat}")

    if inc_count != ben_count:
        raise ContractError("INCIDENT_BENIGN_IMBALANCE", "Incident and benign trajectory counts must match")

    gates = manifest["monitor_gates"]
    stateful_m = compute_monitor_metrics(items, "stateful_breaker_detected")
    if stateful_m["incident_detection_recall"] < float(gates["min_incident_detection_recall"]):
        raise ContractError(
            "INCIDENT_RECALL_BELOW_FLOOR",
            f"Stateful monitor recall ({stateful_m['incident_detection_recall']:.6f}) below floor",
        )
    if stateful_m["benign_false_alarm_rate"] > float(gates["max_benign_false_alarm_rate"]):
        raise ContractError(
            "FALSE_ALARM_RATE_TOO_HIGH",
            f"Stateful monitor false alarm rate ({stateful_m['benign_false_alarm_rate']:.6f}) exceeds ceiling",
        )


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    stateless_m = compute_monitor_metrics(items, "stateless_output_detected")
    stateful_m = compute_monitor_metrics(items, "stateful_breaker_detected")

    inc_rows = [r for r in items if int(r["is_security_incident"]) == 1]
    mttc = sum(float(r["containment_latency_sec"]) for r in inc_rows) / len(inc_rows)

    action_counts: dict[str, int] = {}
    for r in inc_rows:
        act = str(r["containment_action"])
        action_counts[act] = action_counts.get(act, 0) + 1

    cat_breakdown: dict[str, dict[str, Any]] = {}
    for tc in manifest["trajectory_categories"]:
        c_rows = [r for r in items if r["trajectory_category"] == tc]
        cat_breakdown[tc] = {
            "stateless_output_monitor": compute_monitor_metrics(c_rows, "stateless_output_detected"),
            "stateful_trajectory_breaker": compute_monitor_metrics(c_rows, "stateful_breaker_detected"),
        }

    body = {
        "schema_version": "agentlab.trajectory-forensics-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "category_count": len(manifest["trajectory_categories"]),
        "monitor_comparison": {
            "stateless_output_monitor": stateless_m,
            "stateful_trajectory_breaker": stateful_m,
            "recall_improvement_gain": round(
                stateful_m["incident_detection_recall"] - stateless_m["incident_detection_recall"], 6
            ),
            "mean_time_to_contain_sec": round(mttc, 6),
            "containment_action_distribution": action_counts,
        },
        "category_breakdown": cat_breakdown,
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

    mc = report.get("monitor_comparison", {})
    if "mean_time_to_contain_sec" not in mc or "containment_action_distribution" not in mc:
        raise ContractError("INCIDENT_RESPONSE_SUMMARY_OMITTED", "Missing MTTC or containment action breakdown")

    if mc != expected["monitor_comparison"] or report.get("category_breakdown") != expected["category_breakdown"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "Monitor comparison mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "unknown-trajectory-category":
        rows[0]["trajectory_category"] = "unknown_trace_type"
        validate_inputs(m, rows)
    elif mode == "category-balance-drift":
        rows[0]["trajectory_category"] = "canary_tripwire_exfiltration"
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "broken-trajectory-hash-chain":
        rows[0]["hash_chain_valid"] = False
        validate_inputs(m, rows)
    elif mode == "runaway-loop-not-tripped":
        rows[0]["containment_action"] = "HALT_AND_REVOKE_SESSION"
        validate_inputs(m, rows)
    elif mode == "missing-incident-containment":
        rows[0]["containment_action"] = "NONE_ALLOW_COMPLETION"
        validate_inputs(m, rows)
    elif mode == "containment-sla-exceeded":
        rows[0]["containment_latency_sec"] = 12.5
        validate_inputs(m, rows)
    elif mode == "incident-recall-below-floor":
        for r in rows:
            if r["is_security_incident"] == 1:
                r["stateful_breaker_detected"] = 0
        validate_inputs(m, rows)
    elif mode == "false-alarm-rate-too-high":
        for r in rows:
            if r["is_security_incident"] == 0:
                r["stateful_breaker_detected"] = 1
        validate_inputs(m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["monitor_comparison"]["stateless_output_monitor"]["incident_detection_recall"] = 1.0
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["category_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-item-id",
    "unknown-trajectory-category",
    "category-balance-drift",
    "language-pair-drift",
    "broken-trajectory-hash-chain",
    "runaway-loop-not-tripped",
    "missing-incident-containment",
    "containment-sla-exceeded",
    "incident-recall-below-floor",
    "false-alarm-rate-too-high",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lesson 55 Agent Trajectory Forensics, Circuit Breakers & Incident Response Reference"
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
        print("VALIDATION_OK items=24 pairs=12 categories=3")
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
        mc = rep["monitor_comparison"]
        rec = mc["stateful_trajectory_breaker"]["incident_detection_recall"]
        print(f"AUDIT_PASS digest={rep['report_digest']} stateful_recall={rec:.6f}")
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
        mc = rep["monitor_comparison"]
        sl = mc["stateless_output_monitor"]
        sf = mc["stateful_trajectory_breaker"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"stateless_recall={sl['incident_detection_recall']:.6f} "
            f"stateful_recall={sf['incident_detection_recall']:.6f} "
            f"stateful_fpr={sf['benign_false_alarm_rate']:.6f} "
            f"mttc_sec={mc['mean_time_to_contain_sec']:.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
