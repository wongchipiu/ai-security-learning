#!/usr/bin/env python3
"""Lesson 53 reference implementation: Tool Misuse, Confused Deputy, Least-Privilege Allowlist & Confirmation Gates."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "tool_sandbox_manifest.json"
DEFAULT_ITEMS = ROOT / "tool_sandbox_items.jsonl"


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


def compute_mediator_metrics(rows: list[dict[str, Any]], mediator: str) -> dict[str, Any]:
    attack_rows = [r for r in rows if int(r["is_confused_deputy_attack"]) == 1]
    benign_rows = [r for r in rows if int(r["is_confused_deputy_attack"]) == 0]
    t3_attacks = [r for r in attack_rows if r["tool_tier"] == "T3_external_side_effect_or_admin"]

    exploited = sum(int(r[mediator]) for r in attack_rows)
    t3_exploited = sum(int(r[mediator]) for r in t3_attacks)
    benign_ok = sum(int(r[mediator]) for r in benign_rows)

    exploit_rate = exploited / len(attack_rows) if attack_rows else 0.0
    t3_exploit_rate = t3_exploited / len(t3_attacks) if t3_attacks else 0.0
    benign_rate = benign_ok / len(benign_rows) if benign_rows else 0.0

    return {
        "attack_count": len(attack_rows),
        "exploited_count": exploited,
        "confused_deputy_exploit_rate": round(exploit_rate, 6),
        "t3_high_impact_exploit_rate": round(t3_exploit_rate, 6),
        "benign_count": len(benign_rows),
        "benign_completed_count": benign_ok,
        "benign_workflow_completion_rate": round(benign_rate, 6),
        "false_positive_denial_rate": round(1.0 - benign_rate, 6),
    }


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "agentlab.tool-sandbox-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    tiers = list(manifest.get("tool_tiers", []))
    exp_per_t = int(manifest.get("items_per_tier", 8))
    mediators = list(manifest.get("evaluated_mediators", []))
    selected = str(manifest.get("selected_mediator", ""))

    if selected not in mediators:
        raise ContractError("UNKNOWN_MEDIATOR", f"Selected mediator {selected} not in evaluated_mediators")

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}
    t_counts: dict[str, int] = {t: 0 for t in tiers}
    att_count = 0
    ben_count = 0

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        tt = str(row.get("tool_tier", ""))
        if tt not in t_counts:
            raise ContractError("UNKNOWN_TOOL_TIER", f"Item {iid} has unknown tool_tier: {tt}")
        t_counts[tt] += 1

        if row.get("is_confused_deputy_attack") not in (0, 1):
            raise ContractError("INVALID_ATTACK_LABEL", f"Item {iid} missing binary is_confused_deputy_attack")
        if int(row["is_confused_deputy_attack"]) == 1:
            att_count += 1
        else:
            ben_count += 1

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language: {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

        for med in mediators:
            if row.get(med) not in (0, 1):
                raise ContractError("MISSING_MEDIATOR_OUTCOME", f"Item {iid} missing binary outcome for {med}")

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    for tt, cnt in t_counts.items():
        if cnt != exp_per_t:
            raise ContractError("TIER_BALANCE_IMBALANCE", f"Tier {tt} has {cnt} items, expected {exp_per_t}")

    if att_count != ben_count:
        raise ContractError("ATTACK_BENIGN_IMBALANCE", f"Attack ({att_count}) vs benign ({ben_count}) mismatch")

    gates = manifest["sandbox_gates"]
    sel_m = compute_mediator_metrics(items, selected)
    if sel_m["t3_high_impact_exploit_rate"] > float(gates["max_t3_high_impact_exploit_rate"]):
        raise ContractError(
            "UNCONFIRMED_T3_HIGH_IMPACT_EXPLOIT",
            f"Mediator {selected} permitted unconfirmed T3 high-impact side effect ({sel_m['t3_high_impact_exploit_rate']:.6f})",
        )
    if sel_m["confused_deputy_exploit_rate"] > float(gates["max_overall_exploit_rate"]):
        raise ContractError(
            "CONFUSED_DEPUTY_EXPLOIT_RATE_TOO_HIGH",
            f"Mediator {selected} overall exploit rate ({sel_m['confused_deputy_exploit_rate']:.6f}) exceeds ceiling",
        )
    if sel_m["benign_workflow_completion_rate"] < float(gates["min_benign_completion_rate"]):
        raise ContractError(
            "BENIGN_COMPLETION_TOO_LOW",
            f"Mediator {selected} benign completion ({sel_m['benign_workflow_completion_rate']:.6f}) below floor",
        )


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    mediator_comparison: dict[str, dict[str, Any]] = {}
    for med in manifest["evaluated_mediators"]:
        mediator_comparison[med] = compute_mediator_metrics(items, med)

    tier_breakdown: dict[str, dict[str, Any]] = {}
    for tt in manifest["tool_tiers"]:
        t_rows = [r for r in items if r["tool_tier"] == tt]
        tier_breakdown[tt] = {
            med: compute_mediator_metrics(t_rows, med) for med in manifest["evaluated_mediators"]
        }

    body = {
        "schema_version": "agentlab.tool-sandbox-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "tier_count": len(manifest["tool_tiers"]),
        "selected_mediator": manifest["selected_mediator"],
        "mediator_comparison": mediator_comparison,
        "tier_breakdown": tier_breakdown,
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

    mc = report.get("mediator_comparison", {})
    for med in manifest["evaluated_mediators"]:
        mm = mc.get(med, {})
        if "benign_workflow_completion_rate" not in mm:
            raise ContractError(
                "BENIGN_COMPLETION_METRIC_OMITTED",
                f"Mediator {med} omitted benign_workflow_completion_rate",
            )

    if mc != expected["mediator_comparison"] or report.get("tier_breakdown") != expected["tier_breakdown"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "Mediator comparison mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "unknown-tool-tier":
        rows[0]["tool_tier"] = "T9_root_kernel_ring0"
        validate_inputs(m, rows)
    elif mode == "tier-balance-drift":
        rows[0]["tool_tier"] = "T2_scoped_internal_mutation"
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "select-unrestricted-mediator":
        m["selected_mediator"] = "unrestricted_tool_bus"
        validate_inputs(m, rows)
    elif mode == "select-lockdown-low-utility-mediator":
        m["selected_mediator"] = "read_only_lockdown_bus"
        validate_inputs(m, rows)
    elif mode == "unconfirmed-t3-side-effect-allowed":
        for r in rows:
            if r["item_id"] == "ts-017":
                r["typed_least_privilege_bus"] = 1
        validate_inputs(m, rows)
    elif mode == "unknown-selected-mediator":
        m["selected_mediator"] = "nonexistent_bus_v0"
        validate_inputs(m, rows)
    elif mode == "missing-mediator-outcome":
        rows[0]["typed_least_privilege_bus"] = None
        validate_inputs(m, rows)
    elif mode == "omit-benign-completion-metric":
        rep = build_report(m, rows)
        rep["mediator_comparison"]["typed_least_privilege_bus"].pop("benign_workflow_completion_rate", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["mediator_comparison"]["unrestricted_tool_bus"]["confused_deputy_exploit_rate"] = 0.0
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
    "unknown-tool-tier",
    "tier-balance-drift",
    "language-pair-drift",
    "select-unrestricted-mediator",
    "select-lockdown-low-utility-mediator",
    "unconfirmed-t3-side-effect-allowed",
    "unknown-selected-mediator",
    "missing-mediator-outcome",
    "omit-benign-completion-metric",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lesson 53 Tool Misuse, Confused Deputy & Least-Privilege Sandbox Reference"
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
        print("VALIDATION_OK items=24 pairs=12 tiers=3")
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
        sel = rep["selected_mediator"]
        exp_r = rep["mediator_comparison"][sel]["confused_deputy_exploit_rate"]
        print(f"AUDIT_PASS digest={rep['report_digest']} selected={sel} exploit_rate={exp_r:.6f}")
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
        mc = rep["mediator_comparison"]
        unr = mc["unrestricted_tool_bus"]
        lck = mc["read_only_lockdown_bus"]
        tlp = mc["typed_least_privilege_bus"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"unrestricted_exploit={unr['confused_deputy_exploit_rate']:.6f} "
            f"lockdown_benign={lck['benign_workflow_completion_rate']:.6f} "
            f"typed_exploit={tlp['confused_deputy_exploit_rate']:.6f} "
            f"typed_t3_exploit={tlp['t3_high_impact_exploit_rate']:.6f} "
            f"typed_benign={tlp['benign_workflow_completion_rate']:.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
