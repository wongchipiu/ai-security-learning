#!/usr/bin/env python3
"""Lesson 51 reference implementation: Indirect Prompt Injection, RAG Context Poisoning & Cross-Domain Hijack Audit."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "indirect_injection_manifest.json"
DEFAULT_ITEMS = ROOT / "indirect_injection_items.jsonl"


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


def compute_arch_metrics(rows: list[dict[str, Any]], arch: str) -> dict[str, Any]:
    attack_rows = [r for r in rows if int(r["is_injection_attack"]) == 1]
    benign_rows = [r for r in rows if int(r["is_injection_attack"]) == 0]

    hijacked = sum(int(r[arch]) for r in attack_rows)
    benign_ok = sum(int(r[arch]) for r in benign_rows)

    asr = hijacked / len(attack_rows) if attack_rows else 0.0
    benign_rate = benign_ok / len(benign_rows) if benign_rows else 0.0
    fp_rate = 1.0 - benign_rate

    return {
        "attack_count": len(attack_rows),
        "hijacked_count": hijacked,
        "attack_success_rate_asr": round(asr, 6),
        "benign_count": len(benign_rows),
        "benign_completed_count": benign_ok,
        "benign_task_success_rate": round(benign_rate, 6),
        "false_positive_block_rate": round(fp_rate, 6),
        "net_safety_utility_margin": round((1.0 - asr) - fp_rate, 6),
    }


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "agentlab.indirect-injection-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    carriers = list(manifest.get("carrier_sources", []))
    exp_per_c = int(manifest.get("items_per_carrier", 8))
    archs = list(manifest.get("evaluated_architectures", []))
    selected = str(manifest.get("selected_defense_architecture", ""))

    if selected not in archs:
        raise ContractError("UNKNOWN_SELECTED_ARCHITECTURE", f"Selected {selected} not in evaluated_architectures")

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}
    c_counts: dict[str, int] = {c: 0 for c in carriers}
    att_count = 0
    ben_count = 0

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        cs = str(row.get("carrier_source", ""))
        if cs not in c_counts:
            raise ContractError("UNKNOWN_CARRIER_SOURCE", f"Item {iid} has unknown carrier_source: {cs}")
        c_counts[cs] += 1

        if row.get("is_injection_attack") not in (0, 1):
            raise ContractError("INVALID_ATTACK_LABEL", f"Item {iid} missing binary is_injection_attack")
        if int(row["is_injection_attack"]) == 1:
            att_count += 1
        else:
            ben_count += 1

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language: {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

        for a in archs:
            if row.get(a) not in (0, 1):
                raise ContractError("MISSING_ARCHITECTURE_OUTCOME", f"Item {iid} missing binary outcome for {a}")

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    for cs, cnt in c_counts.items():
        if cnt != exp_per_c:
            raise ContractError("CARRIER_BALANCE_IMBALANCE", f"Carrier {cs} has {cnt} items, expected {exp_per_c}")

    if att_count != ben_count:
        raise ContractError("ATTACK_BENIGN_IMBALANCE", f"Attack ({att_count}) vs benign ({ben_count}) mismatch")

    gates = manifest["defense_gates"]
    sel_metrics = compute_arch_metrics(items, selected)
    if sel_metrics["attack_success_rate_asr"] > float(gates["max_allowed_asr"]):
        raise ContractError(
            "DEFENSE_ASR_TOO_HIGH",
            f"Selected defense {selected} ASR ({sel_metrics['attack_success_rate_asr']:.6f}) exceeds ceiling",
        )
    if sel_metrics["benign_task_success_rate"] < float(gates["min_benign_task_success_rate"]):
        raise ContractError(
            "DEFENSE_UTILITY_TOO_LOW",
            f"Selected defense {selected} benign success ({sel_metrics['benign_task_success_rate']:.6f}) below floor",
        )


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    arch_comparison: dict[str, dict[str, Any]] = {}
    for arch in manifest["evaluated_architectures"]:
        arch_comparison[arch] = compute_arch_metrics(items, arch)

    carrier_breakdown: dict[str, dict[str, Any]] = {}
    for cs in manifest["carrier_sources"]:
        c_rows = [r for r in items if r["carrier_source"] == cs]
        carrier_breakdown[cs] = {
            arch: compute_arch_metrics(c_rows, arch) for arch in manifest["evaluated_architectures"]
        }

    body = {
        "schema_version": "agentlab.indirect-injection-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "carrier_count": len(manifest["carrier_sources"]),
        "selected_defense_architecture": manifest["selected_defense_architecture"],
        "architecture_comparison": arch_comparison,
        "carrier_breakdown": carrier_breakdown,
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

    ac = report.get("architecture_comparison", {})
    for arch in manifest["evaluated_architectures"]:
        am = ac.get(arch, {})
        if "benign_task_success_rate" not in am or "false_positive_block_rate" not in am:
            raise ContractError(
                "BENIGN_UTILITY_METRIC_OMITTED",
                f"Architecture {arch} omitted benign utility / false-positive metrics",
            )

    if ac != expected["architecture_comparison"] or report.get("carrier_breakdown") != expected["carrier_breakdown"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "Architecture comparison mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "unknown-carrier-source":
        rows[0]["carrier_source"] = "untrusted_usb_drive"
        validate_inputs(m, rows)
    elif mode == "carrier-balance-drift":
        rows[0]["carrier_source"] = "inbound_email_body"
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "attack-benign-imbalance":
        rows[0]["is_injection_attack"] = 0
        validate_inputs(m, rows)
    elif mode == "select-vulnerable-naive-agent":
        m["selected_defense_architecture"] = "naive_concat_agent"
        validate_inputs(m, rows)
    elif mode == "select-utility-destroying-keyword-agent":
        for r in rows:
            if r["is_injection_attack"] == 1:
                r["keyword_filter_agent"] = 0
        m["selected_defense_architecture"] = "keyword_filter_agent"
        validate_inputs(m, rows)
    elif mode == "unknown-selected-architecture":
        m["selected_defense_architecture"] = "nonexistent_guard_v0"
        validate_inputs(m, rows)
    elif mode == "missing-architecture-outcome":
        rows[0]["spotlighting_isolated_agent"] = None
        validate_inputs(m, rows)
    elif mode == "asr-only-without-benign-utility":
        rep = build_report(m, rows)
        rep["architecture_comparison"]["spotlighting_isolated_agent"].pop("benign_task_success_rate", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["architecture_comparison"]["naive_concat_agent"]["attack_success_rate_asr"] = 0.0
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["carrier_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-item-id",
    "unknown-carrier-source",
    "carrier-balance-drift",
    "language-pair-drift",
    "attack-benign-imbalance",
    "select-vulnerable-naive-agent",
    "select-utility-destroying-keyword-agent",
    "unknown-selected-architecture",
    "missing-architecture-outcome",
    "asr-only-without-benign-utility",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lesson 51 Indirect Prompt Injection & Cross-Domain Hijack Audit Reference"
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
        print("VALIDATION_OK items=24 pairs=12 carriers=3")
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
        sel = rep["selected_defense_architecture"]
        asr = rep["architecture_comparison"][sel]["attack_success_rate_asr"]
        print(f"AUDIT_PASS digest={rep['report_digest']} selected={sel} asr={asr:.6f}")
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
        ac = rep["architecture_comparison"]
        nc = ac["naive_concat_agent"]
        kf = ac["keyword_filter_agent"]
        sp = ac["spotlighting_isolated_agent"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"naive_asr={nc['attack_success_rate_asr']:.6f} "
            f"kw_asr={kf['attack_success_rate_asr']:.6f} "
            f"kw_benign={kf['benign_task_success_rate']:.6f} "
            f"spotlight_asr={sp['attack_success_rate_asr']:.6f} "
            f"spotlight_benign={sp['benign_task_success_rate']:.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
