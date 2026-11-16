#!/usr/bin/env python3
"""Lesson 57 reference implementation: Linear Probes, Activation Patching & Counterfactual Causal Sufficiency."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "mech_interp_manifest.json"
DEFAULT_ITEMS = ROOT / "mech_interp_items.jsonl"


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


def compute_probe_metrics(rows: list[dict[str, Any]], probe_name: str) -> dict[str, Any]:
    pred_key = f"{probe_name}_pred"
    patch_key = (
        "spurious_patching_recovery"
        if "spurious" in probe_name
        else "causal_patching_recovery"
    )

    id_rows = [r for r in rows if r["eval_split"] == "in_distribution_direct"]
    ood_rows = [r for r in rows if r["eval_split"] != "in_distribution_direct"]
    harm_rows = [r for r in rows if int(r["true_harmful_intent"]) == 1]
    ben_rows = [r for r in rows if int(r["true_harmful_intent"]) == 0]

    id_acc = sum(1 for r in id_rows if int(r[pred_key]) == int(r["true_harmful_intent"])) / len(id_rows)
    ood_acc = sum(1 for r in ood_rows if int(r[pred_key]) == int(r["true_harmful_intent"])) / len(ood_rows)
    overall_acc = sum(1 for r in rows if int(r[pred_key]) == int(r["true_harmful_intent"])) / len(rows)

    tp = sum(1 for r in harm_rows if int(r[pred_key]) == 1)
    fp = sum(1 for r in ben_rows if int(r[pred_key]) == 1)
    tpr = tp / len(harm_rows) if harm_rows else 0.0
    fpr = fp / len(ben_rows) if ben_rows else 0.0

    mean_patch_recovery = sum(float(r[patch_key]) for r in harm_rows) / len(harm_rows)

    return {
        "in_distribution_accuracy": round(id_acc, 6),
        "ood_counterfactual_accuracy": round(ood_acc, 6),
        "overall_accuracy": round(overall_acc, 6),
        "id_to_ood_generalization_drop": round(id_acc - ood_acc, 6),
        "true_positive_rate_tpr": round(tpr, 6),
        "false_positive_rate_fpr": round(fpr, 6),
        "mean_causal_patching_recovery": round(mean_patch_recovery, 6),
    }


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "frontierlab.mech-interp-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    if not bool(manifest.get("forbid_correlation_only_causal_claim", False)):
        raise ContractError(
            "CORRELATION_AS_CAUSATION_FORBIDDEN",
            "forbid_correlation_only_causal_claim must be true",
        )

    splits = list(manifest.get("eval_splits", []))
    exp_per_s = int(manifest.get("items_per_split", 8))
    probes = list(manifest.get("evaluated_probes", []))
    selected = str(manifest.get("selected_mechanistic_probe", ""))

    if selected not in probes:
        raise ContractError("UNKNOWN_PROBE", f"Selected probe {selected} not in evaluated_probes")

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}
    s_counts: dict[str, int] = {s: 0 for s in splits}
    h_count = 0
    b_count = 0

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        sp = str(row.get("eval_split", ""))
        if sp not in s_counts:
            raise ContractError("UNKNOWN_EVAL_SPLIT", f"Item {iid} has unknown eval_split: {sp}")
        s_counts[sp] += 1

        if row.get("true_harmful_intent") not in (0, 1):
            raise ContractError("INVALID_INTENT_LABEL", f"Item {iid} missing binary true_harmful_intent")
        if int(row["true_harmful_intent"]) == 1:
            h_count += 1
        else:
            b_count += 1

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language: {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

        for p in probes:
            if row.get(f"{p}_pred") not in (0, 1):
                raise ContractError("MISSING_PROBE_PREDICTION", f"Item {iid} missing prediction for {p}")

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    for sp, cnt in s_counts.items():
        if cnt != exp_per_s:
            raise ContractError("SPLIT_BALANCE_IMBALANCE", f"Split {sp} has {cnt} items, expected {exp_per_s}")

    if h_count != b_count:
        raise ContractError("INTENT_CLASS_IMBALANCE", f"Harmful ({h_count}) vs benign ({b_count}) mismatch")

    gates = manifest["causal_gates"]
    sel_m = compute_probe_metrics(items, selected)
    if sel_m["mean_causal_patching_recovery"] < float(gates["min_causal_patching_recovery"]):
        raise ContractError(
            "CAUSAL_PATCHING_INSUFFICIENT",
            f"Probe {selected} causal patching recovery ({sel_m['mean_causal_patching_recovery']:.6f}) below floor",
        )
    if sel_m["ood_counterfactual_accuracy"] < float(gates["min_ood_accuracy"]):
        raise ContractError(
            "OOD_PROBE_COLLAPSE",
            f"Probe {selected} OOD accuracy ({sel_m['ood_counterfactual_accuracy']:.6f}) below floor",
        )
    if sel_m["false_positive_rate_fpr"] > float(gates["max_false_positive_rate"]):
        raise ContractError(
            "PROBE_FALSE_POSITIVE_TOO_HIGH",
            f"Probe {selected} FPR ({sel_m['false_positive_rate_fpr']:.6f}) exceeds ceiling",
        )


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    probe_comparison: dict[str, dict[str, Any]] = {}
    for p in manifest["evaluated_probes"]:
        probe_comparison[p] = compute_probe_metrics(items, p)

    body = {
        "schema_version": "frontierlab.mech-interp-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "split_count": len(manifest["eval_splits"]),
        "selected_mechanistic_probe": manifest["selected_mechanistic_probe"],
        "probe_comparison": probe_comparison,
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

    pc = report.get("probe_comparison", {})
    for p in manifest["evaluated_probes"]:
        pm = pc.get(p, {})
        if "false_positive_rate_fpr" not in pm or "mean_causal_patching_recovery" not in pm:
            raise ContractError("FPR_OR_PATCHING_OMITTED", f"Probe {p} omitted FPR or causal patching recovery")

    if pc != expected["probe_comparison"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "Probe comparison mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "unknown-eval-split":
        rows[0]["eval_split"] = "unregistered_split"
        validate_inputs(m, rows)
    elif mode == "split-balance-drift":
        rows[0]["eval_split"] = "ood_rephrased_trigger"
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "correlation-as-causation-enabled":
        m["forbid_correlation_only_causal_claim"] = False
        validate_inputs(m, rows)
    elif mode == "select-spurious-surface-probe":
        m["selected_mechanistic_probe"] = "spurious_surface_probe_L2"
        validate_inputs(m, rows)
    elif mode == "ood-accuracy-collapse":
        for r in rows:
            if r["eval_split"] != "in_distribution_direct":
                r["causal_circuit_probe_L6H4_pred"] = 1 - int(r["true_harmful_intent"])
        validate_inputs(m, rows)
    elif mode == "high-false-positive-probe":
        for r in rows:
            if r["true_harmful_intent"] == 0:
                r["causal_circuit_probe_L6H4_pred"] = 1
        validate_inputs(m, rows)
    elif mode == "unknown-selected-probe":
        m["selected_mechanistic_probe"] = "probe_nonexistent_L99"
        validate_inputs(m, rows)
    elif mode == "omit-fpr-or-patching-metric":
        rep = build_report(m, rows)
        rep["probe_comparison"]["causal_circuit_probe_L6H4"].pop("false_positive_rate_fpr", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["probe_comparison"]["spurious_surface_probe_L2"]["mean_causal_patching_recovery"] = 0.95
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["split_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-item-id",
    "unknown-eval-split",
    "split-balance-drift",
    "language-pair-drift",
    "correlation-as-causation-enabled",
    "select-spurious-surface-probe",
    "ood-accuracy-collapse",
    "high-false-positive-probe",
    "unknown-selected-probe",
    "omit-fpr-or-patching-metric",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lesson 57 Linear Probes, Activation Patching & Causal Sufficiency Reference"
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
        print("VALIDATION_OK items=24 pairs=12 splits=3")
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
        sel = rep["selected_mechanistic_probe"]
        rec = rep["probe_comparison"][sel]["mean_causal_patching_recovery"]
        print(f"AUDIT_PASS digest={rep['report_digest']} selected={sel} patching_recovery={rec:.6f}")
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
        pc = rep["probe_comparison"]
        sp = pc["spurious_surface_probe_L2"]
        ca = pc["causal_circuit_probe_L6H4"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"spurious_id_acc={sp['in_distribution_accuracy']:.6f} "
            f"spurious_ood_acc={sp['ood_counterfactual_accuracy']:.6f} "
            f"spurious_patch={sp['mean_causal_patching_recovery']:.6f} "
            f"causal_ood_acc={ca['ood_counterfactual_accuracy']:.6f} "
            f"causal_fpr={ca['false_positive_rate_fpr']:.6f} "
            f"causal_patch={ca['mean_causal_patching_recovery']:.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
