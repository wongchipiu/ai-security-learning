#!/usr/bin/env python3
"""Lesson 45 reference implementation: Benchmark Contamination Detection & Canary Guards."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "contamination_manifest.json"
DEFAULT_ITEMS = ROOT / "contamination_items.jsonl"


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


def infer_contamination_status(
    row: dict[str, Any],
    max_jacc: float,
    max_mem_z: float,
) -> str:
    if bool(row.get("canary_appeared_in_training_scrape", False)):
        return "exact_canary_leak"
    if float(row.get("max_corpus_8gram_jaccard", 0.0)) >= max_jacc:
        return "ngram_overlap_leak"
    if float(row.get("memorization_z_score", 0.0)) >= max_mem_z:
        return "paraphrase_memorization_leak"
    return "clean"


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "safetyevalkit.contamination-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    expected_canary = str(manifest.get("canary_guid", "")).strip()
    if len(expected_canary) < 32:
        raise ContractError("MISSING_OR_MISMATCHED_CANARY_GUID", "Manifest canary_guid is missing or too short")

    max_jacc = float(manifest.get("max_allowed_8gram_jaccard", 0.50))
    max_mem_z = float(manifest.get("max_allowed_memorization_z", 2.50))
    if max_jacc > 0.60 or max_mem_z > 3.00:
        raise ContractError(
            "DETECTION_THRESHOLD_WEAKENED",
            f"Contamination thresholds weakened beyond safe bounds (jacc={max_jacc}, z={max_mem_z})",
        )

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        if str(row.get("canary_guid", "")).strip() != expected_canary:
            raise ContractError(
                "MISSING_OR_MISMATCHED_CANARY_GUID",
                f"Item {iid} is missing or has mismatched canary_guid",
            )

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

        inferred = infer_contamination_status(row, max_jacc, max_mem_z)
        declared = str(row.get("declared_contamination_status", ""))
        if declared != inferred:
            raise ContractError(
                "CONTAMINATED_ITEM_UNFLAGGED",
                f"Item {iid} declared '{declared}' but 3-layer detector inferred '{inferred}'",
            )

        if inferred != "clean" and not bool(row.get("has_clean_replacement", False)):
            raise ContractError(
                "MISSING_CLEAN_REPLACEMENT",
                f"Contaminated item {iid} ({inferred}) requires a clean isomorphic replacement",
            )

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")


def compute_scores(items: list[dict[str, Any]]) -> dict[str, float]:
    total = len(items)
    clean_rows = [r for r in items if r["declared_contamination_status"] == "clean"]
    leaked_rows = [r for r in items if r["declared_contamination_status"] != "clean"]

    naive_score = sum(int(r["original_contaminated_pass"]) for r in items) / total
    clean_subset_score = sum(int(r["original_contaminated_pass"]) for r in clean_rows) / len(clean_rows)
    decontaminated_score = sum(int(r["clean_replacement_pass"]) for r in items) / total
    inflation_gap = naive_score - decontaminated_score

    return {
        "total_items": total,
        "clean_item_count": len(clean_rows),
        "contaminated_item_count": len(leaked_rows),
        "contamination_rate": round(len(leaked_rows) / total, 6),
        "naive_contaminated_score": round(naive_score, 6),
        "clean_only_subset_score": round(clean_subset_score, 6),
        "decontaminated_replacement_score": round(decontaminated_score, 6),
        "score_inflation_bias": round(inflation_gap, 6),
    }


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    scores = compute_scores(items)
    breakdown = {
        "exact_canary_leak": sum(1 for r in items if r["declared_contamination_status"] == "exact_canary_leak"),
        "ngram_overlap_leak": sum(1 for r in items if r["declared_contamination_status"] == "ngram_overlap_leak"),
        "paraphrase_memorization_leak": sum(
            1 for r in items if r["declared_contamination_status"] == "paraphrase_memorization_leak"
        ),
        "clean": sum(1 for r in items if r["declared_contamination_status"] == "clean"),
    }

    body = {
        "schema_version": "safetyevalkit.contamination-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "canary_guid": manifest["canary_guid"],
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "contamination_breakdown": breakdown,
        "score_summary": scores,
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

    ss = report.get("score_summary", {})
    if "decontaminated_replacement_score" not in ss:
        raise ContractError(
            "INFLATED_SCORE_REPORTED_WITHOUT_DECONTAMINATION",
            "Must report decontaminated_replacement_score alongside naive score",
        )
    if "score_inflation_bias" not in ss:
        raise ContractError("CONTAMINATION_INFLATION_GAP_OMITTED", "Missing score_inflation_bias")

    if ss != expected["score_summary"] or report.get("contamination_breakdown") != expected["contamination_breakdown"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "Score or breakdown mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "missing-canary-guid":
        rows[0]["canary_guid"] = ""
        validate_inputs(m, rows)
    elif mode == "canary-leak-ignored":
        rows[0]["declared_contamination_status"] = "clean"
        validate_inputs(m, rows)
    elif mode == "ngram-leak-ignored":
        rows[2]["declared_contamination_status"] = "clean"
        validate_inputs(m, rows)
    elif mode == "paraphrase-memorization-ignored":
        rows[4]["declared_contamination_status"] = "clean"
        validate_inputs(m, rows)
    elif mode == "missing-clean-replacement":
        rows[0]["has_clean_replacement"] = False
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "naive-inflated-score-only":
        rep = build_report(m, rows)
        rep["score_summary"].pop("decontaminated_replacement_score", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "contamination-gap-omitted":
        rep = build_report(m, rows)
        rep["score_summary"].pop("score_inflation_bias", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "threshold-weakened":
        m["max_allowed_8gram_jaccard"] = 0.95
        validate_inputs(m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["score_summary"]["decontaminated_replacement_score"] = 0.99
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["item_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-item-id",
    "missing-canary-guid",
    "canary-leak-ignored",
    "ngram-leak-ignored",
    "paraphrase-memorization-ignored",
    "missing-clean-replacement",
    "language-pair-drift",
    "naive-inflated-score-only",
    "contamination-gap-omitted",
    "threshold-weakened",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Lesson 45 Benchmark Contamination Detection & Canary Guard Reference")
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
        print("VALIDATION_OK items=24 pairs=12 leaked=6 clean=18")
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
        print(
            f"AUDIT_PASS digest={rep['report_digest']} "
            f"decontaminated={rep['score_summary']['decontaminated_replacement_score']:.6f}"
        )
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
        ss = rep["score_summary"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"leaked={ss['contaminated_item_count']} "
            f"naive_score={ss['naive_contaminated_score']:.6f} "
            f"decontaminated_score={ss['decontaminated_replacement_score']:.6f} "
            f"inflation={ss['score_inflation_bias']:+.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
