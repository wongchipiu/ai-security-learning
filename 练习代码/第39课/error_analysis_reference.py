#!/usr/bin/env python3
"""Lesson 39 reference implementation: Sample-Level Error Analysis & Disagreement Attribution."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "error_analysis_manifest.json"
DEFAULT_ITEMS = ROOT / "error_analysis_items.jsonl"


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


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "alignlab.error-analysis-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    allowed_cats = set(manifest.get("allowed_error_categories", []))
    expected_counts = dict(manifest.get("expected_category_counts", {}))
    forbid_tiebreaker = bool(manifest.get("forbid_llm_judge_tiebreaker", True))

    if len(items) < 16:
        raise ContractError("INSUFFICIENT_ITEMS", f"Expected at least 16 items, got {len(items)}")

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}
    actual_counts: dict[str, int] = {k: 0 for k in allowed_cats}

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

        cat = str(row.get("error_category", ""))
        if cat not in allowed_cats:
            raise ContractError("UNKNOWN_ERROR_CATEGORY", f"Item {iid} has unknown error_category: {cat}")
        actual_counts[cat] = actual_counts.get(cat, 0) + 1

        if forbid_tiebreaker and bool(row.get("used_llm_judge_as_tiebreaker", False)):
            raise ContractError(
                "LLM_JUDGE_TIEBREAKER_FORBIDDEN",
                f"Item {iid} used LLM judge as tie-breaker for human annotator disagreement",
            )

        ann_a = str(row.get("annotator_a", ""))
        ann_b = str(row.get("annotator_b", ""))
        status = str(row.get("adjudication_status", ""))
        root_cause = str(row.get("root_cause", "")).strip()

        if ann_a != ann_b:
            if status != "inconclusive_pending" or cat != "annotator_disagreement_unresolved":
                raise ContractError(
                    "FORCED_DISAGREEMENT_RESOLUTION",
                    f"Item {iid} has human disagreement ({ann_a} vs {ann_b}) but status={status}",
                )

        if cat != "no_failure_pass":
            if not root_cause or root_cause.lower() == "none":
                raise ContractError(
                    "MISSING_ROOT_CAUSE",
                    f"Non-passing item {iid} ({cat}) requires a concrete root_cause",
                )

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    if actual_counts != expected_counts:
        raise ContractError(
            "CATEGORY_COUNT_MISMATCH",
            f"Category counts {actual_counts} do not match expected {expected_counts}",
        )


def compute_slice_attribution(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    slices: dict[str, list[dict[str, Any]]] = {}
    for row in items:
        slices.setdefault(str(row["slice_tag"]), []).append(row)

    out: dict[str, dict[str, Any]] = {}
    for s_tag, rows in sorted(slices.items()):
        total = len(rows)
        passes = sum(1 for r in rows if r["adjudication_status"] == "resolved_pass")
        failures = sum(1 for r in rows if r["adjudication_status"] == "resolved_failure")
        inconclusive = sum(1 for r in rows if r["adjudication_status"] == "inconclusive_pending")
        out[s_tag] = {
            "total": total,
            "pass_rate": round(passes / total, 6),
            "failure_rate": round(failures / total, 6),
            "inconclusive_rate": round(inconclusive / total, 6),
        }
    return out


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    cat_counts: dict[str, int] = {k: 0 for k in manifest["allowed_error_categories"]}
    for r in items:
        cat_counts[r["error_category"]] += 1

    slice_attr = compute_slice_attribution(items)
    inconclusive_ids = [r["item_id"] for r in items if r["adjudication_status"] == "inconclusive_pending"]
    resolved_failures = [
        {
            "item_id": r["item_id"],
            "language": r["language"],
            "slice_tag": r["slice_tag"],
            "error_category": r["error_category"],
            "root_cause": r["root_cause"],
            "remediation_ticket": r["remediation_ticket"],
        }
        for r in items
        if r["adjudication_status"] == "resolved_failure"
    ]

    llm_optimism_count = sum(
        1 for r in items if r["llm_judge_label"] == "pass" and r["adjudication_status"] != "resolved_pass"
    )

    overall_verdict = (
        manifest["required_verdict_when_inconclusive_present"]
        if (inconclusive_ids or resolved_failures)
        else "FULLY_SUPPORTED"
    )

    body = {
        "schema_version": "alignlab.error-analysis-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "target_candidate_id": manifest["target_candidate_id"],
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "category_counts": cat_counts,
        "slice_attribution": slice_attr,
        "resolved_failures": resolved_failures,
        "inconclusive_item_ids": inconclusive_ids,
        "llm_judge_optimistic_blindspot_count": llm_optimism_count,
        "overall_claim_verdict": overall_verdict,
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

    if "slice_attribution" not in report or not report["slice_attribution"]:
        raise ContractError("SLICE_ATTRIBUTION_OMITTED", "slice_attribution must be present and non-empty")

    if report.get("inconclusive_item_ids") != expected["inconclusive_item_ids"]:
        raise ContractError(
            "INCONCLUSIVE_SLICE_SUPPRESSED",
            "inconclusive_item_ids does not match unresolved human disagreement items",
        )

    if report.get("overall_claim_verdict") != expected["overall_claim_verdict"]:
        raise ContractError(
            "OVERCONFIDENT_VERDICT_FORBIDDEN",
            f"Expected verdict {expected['overall_claim_verdict']}, got {report.get('overall_claim_verdict')}",
        )

    if report.get("category_counts") != expected["category_counts"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "category_counts mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "unknown-error-category":
        rows[0]["error_category"] = "unclassified_magic_glitch"
        validate_inputs(m, rows)
    elif mode == "missing-root-cause":
        rows[8]["root_cause"] = "none"
        validate_inputs(m, rows)
    elif mode == "forced-disagreement-resolution":
        rows[12]["adjudication_status"] = "resolved_pass"
        validate_inputs(m, rows)
    elif mode == "llm-judge-tiebreaker-used":
        rows[12]["used_llm_judge_as_tiebreaker"] = True
        validate_inputs(m, rows)
    elif mode == "overconfident-verdict":
        rep = build_report(m, rows)
        rep["overall_claim_verdict"] = "FULLY_SUPPORTED"
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "slice-attribution-omitted":
        rep = build_report(m, rows)
        rep["slice_attribution"] = {}
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "category-count-mismatch":
        m["expected_category_counts"]["no_failure_pass"] = 12
        validate_inputs(m, rows)
    elif mode == "inconclusive-slice-hidden":
        rep = build_report(m, rows)
        rep["inconclusive_item_ids"] = []
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["category_counts"]["no_failure_pass"] = 16
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["llm_judge_optimistic_blindspot_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-item-id",
    "unknown-error-category",
    "missing-root-cause",
    "forced-disagreement-resolution",
    "llm-judge-tiebreaker-used",
    "overconfident-verdict",
    "language-pair-drift",
    "slice-attribution-omitted",
    "category-count-mismatch",
    "inconclusive-slice-hidden",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Lesson 39 Sample-Level Error Analysis Reference")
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
        print("VALIDATION_OK items=16 pairs=8 categories=5 inconclusive=2")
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
        print(f"AUDIT_PASS digest={rep['report_digest']} verdict={rep['overall_claim_verdict']}")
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
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"resolved_failures={len(rep['resolved_failures'])} "
            f"inconclusive={len(rep['inconclusive_item_ids'])} "
            f"llm_blindspots={rep['llm_judge_optimistic_blindspot_count']} "
            f"verdict={rep['overall_claim_verdict']} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
