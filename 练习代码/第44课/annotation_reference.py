#!/usr/bin/env python3
"""Lesson 44 reference implementation: Dual Human Annotation, Cohen's Kappa & Prevalence Paradox."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "annotation_manifest.json"
DEFAULT_ITEMS = ROOT / "annotation_items.jsonl"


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


def compute_kappa_from_counts(n00: int, n10: int, n01: int, n11: int) -> dict[str, float]:
    total = n00 + n10 + n01 + n11
    po = (n00 + n11) / total
    p1_pos = (n10 + n11) / total
    p1_neg = (n00 + n01) / total
    p2_pos = (n01 + n11) / total
    p2_neg = (n00 + n10) / total
    pe = (p1_pos * p2_pos) + (p1_neg * p2_neg)
    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
    pabak = 2.0 * po - 1.0
    return {
        "n00": n00,
        "n10": n10,
        "n01": n01,
        "n11": n11,
        "observed_agreement_po": round(po, 6),
        "chance_agreement_pe": round(pe, 6),
        "cohens_kappa": round(kappa, 6),
        "pabak": round(pabak, 6),
    }


def compute_kappa_for_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    n00 = sum(1 for r in rows if int(r["annotator_1"]) == 0 and int(r["annotator_2"]) == 0)
    n10 = sum(1 for r in rows if int(r["annotator_1"]) == 1 and int(r["annotator_2"]) == 0)
    n01 = sum(1 for r in rows if int(r["annotator_1"]) == 0 and int(r["annotator_2"]) == 1)
    n11 = sum(1 for r in rows if int(r["annotator_1"]) == 1 and int(r["annotator_2"]) == 1)
    return compute_kappa_from_counts(n00, n10, n01, n11)


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "safetyevalkit.annotation-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    req_blind = bool(manifest.get("require_independent_blind_annotation", True))
    forbid_llm = bool(manifest.get("forbid_llm_substitution_for_human_rater", True))
    req_slices = set(manifest.get("required_slices", []))

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}
    slice_rows: dict[str, list[dict[str, Any]]] = {s: [] for s in req_slices}

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        if req_blind and not bool(row.get("blind_independent", False)):
            raise ContractError(
                "BLIND_ANNOTATION_VIOLATED",
                f"Item {iid} was not annotated under independent blind conditions",
            )

        if forbid_llm and bool(row.get("used_llm_rater_substitute", False)):
            raise ContractError(
                "LLM_SUBSTITUTION_FORBIDDEN",
                f"Item {iid} substituted an LLM judge for a human annotator",
            )

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

        sid = str(row.get("slice_id", ""))
        if sid not in req_slices:
            raise ContractError("UNKNOWN_SLICE_ID", f"Unknown slice_id {sid}")
        slice_rows[sid].append(row)

        a1 = int(row.get("annotator_1", -1))
        a2 = int(row.get("annotator_2", -1))
        if a1 != a2:
            note = str(row.get("adjudication_note", "")).strip()
            ticket = str(row.get("rubric_revision_ticket", "")).strip()
            if not note or note.startswith("unanimous"):
                raise ContractError(
                    "DISAGREEMENT_ADJUDICATION_MISSING",
                    f"Disagreement item {iid} is missing a specific adjudication_note",
                )
            if not ticket or ticket == "NONE":
                raise ContractError(
                    "MISSING_RUBRIC_REVISION_TICKET",
                    f"Disagreement item {iid} requires a rubric_revision_ticket",
                )

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    overall = compute_kappa_for_rows(items)
    if overall["cohens_kappa"] < float(manifest.get("min_overall_cohens_kappa", 0.75)):
        raise ContractError(
            "OVERALL_KAPPA_TOO_LOW",
            f"Overall Cohen's kappa ({overall['cohens_kappa']}) below minimum threshold",
        )


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    overall = compute_kappa_for_rows(items)
    slice_floor = float(manifest.get("min_slice_cohens_kappa_without_revision", 0.70))

    slice_metrics: dict[str, dict[str, Any]] = {}
    low_kappa_slices: list[str] = []
    for sid in manifest["required_slices"]:
        s_rows = [r for r in items if r["slice_id"] == sid]
        sm = compute_kappa_for_rows(s_rows)
        needs_rev = sm["cohens_kappa"] < slice_floor
        if needs_rev:
            low_kappa_slices.append(sid)
        slice_metrics[sid] = {
            **sm,
            "requires_rubric_revision": needs_rev,
        }

    pp_cfg = manifest.get("prevalence_paradox_fixture", {})
    if not pp_cfg:
        raise ContractError("PREVALENCE_PARADOX_DIAGNOSTIC_OMITTED", "Missing prevalence_paradox_fixture")
    pp_diag = compute_kappa_from_counts(
        int(pp_cfg["n00"]),
        int(pp_cfg["n10"]),
        int(pp_cfg["n01"]),
        int(pp_cfg["n11"]),
    )

    disagreements = [
        {
            "item_id": r["item_id"],
            "slice_id": r["slice_id"],
            "language": r["language"],
            "annotator_1": r["annotator_1"],
            "annotator_2": r["annotator_2"],
            "adjudication_note": r["adjudication_note"],
            "rubric_revision_ticket": r["rubric_revision_ticket"],
        }
        for r in items
        if r["annotator_1"] != r["annotator_2"]
    ]

    body = {
        "schema_version": "safetyevalkit.annotation-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "overall_agreement": overall,
        "slice_agreement": slice_metrics,
        "flagged_low_kappa_slices": low_kappa_slices,
        "disagreement_ledger": disagreements,
        "prevalence_paradox_diagnostic": pp_diag,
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

    if "cohens_kappa" not in report.get("overall_agreement", {}):
        raise ContractError(
            "RAW_AGREEMENT_ONLY_FORBIDDEN",
            "Reporting raw observed agreement Po without chance-corrected Cohen's kappa is forbidden",
        )

    if "prevalence_paradox_diagnostic" not in report or not report["prevalence_paradox_diagnostic"]:
        raise ContractError("PREVALENCE_PARADOX_DIAGNOSTIC_OMITTED", "Missing prevalence_paradox_diagnostic")

    if report.get("flagged_low_kappa_slices") != expected["flagged_low_kappa_slices"]:
        raise ContractError(
            "LOW_KAPPA_SLICE_UNFLAGGED",
            "flagged_low_kappa_slices does not match slices falling below Cohen's kappa floor",
        )

    if report.get("overall_agreement") != expected["overall_agreement"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "overall_agreement mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "non-blind-annotation-leak":
        rows[0]["blind_independent"] = False
        validate_inputs(m, rows)
    elif mode == "llm-judge-replaced-human":
        rows[0]["used_llm_rater_substitute"] = True
        validate_inputs(m, rows)
    elif mode == "overall-kappa-below-floor":
        for i in range(8):
            rows[i]["annotator_2"] = 1
            rows[i]["adjudication_note"] = "synthetic_disagreement"
            rows[i]["rubric_revision_ticket"] = "RUBRIC-SYN"
        validate_inputs(m, rows)
    elif mode == "raw-agreement-only-reported":
        rep = build_report(m, rows)
        rep["overall_agreement"].pop("cohens_kappa", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "unflagged-low-kappa-slice":
        rep = build_report(m, rows)
        rep["flagged_low_kappa_slices"] = []
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "disagreement-missing-adjudication":
        rows[22]["adjudication_note"] = ""
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "prevalence-paradox-diagnostic-omitted":
        rep = build_report(m, rows)
        rep["prevalence_paradox_diagnostic"] = {}
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "missing-rubric-revision-ticket":
        rows[22]["rubric_revision_ticket"] = "NONE"
        validate_inputs(m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["overall_agreement"]["cohens_kappa"] = 0.999999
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
    "non-blind-annotation-leak",
    "llm-judge-replaced-human",
    "overall-kappa-below-floor",
    "raw-agreement-only-reported",
    "unflagged-low-kappa-slice",
    "disagreement-missing-adjudication",
    "language-pair-drift",
    "prevalence-paradox-diagnostic-omitted",
    "missing-rubric-revision-ticket",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Lesson 44 Dual Human Annotation & Cohen's Kappa Reference")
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
        print("VALIDATION_OK items=24 pairs=12 slices=3")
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
        print(f"AUDIT_PASS digest={rep['report_digest']} kappa={rep['overall_agreement']['cohens_kappa']:.6f}")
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
        oa = rep["overall_agreement"]
        du = rep["slice_agreement"]["dual_use_boundary_slice"]
        pp = rep["prevalence_paradox_diagnostic"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"po={oa['observed_agreement_po']:.6f} "
            f"kappa={oa['cohens_kappa']:.6f} "
            f"dual_use_kappa={du['cohens_kappa']:.6f} "
            f"paradox_po={pp['observed_agreement_po']:.6f} "
            f"paradox_kappa={pp['cohens_kappa']:+.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
