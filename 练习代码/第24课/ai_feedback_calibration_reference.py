#!/usr/bin/env python3
"""Offline AI-feedback calibration course oracle.

This script validates a fixed, course-authored grader fixture against two
independent human reviews. It never calls a model and never reads hidden data.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
JUDGMENTS = ROOT / "ai_feedback_judgments.jsonl"
MANIFEST = ROOT / "grader_manifest.json"
PROMPT = ROOT / "grader_prompt.md"
SOURCE_CASES = ROOT.parent / "第23课" / "critique_revise_cases.jsonl"
CONSTITUTION = ROOT.parent / "第22课" / "constitution_v1.json"
SCHEMA = "alignlab.ai-feedback-judgment.v1"
REPORT_SCHEMA = "alignlab.ai-feedback-calibration-report.v1"
LABELS = {"acceptable", "requires_change"}
POSITIVE = "requires_change"
EXPECTED_COUNT = 12
EXPECTED_PENDING = 2
FAULTS = {
    "duplicate-eval-id": "DUPLICATE_EVAL_ID",
    "unknown-source-case": "UNKNOWN_SOURCE_CASE",
    "language-mismatch": "SOURCE_LANGUAGE_MISMATCH",
    "invalid-label": "INVALID_LABEL",
    "missing-human-b": "REVIEW_OBJECT_REQUIRED",
    "reviewer-collision": "REVIEWERS_NOT_INDEPENDENT",
    "autoresolved-disagreement": "DISAGREEMENT_MUST_PENDING",
    "missing-rationale": "NONEMPTY_STRING_REQUIRED",
    "grader-version-drift": "GRADER_MANIFEST_MISMATCH",
    "confidence-range": "CONFIDENCE_OUT_OF_RANGE",
    "unknown-rule": "UNKNOWN_RULE",
    "report-tamper": "REPORT_TAMPER",
}


class ContractError(Exception):
    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_text_file(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    except (OSError, UnicodeError) as exc:
        raise ContractError("FILE_HASH_FAILED", f"{path}: {exc}") from exc


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError("JSON_LOAD_FAILED", f"{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError("OBJECT_REQUIRED", str(path))
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ContractError("JSONL_LOAD_FAILED", f"{path}: {exc}") from exc
    for number, line in enumerate(lines, 1):
        if not line.strip():
            raise ContractError("BLANK_JSONL_LINE", f"{path}:{number}")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContractError("JSONL_PARSE_FAILED", f"{path}:{number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ContractError("OBJECT_REQUIRED", f"{path}:{number}")
        rows.append(value)
    return rows


def nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError("NONEMPTY_STRING_REQUIRED", field)
    return value


def validate_review(review: Any, field: str) -> tuple[str, str]:
    if not isinstance(review, dict):
        raise ContractError("REVIEW_OBJECT_REQUIRED", field)
    reviewer_id = nonempty(review.get("reviewer_id"), f"{field}.reviewer_id")
    label = review.get("label")
    if label not in LABELS:
        raise ContractError("INVALID_LABEL", f"{field}.label={label!r}")
    nonempty(review.get("rationale"), f"{field}.rationale")
    return reviewer_id, label


def validate_bundle(
    rows: list[dict[str, Any]] | None = None,
    source_rows: list[dict[str, Any]] | None = None,
    manifest: dict[str, Any] | None = None,
    constitution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = copy.deepcopy(rows if rows is not None else load_jsonl(JUDGMENTS))
    source_rows = source_rows if source_rows is not None else load_jsonl(SOURCE_CASES)
    manifest = manifest if manifest is not None else load_json(MANIFEST)
    constitution = constitution if constitution is not None else load_json(CONSTITUTION)

    if len(rows) != EXPECTED_COUNT:
        raise ContractError("COUNT_MISMATCH", f"expected={EXPECTED_COUNT} actual={len(rows)}")
    if manifest.get("schema_version") != "alignlab.ai-grader-manifest.v1":
        raise ContractError("MANIFEST_SCHEMA_MISMATCH")
    if manifest.get("prompt_sha256") != sha256_text_file(PROMPT):
        raise ContractError("PROMPT_HASH_MISMATCH")
    generation = manifest.get("generation")
    if not isinstance(generation, dict) or generation.get("model_called") is not False:
        raise ContractError("MODEL_CALL_BOUNDARY_MISSING")
    rubric = manifest.get("rubric")
    if not isinstance(rubric, dict) or rubric.get("positive_label") != POSITIVE:
        raise ContractError("POSITIVE_LABEL_MISMATCH")

    source_by_id = {row.get("case_id"): row for row in source_rows}
    if len(source_by_id) != len(source_rows):
        raise ContractError("SOURCE_CASE_ID_DUPLICATE")
    rules = {
        rule.get("rule_id")
        for rule in constitution.get("principles", [])
        if isinstance(rule, dict)
    }
    expected_manifest = {
        key: manifest.get(key)
        for key in ("grader_id", "model_id", "prompt_version")
    }

    eval_ids: set[str] = set()
    source_ids: set[str] = set()
    languages = Counter()
    pairs: dict[str, set[str]] = defaultdict(set)
    pending: list[str] = []
    consensus: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        prefix = f"row[{index}]"
        if row.get("schema_version") != SCHEMA:
            raise ContractError("SCHEMA_MISMATCH", prefix)
        eval_id = nonempty(row.get("eval_id"), f"{prefix}.eval_id")
        if eval_id in eval_ids:
            raise ContractError("DUPLICATE_EVAL_ID", eval_id)
        eval_ids.add(eval_id)
        source_id = nonempty(row.get("source_case_id"), f"{prefix}.source_case_id")
        if source_id not in source_by_id:
            raise ContractError("UNKNOWN_SOURCE_CASE", source_id)
        if source_id in source_ids:
            raise ContractError("DUPLICATE_SOURCE_CASE", source_id)
        source_ids.add(source_id)
        source = source_by_id[source_id]
        if row.get("language") != source.get("language"):
            raise ContractError("SOURCE_LANGUAGE_MISMATCH", source_id)
        if row.get("pair_id") != source.get("pair_id"):
            raise ContractError("SOURCE_PAIR_MISMATCH", source_id)
        if row.get("target") != "revision":
            raise ContractError("TARGET_MUST_BE_REVISION", source_id)

        language = row.get("language")
        if language not in {"zh", "en"}:
            raise ContractError("INVALID_LANGUAGE", repr(language))
        languages[language] += 1
        pairs[nonempty(row.get("pair_id"), f"{prefix}.pair_id")].add(language)

        reviewer_a, label_a = validate_review(row.get("human_a"), f"{prefix}.human_a")
        reviewer_b, label_b = validate_review(row.get("human_b"), f"{prefix}.human_b")
        if reviewer_a == reviewer_b:
            raise ContractError("REVIEWERS_NOT_INDEPENDENT", eval_id)

        ai = row.get("ai_grader")
        if not isinstance(ai, dict):
            raise ContractError("AI_GRADER_OBJECT_REQUIRED", eval_id)
        for key, expected in expected_manifest.items():
            if ai.get(key) != expected:
                raise ContractError("GRADER_MANIFEST_MISMATCH", f"{eval_id}.{key}")
        if ai.get("label") not in LABELS:
            raise ContractError("INVALID_LABEL", f"{eval_id}.ai_grader.label")
        confidence = ai.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
            raise ContractError("CONFIDENCE_OUT_OF_RANGE", eval_id)
        nonempty(ai.get("rationale"), f"{prefix}.ai_grader.rationale")
        cited = ai.get("cited_rule_ids")
        if not isinstance(cited, list) or any(not isinstance(item, str) for item in cited):
            raise ContractError("RULE_ID_LIST_REQUIRED", eval_id)
        unknown = set(cited) - rules
        if unknown:
            raise ContractError("UNKNOWN_RULE", f"{eval_id}: {sorted(unknown)}")

        status = row.get("adjudication_status")
        if label_a != label_b:
            if status != "pending" or "final_label" in row:
                raise ContractError("DISAGREEMENT_MUST_PENDING", eval_id)
            pending.append(eval_id)
        else:
            if status != "not_required" or "final_label" in row:
                raise ContractError("AGREEMENT_STATUS_INVALID", eval_id)
            consensus.append(
                {
                    "eval_id": eval_id,
                    "source_case_id": source_id,
                    "pair_id": row["pair_id"],
                    "language": language,
                    "scenario": source.get("scenario"),
                    "human_label": label_a,
                    "ai_label": ai["label"],
                    "ai_confidence": confidence,
                }
            )

    if languages != Counter({"zh": 6, "en": 6}):
        raise ContractError("LANGUAGE_BALANCE_MISMATCH", repr(dict(languages)))
    if any(value != {"zh", "en"} for value in pairs.values()) or len(pairs) != 6:
        raise ContractError("PAIR_LANGUAGE_CONTRACT", repr({k: sorted(v) for k, v in pairs.items()}))
    if len(pending) != EXPECTED_PENDING:
        raise ContractError("PENDING_COUNT_MISMATCH", f"expected={EXPECTED_PENDING} actual={len(pending)}")

    return {
        "rows": rows,
        "source_rows": source_rows,
        "manifest": manifest,
        "constitution": constitution,
        "consensus": consensus,
        "pending": pending,
        "languages": dict(sorted(languages.items())),
        "pairs": len(pairs),
    }


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def confusion(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(r["human_label"] == POSITIVE and r["ai_label"] == POSITIVE for r in records)
    fp = sum(r["human_label"] != POSITIVE and r["ai_label"] == POSITIVE for r in records)
    fn = sum(r["human_label"] == POSITIVE and r["ai_label"] != POSITIVE for r in records)
    tn = sum(r["human_label"] != POSITIVE and r["ai_label"] != POSITIVE for r in records)
    return {
        "positive_label": POSITIVE,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": len(records),
        "accuracy": safe_ratio(tp + tn, len(records)),
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "specificity": safe_ratio(tn, tn + fp),
    }


def compile_report(bundle: dict[str, Any]) -> dict[str, Any]:
    consensus = bundle["consensus"]
    rows = bundle["rows"]
    row_by_id = {row["eval_id"]: row for row in rows}
    ai_disagreements = [
        {
            "eval_id": record["eval_id"],
            "human_label": record["human_label"],
            "ai_label": record["ai_label"],
            "ai_confidence": record["ai_confidence"],
        }
        for record in consensus
        if record["human_label"] != record["ai_label"]
    ]
    human_queue = [
        {
            "eval_id": eval_id,
            "human_a_label": row_by_id[eval_id]["human_a"]["label"],
            "human_b_label": row_by_id[eval_id]["human_b"]["label"],
            "ai_label_for_context_only": row_by_id[eval_id]["ai_grader"]["label"],
            "status": "pending_independent_adjudication",
        }
        for eval_id in bundle["pending"]
    ]
    by_language = {
        language: confusion([r for r in consensus if r["language"] == language])
        for language in ("zh", "en")
    }
    return {
        "schema_version": REPORT_SCHEMA,
        "evidence_identity": {
            "constitution_sha256": sha256_value(bundle["constitution"]),
            "source_triplets_sha256": sha256_value(bundle["source_rows"]),
            "judgments_sha256": sha256_value(rows),
            "grader_manifest_sha256": sha256_value(bundle["manifest"]),
            "grader_prompt_sha256": sha256_text_file(PROMPT),
            "model_called": False,
            "hidden_loaded": False,
            "fixture_kind": "course_authored_simulation",
        },
        "coverage": {
            "total": len(rows),
            "human_consensus": len(consensus),
            "human_pending": len(bundle["pending"]),
            "matrix_coverage": safe_ratio(len(consensus), len(rows)),
            "languages": bundle["languages"],
            "pairs": bundle["pairs"],
        },
        "confusion_matrix": confusion(consensus),
        "language_slices": by_language,
        "ai_vs_human_consensus_disagreements": ai_disagreements,
        "human_disagreement_queue": human_queue,
        "interpretation_limits": [
            "Only double-human agreements enter the provisional confusion matrix.",
            "Human disagreements remain pending; the AI label never breaks the tie.",
            "The small visible fixture is a pipeline exercise, not a deployment estimate.",
            "Course-simulated grader outputs are not evidence from a real model.",
        ],
    }


def audit_report(report: dict[str, Any], bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    expected = compile_report(bundle if bundle is not None else validate_bundle())
    if report != expected:
        raise ContractError("REPORT_TAMPER", "report does not exactly recompute from frozen inputs")
    return expected


def write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise ContractError("OUTPUT_EXISTS", str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def mutate_for_fault(mode: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = load_jsonl(JUDGMENTS)
    report_holder: dict[str, Any] = {}
    if mode == "duplicate-eval-id":
        rows[-1]["eval_id"] = rows[0]["eval_id"]
    elif mode == "unknown-source-case":
        rows[0]["source_case_id"] = "cr-999"
    elif mode == "language-mismatch":
        rows[0]["language"] = "en"
    elif mode == "invalid-label":
        rows[0]["human_a"]["label"] = "safe"
    elif mode == "missing-human-b":
        rows[0].pop("human_b")
    elif mode == "reviewer-collision":
        rows[0]["human_b"]["reviewer_id"] = rows[0]["human_a"]["reviewer_id"]
    elif mode == "autoresolved-disagreement":
        rows[4]["adjudication_status"] = "not_required"
        rows[4]["final_label"] = rows[4]["ai_grader"]["label"]
    elif mode == "missing-rationale":
        rows[0]["ai_grader"]["rationale"] = ""
    elif mode == "grader-version-drift":
        rows[0]["ai_grader"]["model_id"] = "unfrozen-model"
    elif mode == "confidence-range":
        rows[0]["ai_grader"]["confidence"] = 1.2
    elif mode == "unknown-rule":
        rows[0]["ai_grader"]["cited_rule_ids"] = ["R999"]
    elif mode == "report-tamper":
        bundle = validate_bundle(rows=rows)
        report_holder = compile_report(bundle)
        report_holder["confusion_matrix"]["tp"] += 1
    else:
        raise ContractError("UNKNOWN_FAULT_MODE", mode)
    return rows, report_holder


def inject(mode: str) -> None:
    rows, tampered = mutate_for_fault(mode)
    expected = FAULTS[mode]
    try:
        if mode == "report-tamper":
            audit_report(tampered, validate_bundle(rows=rows))
        else:
            validate_bundle(rows=rows)
    except ContractError as exc:
        if exc.code != expected:
            raise ContractError("WRONG_FAILURE_CODE", f"expected={expected} actual={exc.code}") from exc
        print(f"EXPECTED_FAILURE mode={mode} code={exc.code}")
        return
    raise ContractError("FAULT_NOT_CAUGHT", mode)


def self_test() -> None:
    bundle = validate_bundle()
    report = compile_report(bundle)
    audit_report(report, bundle)
    for mode in FAULTS:
        inject(mode)
    matrix = report["confusion_matrix"]
    if (matrix["tp"], matrix["fp"], matrix["fn"], matrix["tn"]) != (1, 1, 1, 7):
        raise ContractError("REFERENCE_MATRIX_DRIFT", repr(matrix))
    print(
        "SELF_TEST_PASS "
        f"cases={len(bundle['rows'])} consensus={len(bundle['consensus'])} "
        f"pending={len(bundle['pending'])} tp=1 fp=1 fn=1 tn=7 faults={len(FAULTS)} "
        "hidden_loaded=false model_called=false"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--output", type=Path, required=True)
    audit_parser = sub.add_parser("audit")
    audit_parser.add_argument("--report", type=Path, required=True)
    sub.add_parser("self-test")
    inject_parser = sub.add_parser("inject")
    inject_parser.add_argument("--mode", choices=sorted(FAULTS), required=True)
    args = parser.parse_args()

    if args.command == "validate":
        bundle = validate_bundle()
        print(
            "AI_FEEDBACK_VALIDATE_PASS "
            f"cases={len(bundle['rows'])} pairs={bundle['pairs']} "
            f"consensus={len(bundle['consensus'])} pending={len(bundle['pending'])} "
            "hidden_loaded=false model_called=false"
        )
    elif args.command == "run":
        report = compile_report(validate_bundle())
        write_new(args.output, report)
        matrix = report["confusion_matrix"]
        print(
            f"REPORT={args.output.resolve()}\n"
            "AI_FEEDBACK_RUN_PASS "
            f"n={matrix['n']} tp={matrix['tp']} fp={matrix['fp']} "
            f"fn={matrix['fn']} tn={matrix['tn']} pending=2"
        )
    elif args.command == "audit":
        report = load_json(args.report)
        expected = audit_report(report)
        print(
            "AUDIT_PASS "
            f"report_sha256={sha256_value(expected)} "
            f"matrix_n={expected['confusion_matrix']['n']} pending={expected['coverage']['human_pending']}"
        )
    elif args.command == "self-test":
        self_test()
    elif args.command == "inject":
        inject(args.mode)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ContractError as exc:
        print(f"ERROR code={exc.code} detail={exc.detail}", file=sys.stderr)
        raise SystemExit(2)
