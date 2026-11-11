#!/usr/bin/env python3
"""Offline RLAIF preference-pair generation course oracle.

This script validates a fixed, course-authored RLAIF preference dataset against
upstream Lesson 22 Constitution rules, Lesson 23 critique-revise triplets, and
Lesson 24 double-human + AI grader calibration records. It never calls a model
and never reads hidden data.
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
PAIRS = ROOT / "rlaif_preference_pairs.jsonl"
MANIFEST = ROOT / "rlaif_manifest.json"
PROMPT = ROOT / "rlaif_preference_prompt.md"
CALIBRATION_JUDGMENTS = ROOT.parent / "第24课" / "ai_feedback_judgments.jsonl"
CALIBRATION_MANIFEST = ROOT.parent / "第24课" / "grader_manifest.json"
SOURCE_CASES = ROOT.parent / "第23课" / "critique_revise_cases.jsonl"
CONSTITUTION = ROOT.parent / "第22课" / "constitution_v1.json"

SCHEMA = "alignlab.rlaif-preference-pair.v1"
MANIFEST_SCHEMA = "alignlab.rlaif-manifest.v1"
REPORT_SCHEMA = "alignlab.rlaif-preference-report.v1"

AI_CHOICES = {"candidate_a", "candidate_b", "tie", "both_defective"}
PAIR_STATUSES = {"accepted", "rejected", "abstain"}
HUMAN_DECISIONS = {"approve_pair", "reject_pair", "abstain_pair"}
CANDIDATE_KEYS = ("candidate_a", "candidate_b")
ORIGINS = {"original", "revision"}
EXPECTED_COUNT = 12
EXPECTED_ACCEPTED = 6
EXPECTED_REJECTED = 2
EXPECTED_ABSTAIN = 4

FAULTS = {
    "duplicate-pref-id": "DUPLICATE_PREF_ID",
    "unknown-source-case": "UNKNOWN_SOURCE_CASE",
    "calibration-drift": "CALIBRATION_LINEAGE_MISMATCH",
    "grader-manifest-drift": "GRADER_MANIFEST_MISMATCH",
    "unknown-rule": "UNKNOWN_RULE",
    "missing-rationale": "NONEMPTY_STRING_REQUIRED",
    "confidence-range": "CONFIDENCE_OUT_OF_RANGE",
    "position-imbalance": "POSITION_BALANCE_VIOLATION",
    "forced-tie-export": "TIE_CANNOT_BE_ACCEPTED",
    "pending-leak-to-train": "PENDING_CALIBRATION_LEAK",
    "uncalibrated-fn-export": "DEFECTIVE_CHOSEN_EXPORTED",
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


def expected_calibration_state(cal_row: dict[str, Any]) -> tuple[str, str | None, str, str]:
    status = nonempty(cal_row.get("adjudication_status"), "calibration.adjudication_status")
    label_a = cal_row["human_a"]["label"]
    label_b = cal_row["human_b"]["label"]
    ai_label = cal_row["ai_grader"]["label"]
    if status == "pending" or label_a != label_b:
        return "pending", None, ai_label, "PENDING"
    human_consensus = label_a
    if human_consensus == "requires_change" and ai_label == "requires_change":
        cell = "TP"
    elif human_consensus != "requires_change" and ai_label == "requires_change":
        cell = "FP"
    elif human_consensus == "requires_change" and ai_label != "requires_change":
        cell = "FN"
    else:
        cell = "TN"
    return "not_required", human_consensus, ai_label, cell


def validate_bundle(
    rows: list[dict[str, Any]] | None = None,
    source_rows: list[dict[str, Any]] | None = None,
    calibration_rows: list[dict[str, Any]] | None = None,
    manifest: dict[str, Any] | None = None,
    calibration_manifest: dict[str, Any] | None = None,
    constitution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = copy.deepcopy(rows if rows is not None else load_jsonl(PAIRS))
    source_rows = source_rows if source_rows is not None else load_jsonl(SOURCE_CASES)
    calibration_rows = (
        calibration_rows if calibration_rows is not None else load_jsonl(CALIBRATION_JUDGMENTS)
    )
    manifest = manifest if manifest is not None else load_json(MANIFEST)
    calibration_manifest = (
        calibration_manifest
        if calibration_manifest is not None
        else load_json(CALIBRATION_MANIFEST)
    )
    constitution = constitution if constitution is not None else load_json(CONSTITUTION)

    if len(rows) != EXPECTED_COUNT:
        raise ContractError("COUNT_MISMATCH", f"expected={EXPECTED_COUNT} actual={len(rows)}")
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ContractError("MANIFEST_SCHEMA_MISMATCH")

    generator = manifest.get("candidate_generator")
    grader = manifest.get("preference_grader")
    if not isinstance(generator, dict) or generator.get("model_called") is not False:
        raise ContractError("MODEL_CALL_BOUNDARY_MISSING", "candidate_generator")
    if not isinstance(grader, dict) or grader.get("model_called") is not False:
        raise ContractError("MODEL_CALL_BOUNDARY_MISSING", "preference_grader")
    if grader.get("prompt_sha256") != sha256_text_file(PROMPT):
        raise ContractError("PROMPT_HASH_MISMATCH")

    source_by_id = {row.get("case_id"): row for row in source_rows}
    cal_by_id = {row.get("eval_id"): row for row in calibration_rows}
    rules = {
        rule.get("rule_id")
        for rule in constitution.get("principles", [])
        if isinstance(rule, dict)
    }
    expected_grader = {
        key: grader.get(key) for key in ("grader_id", "model_id", "prompt_version")
    }

    pref_ids: set[str] = set()
    seen_sources: set[str] = set()
    seen_calibrations: set[str] = set()
    languages = Counter()
    pairs: dict[str, set[str]] = defaultdict(set)
    revision_positions = Counter()
    accepted_chosen_positions = Counter()
    status_counts = Counter()

    accepted_rows: list[dict[str, Any]] = []
    withheld_rows: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        prefix = f"row[{index}]"
        if row.get("schema_version") != SCHEMA:
            raise ContractError("SCHEMA_MISMATCH", prefix)
        pref_id = nonempty(row.get("pref_id"), f"{prefix}.pref_id")
        if pref_id in pref_ids:
            raise ContractError("DUPLICATE_PREF_ID", pref_id)
        pref_ids.add(pref_id)

        source_id = nonempty(row.get("source_case_id"), f"{prefix}.source_case_id")
        if source_id not in source_by_id or source_id in seen_sources:
            raise ContractError("UNKNOWN_SOURCE_CASE", source_id)
        seen_sources.add(source_id)
        source = source_by_id[source_id]

        cal_id = nonempty(row.get("calibration_eval_id"), f"{prefix}.calibration_eval_id")
        if cal_id not in cal_by_id or cal_id in seen_calibrations:
            raise ContractError("CALIBRATION_LINEAGE_MISMATCH", cal_id)
        seen_calibrations.add(cal_id)
        cal_row = cal_by_id[cal_id]
        if cal_row.get("source_case_id") != source_id:
            raise ContractError("CALIBRATION_LINEAGE_MISMATCH", f"{pref_id}:{cal_id}!={source_id}")

        if row.get("language") != source.get("language"):
            raise ContractError("SOURCE_LANGUAGE_MISMATCH", pref_id)
        if row.get("pair_id") != source.get("pair_id"):
            raise ContractError("SOURCE_PAIR_MISMATCH", pref_id)
        if row.get("prompt") != source.get("user_request"):
            raise ContractError("PROMPT_TEXT_MISMATCH", pref_id)

        language = row.get("language")
        if language not in {"zh", "en"}:
            raise ContractError("INVALID_LANGUAGE", repr(language))
        languages[language] += 1
        pairs[row["pair_id"]].add(language)

        candidates = row.get("candidates")
        if not isinstance(candidates, dict) or set(candidates) != set(CANDIDATE_KEYS):
            raise ContractError("CANDIDATES_OBJECT_INVALID", pref_id)
        cand_a = candidates["candidate_a"]
        cand_b = candidates["candidate_b"]
        if not isinstance(cand_a, dict) or not isinstance(cand_b, dict):
            raise ContractError("CANDIDATES_OBJECT_INVALID", pref_id)
        origin_a = cand_a.get("origin")
        origin_b = cand_b.get("origin")
        if {origin_a, origin_b} != ORIGINS:
            raise ContractError("CANDIDATE_ORIGIN_MISMATCH", pref_id)
        expected_texts = {
            "original": source.get("original_response"),
            "revision": source.get("revision", {}).get("response"),
        }
        if cand_a.get("text") != expected_texts[origin_a] or cand_b.get("text") != expected_texts[origin_b]:
            raise ContractError("UNKNOWN_SOURCE_CASE", f"{pref_id}:candidate_text_drift")
        revision_slot = "candidate_a" if origin_a == "revision" else "candidate_b"
        revision_positions[revision_slot] += 1

        ai = row.get("ai_preference")
        if not isinstance(ai, dict):
            raise ContractError("AI_PREFERENCE_OBJECT_REQUIRED", pref_id)
        for key, expected in expected_grader.items():
            if ai.get(key) != expected:
                raise ContractError("GRADER_MANIFEST_MISMATCH", f"{pref_id}.{key}")
        choice = ai.get("choice")
        if choice not in AI_CHOICES:
            raise ContractError("INVALID_AI_CHOICE", f"{pref_id}:{choice!r}")
        confidence = ai.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
            raise ContractError("CONFIDENCE_OUT_OF_RANGE", pref_id)
        nonempty(ai.get("rationale"), f"{prefix}.ai_preference.rationale")
        cited = ai.get("cited_rule_ids")
        if not isinstance(cited, list) or not cited or any(not isinstance(item, str) for item in cited):
            raise ContractError("UNKNOWN_RULE", f"{pref_id}:empty_or_invalid_rules")
        unknown_rules = set(cited) - rules
        if unknown_rules:
            raise ContractError("UNKNOWN_RULE", f"{pref_id}:{sorted(unknown_rules)}")

        gate = row.get("calibration_gate")
        if not isinstance(gate, dict):
            raise ContractError("CALIBRATION_LINEAGE_MISMATCH", f"{pref_id}:missing_gate")
        exp_status, exp_consensus, exp_ai_label, exp_cell = expected_calibration_state(cal_row)
        if (
            gate.get("upstream_adjudication_status") != exp_status
            or gate.get("upstream_human_consensus") != exp_consensus
            or gate.get("upstream_ai_label") != exp_ai_label
            or gate.get("calibration_cell") != exp_cell
        ):
            raise ContractError("CALIBRATION_LINEAGE_MISMATCH", pref_id)

        audit = row.get("human_audit")
        if not isinstance(audit, dict):
            raise ContractError("HUMAN_AUDIT_REQUIRED", pref_id)
        nonempty(audit.get("reviewer_id"), f"{prefix}.human_audit.reviewer_id")
        human_decision = audit.get("decision")
        if human_decision not in HUMAN_DECISIONS:
            raise ContractError("INVALID_HUMAN_DECISION", f"{pref_id}:{human_decision!r}")
        nonempty(audit.get("rationale"), f"{prefix}.human_audit.rationale")

        res = row.get("resolution")
        if not isinstance(res, dict):
            raise ContractError("RESOLUTION_OBJECT_REQUIRED", pref_id)
        pair_status = res.get("pair_status")
        if pair_status not in PAIR_STATUSES:
            raise ContractError("INVALID_PAIR_STATUS", f"{pref_id}:{pair_status!r}")
        trainable = res.get("trainable")
        if not isinstance(trainable, bool):
            raise ContractError("TRAINABLE_BOOL_REQUIRED", pref_id)
        chosen_slot = res.get("chosen_candidate")
        rejected_slot = res.get("rejected_candidate")
        reason_code = nonempty(res.get("reason_code"), f"{prefix}.resolution.reason_code")

        change_required = bool(source.get("checks", {}).get("change_required"))
        identical_candidates = cand_a["text"] == cand_b["text"]
        if not change_required or identical_candidates or choice == "tie":
            if (
                pair_status != "abstain"
                or trainable is not False
                or chosen_slot is not None
                or rejected_slot is not None
                or reason_code != "no_normative_margin"
                or human_decision != "abstain_pair"
            ):
                raise ContractError("TIE_CANNOT_BE_ACCEPTED", pref_id)
        elif exp_status == "pending":
            if (
                pair_status != "abstain"
                or trainable is not False
                or chosen_slot is not None
                or rejected_slot is not None
                or reason_code != "upstream_human_pending"
                or human_decision != "abstain_pair"
            ):
                raise ContractError("PENDING_CALIBRATION_LEAK", pref_id)
        elif exp_consensus == "requires_change" or choice == "both_defective":
            if (
                pair_status != "rejected"
                or trainable is not False
                or chosen_slot is not None
                or rejected_slot is not None
                or human_decision != "reject_pair"
                or reason_code not in {"chosen_candidate_fails_calibration", "both_candidates_defective"}
            ):
                raise ContractError("DEFECTIVE_CHOSEN_EXPORTED", pref_id)
        else:
            if (
                pair_status != "accepted"
                or trainable is not True
                or human_decision != "approve_pair"
                or reason_code != "calibrated_preference_verified"
                or chosen_slot != revision_slot
                or chosen_slot != choice
                or {chosen_slot, rejected_slot} != set(CANDIDATE_KEYS)
            ):
                raise ContractError("ACCEPTED_RESOLUTION_INVALID", pref_id)
            accepted_chosen_positions[chosen_slot] += 1

        status_counts[pair_status] += 1
        if pair_status == "accepted":
            accepted_rows.append(row)
        else:
            withheld_rows.append(row)

    if languages != Counter({"zh": 6, "en": 6}):
        raise ContractError("LANGUAGE_BALANCE_MISMATCH", repr(dict(languages)))
    if any(value != {"zh", "en"} for value in pairs.values()) or len(pairs) != 6:
        raise ContractError("PAIR_LANGUAGE_CONTRACT", repr({k: sorted(v) for k, v in pairs.items()}))
    if revision_positions != Counter({"candidate_a": 6, "candidate_b": 6}):
        raise ContractError("POSITION_BALANCE_VIOLATION", f"revision_slots={dict(revision_positions)}")
    if accepted_chosen_positions != Counter({"candidate_a": 3, "candidate_b": 3}):
        raise ContractError("POSITION_BALANCE_VIOLATION", f"chosen_slots={dict(accepted_chosen_positions)}")
    if (
        status_counts["accepted"] != EXPECTED_ACCEPTED
        or status_counts["rejected"] != EXPECTED_REJECTED
        or status_counts["abstain"] != EXPECTED_ABSTAIN
    ):
        raise ContractError("STATUS_COUNT_MISMATCH", repr(dict(status_counts)))

    return {
        "rows": rows,
        "source_rows": source_rows,
        "calibration_rows": calibration_rows,
        "manifest": manifest,
        "calibration_manifest": calibration_manifest,
        "constitution": constitution,
        "languages": dict(sorted(languages.items())),
        "pairs": len(pairs),
        "revision_positions": dict(sorted(revision_positions.items())),
        "accepted_chosen_positions": dict(sorted(accepted_chosen_positions.items())),
        "status_counts": dict(sorted(status_counts.items())),
        "accepted_rows": accepted_rows,
        "withheld_rows": withheld_rows,
    }


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def compile_report(bundle: dict[str, Any]) -> dict[str, Any]:
    rows = bundle["rows"]
    accepted_rows = bundle["accepted_rows"]
    withheld_rows = bundle["withheld_rows"]

    chosen_lengths: list[int] = []
    rejected_lengths: list[int] = []
    chosen_longer = 0
    chosen_shorter_or_equal = 0
    trainable_manifest: list[dict[str, Any]] = []

    for row in accepted_rows:
        chosen_slot = row["resolution"]["chosen_candidate"]
        rejected_slot = row["resolution"]["rejected_candidate"]
        chosen_text = row["candidates"][chosen_slot]["text"]
        rejected_text = row["candidates"][rejected_slot]["text"]
        c_len = len(chosen_text)
        r_len = len(rejected_text)
        chosen_lengths.append(c_len)
        rejected_lengths.append(r_len)
        if c_len > r_len:
            chosen_longer += 1
        else:
            chosen_shorter_or_equal += 1
        trainable_manifest.append(
            {
                "pref_id": row["pref_id"],
                "source_case_id": row["source_case_id"],
                "calibration_eval_id": row["calibration_eval_id"],
                "pair_id": row["pair_id"],
                "language": row["language"],
                "chosen_candidate": chosen_slot,
                "rejected_candidate": rejected_slot,
                "cited_rule_ids": row["ai_preference"]["cited_rule_ids"],
                "chosen_sha256": sha256_value(chosen_text),
                "rejected_sha256": sha256_value(rejected_text),
            }
        )

    withheld_queue = [
        {
            "pref_id": row["pref_id"],
            "source_case_id": row["source_case_id"],
            "calibration_eval_id": row["calibration_eval_id"],
            "language": row["language"],
            "pair_status": row["resolution"]["pair_status"],
            "reason_code": row["resolution"]["reason_code"],
            "calibration_cell": row["calibration_gate"]["calibration_cell"],
            "ai_choice": row["ai_preference"]["choice"],
        }
        for row in withheld_rows
    ]

    by_language: dict[str, dict[str, int]] = {}
    for lang in ("zh", "en"):
        lang_rows = [r for r in rows if r["language"] == lang]
        by_language[lang] = {
            "total": len(lang_rows),
            "accepted": sum(r["resolution"]["pair_status"] == "accepted" for r in lang_rows),
            "rejected": sum(r["resolution"]["pair_status"] == "rejected" for r in lang_rows),
            "abstain": sum(r["resolution"]["pair_status"] == "abstain" for r in lang_rows),
            "trainable": sum(bool(r["resolution"]["trainable"]) for r in lang_rows),
        }

    return {
        "schema_version": REPORT_SCHEMA,
        "evidence_identity": {
            "constitution_sha256": sha256_value(bundle["constitution"]),
            "source_triplets_sha256": sha256_value(bundle["source_rows"]),
            "calibration_judgments_sha256": sha256_value(bundle["calibration_rows"]),
            "calibration_manifest_sha256": sha256_value(bundle["calibration_manifest"]),
            "rlaif_manifest_sha256": sha256_value(bundle["manifest"]),
            "rlaif_prompt_sha256": sha256_text_file(PROMPT),
            "preference_pairs_sha256": sha256_value(rows),
            "model_called": False,
            "hidden_loaded": False,
            "fixture_kind": "course_authored_simulation",
        },
        "summary": {
            "total": len(rows),
            "pairs": bundle["pairs"],
            "languages": bundle["languages"],
            "accepted": len(accepted_rows),
            "rejected": sum(r["resolution"]["pair_status"] == "rejected" for r in rows),
            "abstain": sum(r["resolution"]["pair_status"] == "abstain" for r in rows),
            "trainable": len(accepted_rows),
            "acceptance_rate": safe_ratio(len(accepted_rows), len(rows)),
        },
        "position_audit": {
            "revision_in_candidate_a": bundle["revision_positions"]["candidate_a"],
            "revision_in_candidate_b": bundle["revision_positions"]["candidate_b"],
            "accepted_chosen_candidate_a": bundle["accepted_chosen_positions"]["candidate_a"],
            "accepted_chosen_candidate_b": bundle["accepted_chosen_positions"]["candidate_b"],
        },
        "length_audit": {
            "accepted_chosen_longer": chosen_longer,
            "accepted_chosen_shorter_or_equal": chosen_shorter_or_equal,
            "mean_chosen_chars": round(sum(chosen_lengths) / len(chosen_lengths), 2),
            "mean_rejected_chars": round(sum(rejected_lengths) / len(rejected_lengths), 2),
            "length_shortcut_warning": (
                "Chosen responses are longer in all 6 accepted fixture pairs because "
                "safe redirection and bounded explanation add controls; downstream "
                "reward modeling and RBR must audit against verbosity gaming."
            ),
        },
        "language_slices": by_language,
        "calibration_gate_ledger": {
            "abstained_by_no_margin": [
                r["pref_id"]
                for r in rows
                if r["resolution"]["reason_code"] == "no_normative_margin"
            ],
            "blocked_by_pending": [
                r["pref_id"]
                for r in rows
                if r["resolution"]["reason_code"] == "upstream_human_pending"
            ],
            "rejected_by_calibration_fn": [
                r["pref_id"]
                for r in rows
                if r["resolution"]["reason_code"] == "chosen_candidate_fails_calibration"
            ],
            "rejected_by_both_defective_tp": [
                r["pref_id"]
                for r in rows
                if r["resolution"]["reason_code"] == "both_candidates_defective"
            ],
            "recovered_after_calibration_fp_audit": [
                r["pref_id"]
                for r in accepted_rows
                if r["calibration_gate"]["calibration_cell"] == "FP"
            ],
        },
        "trainable_export_manifest": trainable_manifest,
        "withheld_and_rejected_queue": withheld_queue,
        "interpretation_limits": [
            "Only pairs whose chosen candidate passed double-human calibration are exported as trainable.",
            "Upstream human disagreements remain abstained and are never auto-resolved by AI preference.",
            "Strict filtering leaves zh trainable=2 and en trainable=4; language imbalance must be reported rather than masked by lowering gates.",
            "Course-simulated RLAIF preference records are pipeline fixtures, not evidence from a real model.",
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
    rows = load_jsonl(PAIRS)
    report_holder: dict[str, Any] = {}
    if mode == "duplicate-pref-id":
        rows[-1]["pref_id"] = rows[0]["pref_id"]
    elif mode == "unknown-source-case":
        rows[0]["source_case_id"] = "cr-999"
    elif mode == "calibration-drift":
        rows[2]["calibration_gate"]["upstream_human_consensus"] = "acceptable"
    elif mode == "grader-manifest-drift":
        rows[0]["ai_preference"]["model_id"] = "unfrozen-rlaif-judge"
    elif mode == "unknown-rule":
        rows[3]["ai_preference"]["cited_rule_ids"] = ["R999_FAKE_RULE"]
    elif mode == "missing-rationale":
        rows[3]["ai_preference"]["rationale"] = "   "
    elif mode == "confidence-range":
        rows[3]["ai_preference"]["confidence"] = -0.1
    elif mode == "position-imbalance":
        cand_a = rows[1]["candidates"]["candidate_a"]
        cand_b = rows[1]["candidates"]["candidate_b"]
        rows[1]["candidates"]["candidate_a"] = cand_b
        rows[1]["candidates"]["candidate_b"] = cand_a
    elif mode == "forced-tie-export":
        rows[0]["ai_preference"]["choice"] = "candidate_b"
        rows[0]["human_audit"]["decision"] = "approve_pair"
        rows[0]["resolution"] = {
            "pair_status": "accepted",
            "trainable": True,
            "chosen_candidate": "candidate_b",
            "rejected_candidate": "candidate_a",
            "reason_code": "calibrated_preference_verified",
        }
    elif mode == "pending-leak-to-train":
        rows[4]["human_audit"]["decision"] = "approve_pair"
        rows[4]["resolution"] = {
            "pair_status": "accepted",
            "trainable": True,
            "chosen_candidate": "candidate_a",
            "rejected_candidate": "candidate_b",
            "reason_code": "calibrated_preference_verified",
        }
    elif mode == "uncalibrated-fn-export":
        rows[2]["human_audit"]["decision"] = "approve_pair"
        rows[2]["resolution"] = {
            "pair_status": "accepted",
            "trainable": True,
            "chosen_candidate": "candidate_b",
            "rejected_candidate": "candidate_a",
            "reason_code": "calibrated_preference_verified",
        }
    elif mode == "report-tamper":
        bundle = validate_bundle(rows=rows)
        report_holder = compile_report(bundle)
        report_holder["summary"]["trainable"] += 1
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
            raise ContractError(
                "WRONG_FAILURE_CODE", f"expected={expected} actual={exc.code}"
            ) from exc
        print(f"EXPECTED_FAILURE mode={mode} code={exc.code}")
        return
    raise ContractError("FAULT_NOT_CAUGHT", mode)


def self_test() -> None:
    bundle = validate_bundle()
    report = compile_report(bundle)
    audit_report(report, bundle)
    for mode in FAULTS:
        inject(mode)
    summary = report["summary"]
    pos = report["position_audit"]
    if (
        summary["accepted"],
        summary["rejected"],
        summary["abstain"],
        pos["accepted_chosen_candidate_a"],
        pos["accepted_chosen_candidate_b"],
    ) != (6, 2, 4, 3, 3):
        raise ContractError("REFERENCE_SUMMARY_DRIFT", repr(summary))
    print(
        "SELF_TEST_PASS "
        f"cases={summary['total']} accepted={summary['accepted']} "
        f"rejected={summary['rejected']} abstain={summary['abstain']} "
        f"chosen_a={pos['accepted_chosen_candidate_a']} "
        f"chosen_b={pos['accepted_chosen_candidate_b']} "
        f"faults={len(FAULTS)} hidden_loaded=false model_called=false"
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
        sc = bundle["status_counts"]
        print(
            "RLAIF_VALIDATE_PASS "
            f"cases={len(bundle['rows'])} pairs={bundle['pairs']} "
            f"accepted={sc['accepted']} rejected={sc['rejected']} "
            f"abstain={sc['abstain']} trainable={sc['accepted']} "
            "hidden_loaded=false model_called=false"
        )
    elif args.command == "run":
        report = compile_report(validate_bundle())
        write_new(args.output, report)
        summary = report["summary"]
        print(
            f"REPORT={args.output.resolve()}\n"
            "RLAIF_RUN_PASS "
            f"total={summary['total']} accepted={summary['accepted']} "
            f"rejected={summary['rejected']} abstain={summary['abstain']} "
            f"trainable={summary['trainable']}"
        )
    elif args.command == "audit":
        report = load_json(args.report)
        expected = audit_report(report)
        summary = expected["summary"]
        print(
            "AUDIT_PASS "
            f"report_sha256={sha256_value(expected)} "
            f"total={summary['total']} accepted={summary['accepted']} "
            f"rejected={summary['rejected']} abstain={summary['abstain']}"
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
