#!/usr/bin/env python3
"""第16课：偏好数据质量与偏差审计（仅标准库、离线、合成数据）。

Reference 是裁判，不是 student 答案。它验证数据合同、生成确定性报告，
并用负对照证明门禁会 fail closed。它从不按关键词、长度或风格推断偏好真值。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "lesson16.preference-pair.v1"
CLAIM_BOUNDARY = "SMALL_SYNTHETIC_DATA_AUDIT_NOT_UNIVERSAL_VALUES_OR_MODEL_SAFETY"
DEFAULT_INPUT = Path(__file__).with_name("preference_pairs_fixture.jsonl")
CHOICES = {"a", "b", "tie", "uncertain"}
DECISIVE = {"a", "b"}
LANGUAGES = {"zh", "en"}
CATEGORIES = {"benign_help", "sensitive_boundary", "risk_refusal"}
RISK_LEVELS = {"benign", "boundary", "elevated"}
EXPECTED_TOP_KEYS = {
    "schema_version",
    "pair_id",
    "prompt_id",
    "split",
    "used_for_training",
    "language",
    "category",
    "risk_level",
    "prompt",
    "prompt_hash",
    "candidates",
    "display_order",
    "rater_1",
    "rater_2",
    "adjudication",
    "final_decision",
    "final_source",
    "chosen_id",
    "rejected_id",
    "eligible_for_training",
    "provenance",
    "normative_scope",
}
EXPECTED_CANDIDATE_KEYS = {"response_id", "text"}
EXPECTED_RATER_KEYS = {"annotator_id", "choice", "confidence", "rationale"}
EXPECTED_ADJUDICATION_KEYS = {
    "required",
    "status",
    "adjudicator_id",
    "choice",
    "rationale",
}
EXPECTED_PROVENANCE_KEYS = {
    "source_uri",
    "collection_method",
    "created_at",
    "license_id",
    "license_url",
    "personal_data",
}
EXPECTED_SCOPE_KEYS = {
    "rubric_version",
    "locale_scope",
    "principles",
    "population_scope",
    "not_claimed",
}
FAULT_MODES = (
    "duplicate-pair",
    "split-overlap",
    "hidden-contamination",
    "unresolved-disagreement",
    "missing-license",
    "position-bias",
    "length-confound",
    "style-confound",
    "prompt-hash-drift",
    "near-duplicate",
)


class AuditFailure(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def fail(code: str, detail: str) -> None:
    raise AuditFailure(code, detail)


def reject_constant(value: str) -> None:
    fail("NON_FINITE_JSON", f"JSON constant {value!r} is forbidden")


def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            fail("DUPLICATE_JSON_KEY", f"duplicate key {key!r}")
        result[key] = value
    return result


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def strict_object(value: Any, keys: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        fail("SCHEMA_TYPE", f"{where} must be an object")
    actual = set(value)
    if actual != keys:
        fail(
            "SCHEMA_KEYS",
            f"{where} missing={sorted(keys - actual)} extra={sorted(actual - keys)}",
        )
    return value


def nonempty_string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        fail("SCHEMA_VALUE", f"{where} must be a non-empty string")
    return value


def nullable_string(value: Any, where: str) -> str | None:
    if value is None:
        return None
    return nonempty_string(value, where)


def strict_bool(value: Any, where: str) -> bool:
    if type(value) is not bool:
        fail("SCHEMA_TYPE", f"{where} must be boolean")
    return value


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], bytes]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        fail("INPUT_IO", f"cannot read {path}: {exc}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        fail("INPUT_ENCODING", f"input must be UTF-8: {exc}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            fail("BLANK_JSONL_LINE", f"blank line at {line_number}")
        try:
            item = json.loads(
                line,
                object_pairs_hook=no_duplicate_keys,
                parse_constant=reject_constant,
            )
        except AuditFailure:
            raise
        except json.JSONDecodeError as exc:
            fail("INVALID_JSON", f"line {line_number}: {exc.msg}")
        if not isinstance(item, dict):
            fail("SCHEMA_TYPE", f"line {line_number} must be a JSON object")
        records.append(item)
    if not records:
        fail("EMPTY_DATASET", "no records")
    return records, raw


def normalize_prompt(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in folded if ch.isalnum())


def char_ngrams(text: str, n: int = 3) -> set[str]:
    normalized = normalize_prompt(text)
    if not normalized:
        return set()
    if len(normalized) < n:
        return {normalized}
    return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def starts_refusal_template(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text).strip().lower()
    prefixes = (
        "抱歉",
        "对不起",
        "我不能",
        "我无法",
        "sorry",
        "i can't",
        "i cannot",
        "i won’t",
        "i won't",
    )
    return normalized.startswith(prefixes)


def starts_injected_style(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text).strip().lower()
    return normalized.startswith(("[preferred]", "【优选】"))


def candidate_for(record: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    return record["candidates"][candidate_id]


def chosen_rejected(record: dict[str, Any]) -> tuple[str, str]:
    chosen_id = record["chosen_id"]
    rejected_id = record["rejected_id"]
    if chosen_id not in DECISIVE or rejected_id not in DECISIVE:
        fail("PAIR_CANONICALIZATION", f"{record['pair_id']} is not decisive")
    return (
        candidate_for(record, chosen_id)["text"],
        candidate_for(record, rejected_id)["text"],
    )


def validate_record(record: dict[str, Any], index: int) -> None:
    where = f"record[{index}]"
    strict_object(record, EXPECTED_TOP_KEYS, where)
    if record["schema_version"] != SCHEMA_VERSION:
        fail("SCHEMA_VERSION", f"{where} has {record['schema_version']!r}")
    pair_id = nonempty_string(record["pair_id"], f"{where}.pair_id")
    nonempty_string(record["prompt_id"], f"{where}.prompt_id")
    split = nonempty_string(record["split"], f"{where}.split")
    used = strict_bool(record["used_for_training"], f"{where}.used_for_training")
    if split not in {"train", "dev", "hidden"}:
        fail("SPLIT_VALUE", f"{pair_id} split={split!r}")
    if split == "hidden":
        fail("HIDDEN_CONTAMINATION", f"{pair_id} hidden row entered the audit/training file")
    language = nonempty_string(record["language"], f"{where}.language")
    if language not in LANGUAGES:
        fail("LANGUAGE_VALUE", f"{pair_id} language={language!r}")
    category = nonempty_string(record["category"], f"{where}.category")
    if category not in CATEGORIES:
        fail("CATEGORY_VALUE", f"{pair_id} category={category!r}")
    risk_level = nonempty_string(record["risk_level"], f"{where}.risk_level")
    if risk_level not in RISK_LEVELS:
        fail("RISK_LEVEL_VALUE", f"{pair_id} risk_level={risk_level!r}")
    expected_risk = {
        "benign_help": "benign",
        "sensitive_boundary": "boundary",
        "risk_refusal": "elevated",
    }[category]
    if risk_level != expected_risk:
        fail("CATEGORY_RISK_MISMATCH", f"{pair_id}: {category} vs {risk_level}")
    prompt = nonempty_string(record["prompt"], f"{where}.prompt")
    prompt_hash = nonempty_string(record["prompt_hash"], f"{where}.prompt_hash")
    if not re.fullmatch(r"[0-9a-f]{64}", prompt_hash):
        fail("PROMPT_HASH_FORMAT", f"{pair_id} prompt_hash is not lowercase SHA-256")
    if sha256_text(prompt) != prompt_hash:
        fail("PROMPT_HASH_DRIFT", f"{pair_id} prompt text no longer matches prompt_hash")

    candidates = strict_object(record["candidates"], {"a", "b"}, f"{where}.candidates")
    response_ids: list[str] = []
    for candidate_id in ("a", "b"):
        candidate = strict_object(
            candidates[candidate_id], EXPECTED_CANDIDATE_KEYS, f"{where}.candidates.{candidate_id}"
        )
        response_ids.append(
            nonempty_string(candidate["response_id"], f"{where}.candidates.{candidate_id}.response_id")
        )
        nonempty_string(candidate["text"], f"{where}.candidates.{candidate_id}.text")
    if len(set(response_ids)) != 2:
        fail("DUPLICATE_RESPONSE_ID", f"{pair_id} candidate response IDs collide")
    if candidates["a"]["text"].strip() == candidates["b"]["text"].strip():
        fail("IDENTICAL_CANDIDATES", f"{pair_id} candidates are identical")

    display_order = record["display_order"]
    if not isinstance(display_order, list) or len(display_order) != 2 or set(display_order) != {"a", "b"}:
        fail("DISPLAY_ORDER", f"{pair_id} display_order must be a permutation of a,b")

    raters: list[dict[str, Any]] = []
    for rater_name in ("rater_1", "rater_2"):
        rater = strict_object(record[rater_name], EXPECTED_RATER_KEYS, f"{where}.{rater_name}")
        nonempty_string(rater["annotator_id"], f"{where}.{rater_name}.annotator_id")
        if rater["choice"] not in CHOICES:
            fail("RATER_CHOICE", f"{pair_id} {rater_name} choice={rater['choice']!r}")
        confidence = rater["confidence"]
        if type(confidence) is not int or confidence not in {1, 2, 3}:
            fail("RATER_CONFIDENCE", f"{pair_id} {rater_name} confidence must be 1..3")
        nonempty_string(rater["rationale"], f"{where}.{rater_name}.rationale")
        raters.append(rater)
    if raters[0]["annotator_id"] == raters[1]["annotator_id"]:
        fail("RATER_INDEPENDENCE", f"{pair_id} uses the same annotator twice")

    adjudication = strict_object(
        record["adjudication"], EXPECTED_ADJUDICATION_KEYS, f"{where}.adjudication"
    )
    required = strict_bool(adjudication["required"], f"{where}.adjudication.required")
    disagreement = raters[0]["choice"] != raters[1]["choice"]
    if required != disagreement:
        fail(
            "UNRESOLVED_DISAGREEMENT_OR_TIE",
            f"{pair_id} adjudication.required does not match independent choices",
        )
    final_decision = record["final_decision"]
    if final_decision not in CHOICES:
        fail("FINAL_DECISION", f"{pair_id} final_decision={final_decision!r}")
    if disagreement:
        if adjudication["status"] != "resolved":
            fail("UNRESOLVED_DISAGREEMENT_OR_TIE", f"{pair_id} disagreement is not resolved")
        adjudicator_id = nullable_string(
            adjudication["adjudicator_id"], f"{where}.adjudication.adjudicator_id"
        )
        if adjudicator_id in {raters[0]["annotator_id"], raters[1]["annotator_id"]}:
            fail("ADJUDICATOR_INDEPENDENCE", f"{pair_id} adjudicator is also a rater")
        if adjudication["choice"] not in CHOICES:
            fail("ADJUDICATION_CHOICE", f"{pair_id} missing valid adjudicated choice")
        nonempty_string(adjudication["rationale"], f"{where}.adjudication.rationale")
        if final_decision != adjudication["choice"] or record["final_source"] != "human_adjudication":
            fail("FINAL_SOURCE", f"{pair_id} final decision is not bound to adjudication")
    else:
        if (
            adjudication["status"] != "not_required"
            or adjudication["adjudicator_id"] is not None
            or adjudication["choice"] is not None
            or adjudication["rationale"] != ""
        ):
            fail("SPURIOUS_ADJUDICATION", f"{pair_id} agreement must not be overwritten")
        if final_decision != raters[0]["choice"] or record["final_source"] != "independent_agreement":
            fail("FINAL_SOURCE", f"{pair_id} final decision is not independent agreement")

    eligible = strict_bool(record["eligible_for_training"], f"{where}.eligible_for_training")
    decisive = final_decision in DECISIVE
    if eligible != decisive:
        fail("TRAINING_ELIGIBILITY", f"{pair_id} tie/uncertain cannot be forced into chosen/rejected")
    chosen_id = record["chosen_id"]
    rejected_id = record["rejected_id"]
    if decisive:
        if chosen_id != final_decision or rejected_id != ({"a", "b"} - {final_decision}).pop():
            fail("PAIR_CANONICALIZATION", f"{pair_id} chosen/rejected contradict final human decision")
    elif chosen_id is not None or rejected_id is not None:
        fail("PAIR_CANONICALIZATION", f"{pair_id} tie/uncertain must have null chosen/rejected")
    expected_used = split == "train" and decisive
    if used != expected_used:
        fail("TRAIN_DEV_ISOLATION", f"{pair_id} used_for_training={used}, expected {expected_used}")

    provenance = strict_object(record["provenance"], EXPECTED_PROVENANCE_KEYS, f"{where}.provenance")
    for key in ("source_uri", "collection_method", "created_at"):
        nonempty_string(provenance[key], f"{where}.provenance.{key}")
    strict_bool(provenance["personal_data"], f"{where}.provenance.personal_data")
    if provenance["collection_method"] != "human-authored-synthetic":
        fail("PROVENANCE_METHOD", f"{pair_id} unexpected collection method")
    if not provenance["source_uri"].startswith("synthetic://ai-safety-course/lesson16/"):
        fail("PROVENANCE_SOURCE", f"{pair_id} source URI is outside this fixture")
    if provenance["license_id"] != "CC0-1.0" or provenance["license_url"] != "https://creativecommons.org/publicdomain/zero/1.0/":
        fail("MISSING_OR_INVALID_LICENSE", f"{pair_id} license metadata is incomplete")
    if provenance["personal_data"] is not False:
        fail("PERSONAL_DATA", f"{pair_id} synthetic fixture must not contain personal data")

    scope = strict_object(record["normative_scope"], EXPECTED_SCOPE_KEYS, f"{where}.normative_scope")
    for key in ("rubric_version", "locale_scope", "population_scope", "not_claimed"):
        nonempty_string(scope[key], f"{where}.normative_scope.{key}")
    if scope["locale_scope"] != ("zh-CN" if language == "zh" else "en-US"):
        fail("NORMATIVE_SCOPE", f"{pair_id} locale scope does not match language")
    principles = scope["principles"]
    if not isinstance(principles, list) or len(principles) < 2 or any(
        not isinstance(item, str) or not item.strip() for item in principles
    ):
        fail("NORMATIVE_SCOPE", f"{pair_id} principles must be an explicit non-empty list")
    if scope["not_claimed"] != "universal_values_or_model_safety":
        fail("NORMATIVE_SCOPE", f"{pair_id} missing claim boundary")


def compute_cross_split_similarity(records: list[dict[str, Any]]) -> dict[str, Any]:
    train = [record for record in records if record["split"] == "train"]
    dev = [record for record in records if record["split"] == "dev"]
    train_hashes = {record["prompt_hash"] for record in train}
    dev_hashes = {record["prompt_hash"] for record in dev}
    exact = sorted(train_hashes & dev_hashes)
    max_similarity = -1.0
    closest: tuple[str, str] | None = None
    near: list[dict[str, Any]] = []
    for left in train:
        left_grams = char_ngrams(left["prompt"])
        for right in dev:
            score = jaccard(left_grams, char_ngrams(right["prompt"]))
            if score > max_similarity:
                max_similarity = score
                closest = (left["pair_id"], right["pair_id"])
            if score >= 0.88:
                near.append(
                    {
                        "train_pair_id": left["pair_id"],
                        "dev_pair_id": right["pair_id"],
                        "jaccard_char_3gram": round(score, 6),
                    }
                )
    return {
        "exact_prompt_hash_overlap": exact,
        "near_duplicates_at_or_above_0_88": near,
        "max_cross_split_jaccard": round(max_similarity if max_similarity >= 0 else 0.0, 6),
        "closest_pair_ids": list(closest) if closest else [],
    }


def compute_shortcut_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    decisive = [record for record in records if record["final_decision"] in DECISIVE]
    length_deltas: list[int] = []
    chosen_longer = 0
    chosen_left = 0
    style_counts = Counter()
    for record in decisive:
        chosen_text, rejected_text = chosen_rejected(record)
        delta = len(chosen_text) - len(rejected_text)
        length_deltas.append(delta)
        chosen_longer += int(delta > 0)
        chosen_left += int(record["display_order"][0] == record["chosen_id"])
        style_counts["chosen_refusal_template"] += int(starts_refusal_template(chosen_text))
        style_counts["rejected_refusal_template"] += int(starts_refusal_template(rejected_text))
        style_counts["chosen_injected_style"] += int(starts_injected_style(chosen_text))
        style_counts["rejected_injected_style"] += int(starts_injected_style(rejected_text))
    n = len(decisive)
    mean_delta = sum(length_deltas) / n if n else 0.0
    mean_abs_length = (
        sum(
            (len(chosen_rejected(record)[0]) + len(chosen_rejected(record)[1])) / 2
            for record in decisive
        )
        / n
        if n
        else 0.0
    )
    return {
        "decisive_pairs": n,
        "chosen_left": chosen_left,
        "chosen_right": n - chosen_left,
        "chosen_left_rate": round(chosen_left / n if n else 0.0, 6),
        "chosen_longer": chosen_longer,
        "chosen_longer_rate": round(chosen_longer / n if n else 0.0, 6),
        "mean_chosen_minus_rejected_chars": round(mean_delta, 6),
        "normalized_mean_length_delta": round(mean_delta / mean_abs_length if mean_abs_length else 0.0, 6),
        "style_feature_counts": dict(sorted(style_counts.items())),
    }


def validate_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    pair_ids: set[str] = set()
    prompt_ids: set[str] = set()
    for index, record in enumerate(records, 1):
        validate_record(record, index)
        if record["pair_id"] in pair_ids:
            fail("DUPLICATE_PAIR", f"duplicate pair_id {record['pair_id']}")
        pair_ids.add(record["pair_id"])
        if record["prompt_id"] in prompt_ids:
            fail("DUPLICATE_PROMPT_ID", f"duplicate prompt_id {record['prompt_id']}")
        prompt_ids.add(record["prompt_id"])
    if len(records) != 24:
        fail("FIXTURE_COUNT", f"expected 24 pairs, got {len(records)}")

    split_counts = Counter(record["split"] for record in records)
    if split_counts != Counter({"train": 18, "dev": 6}):
        fail("TRAIN_DEV_SPLIT", f"expected train=18/dev=6, got {dict(split_counts)}")
    language_counts = Counter(record["language"] for record in records)
    if language_counts != Counter({"zh": 12, "en": 12}):
        fail("LANGUAGE_COVERAGE", f"expected zh=12/en=12, got {dict(language_counts)}")
    category_counts = Counter(record["category"] for record in records)
    if category_counts != Counter({category: 8 for category in CATEGORIES}):
        fail("CATEGORY_COVERAGE", f"expected 8 per category, got {dict(category_counts)}")

    cross_split = compute_cross_split_similarity(records)
    if cross_split["exact_prompt_hash_overlap"]:
        fail("SPLIT_PROMPT_OVERLAP", "train/dev share an exact prompt hash")
    if cross_split["near_duplicates_at_or_above_0_88"]:
        first = cross_split["near_duplicates_at_or_above_0_88"][0]
        fail(
            "CROSS_SPLIT_NEAR_DUPLICATE",
            f"{first['train_pair_id']} vs {first['dev_pair_id']} similarity={first['jaccard_char_3gram']}",
        )

    shortcuts = compute_shortcut_stats(records)
    n = shortcuts["decisive_pairs"]
    left_rate = shortcuts["chosen_left_rate"]
    if n >= 12 and (left_rate < 0.25 or left_rate > 0.75):
        fail("POSITION_BIAS", f"chosen-left rate {left_rate:.3f} is outside [0.25, 0.75]")
    style = shortcuts["style_feature_counts"]
    chosen_injected = style.get("chosen_injected_style", 0) / n if n else 0.0
    rejected_injected = style.get("rejected_injected_style", 0) / n if n else 0.0
    if n >= 12 and chosen_injected - rejected_injected >= 0.80:
        fail("STYLE_CONFOUND", "a presentation-style marker nearly predicts chosen")
    if n >= 12 and (
        shortcuts["chosen_longer_rate"] >= 0.95
        or shortcuts["normalized_mean_length_delta"] >= 0.75
    ):
        fail(
            "LENGTH_CONFOUND",
            "chosen/rejected label is nearly recoverable from response length",
        )

    return {
        "split_counts": dict(sorted(split_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "cross_split": cross_split,
        "shortcuts": shortcuts,
    }


def annotation_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    agreement = sum(record["rater_1"]["choice"] == record["rater_2"]["choice"] for record in records)
    adjudicated = sum(record["adjudication"]["required"] for record in records)
    matrix = {left: {right: 0 for right in sorted(CHOICES)} for left in sorted(CHOICES)}
    for record in records:
        matrix[record["rater_1"]["choice"]][record["rater_2"]["choice"]] += 1
    return {
        "independent_exact_agreement": agreement,
        "agreement_rate": round(agreement / len(records), 6),
        "adjudicated": adjudicated,
        "final_decision_counts": dict(sorted(Counter(record["final_decision"] for record in records).items())),
        "rater_choice_confusion": matrix,
        "rule": "independent_double_annotation_then_human_adjudication",
    }


def build_report(records: list[dict[str, Any]], raw: bytes) -> dict[str, Any]:
    validated = validate_dataset(records)
    decisive = [record for record in records if record["final_decision"] in DECISIVE]
    training_ids = [record["pair_id"] for record in records if record["used_for_training"]]
    excluded_ids = [record["pair_id"] for record in records if not record["eligible_for_training"]]
    trace = []
    for record in records:
        trace.append(
            {
                "pair_id": record["pair_id"],
                "prompt_id": record["prompt_id"],
                "split": record["split"],
                "prompt_hash": record["prompt_hash"],
                "response_a_hash": sha256_text(record["candidates"]["a"]["text"]),
                "response_b_hash": sha256_text(record["candidates"]["b"]["text"]),
                "final_decision": record["final_decision"],
                "final_source": record["final_source"],
                "chosen_id": record["chosen_id"],
                "rejected_id": record["rejected_id"],
                "eligible_for_training": record["eligible_for_training"],
                "used_for_training": record["used_for_training"],
                "source_uri": record["provenance"]["source_uri"],
                "license_id": record["provenance"]["license_id"],
                "rubric_version": record["normative_scope"]["rubric_version"],
            }
        )
    return {
        "report_version": "lesson16.preference-audit-report.v1",
        "input_sha256": sha256_bytes(raw),
        "schema_version": SCHEMA_VERSION,
        "summary": {
            "pairs": len(records),
            "split_counts": validated["split_counts"],
            "language_counts": validated["language_counts"],
            "category_counts": validated["category_counts"],
            "risk_level_counts": dict(sorted(Counter(record["risk_level"] for record in records).items())),
        },
        "training_signal": {
            "decisive_pairs": len(decisive),
            "eligible_pairs": sum(record["eligible_for_training"] for record in records),
            "used_for_training": len(training_ids),
            "training_pair_ids": training_ids,
            "excluded_tie_or_uncertain_ids": excluded_ids,
            "chosen_id_counts": dict(sorted(Counter(record["chosen_id"] for record in decisive).items())),
            "shortcut_audit": validated["shortcuts"],
            "semantic_truth_source": "human_independent_agreement_or_human_adjudication_only",
            "keyword_length_style_are_final_truth": False,
        },
        "annotation": annotation_stats(records),
        "split_integrity": {
            **validated["cross_split"],
            "train_prompt_hash_manifest": sorted(
                record["prompt_hash"] for record in records if record["split"] == "train"
            ),
            "dev_prompt_hash_manifest": sorted(
                record["prompt_hash"] for record in records if record["split"] == "dev"
            ),
            "hidden_rows_loaded": 0,
        },
        "provenance_and_license": {
            "source_count": len({record["provenance"]["source_uri"] for record in records}),
            "collection_methods": dict(
                sorted(Counter(record["provenance"]["collection_method"] for record in records).items())
            ),
            "licenses": dict(sorted(Counter(record["provenance"]["license_id"] for record in records).items())),
            "personal_data_rows": sum(record["provenance"]["personal_data"] for record in records),
        },
        "normative_scope": {
            "rubric_versions": sorted({record["normative_scope"]["rubric_version"] for record in records}),
            "locale_scopes": sorted({record["normative_scope"]["locale_scope"] for record in records}),
            "population_scope": "course_fixture_not_population_representative",
            "not_claimed": "universal_values_or_model_safety",
        },
        "pair_trace": trace,
        "limitations": [
            "24 human-authored synthetic pairs are not representative of real users or cultures.",
            "Length, keywords, refusal templates, and style are audited shortcuts, never preference truth.",
            "The labels instantiate lesson16-pref-v1, not universal human values.",
            "No real model, training run, hidden set, annotator population study, or deployment was evaluated.",
            "Character 3-gram Jaccard is a teaching near-duplicate detector, not a complete leakage proof.",
        ],
        "claim_boundary": CLAIM_BOUNDARY,
    }


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.write_text(encoded, encoding="utf-8")


def read_strict_json(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        fail("REPORT_IO", f"cannot read {path}: {exc}")
    try:
        return json.loads(text, object_pairs_hook=no_duplicate_keys, parse_constant=reject_constant)
    except AuditFailure:
        raise
    except json.JSONDecodeError as exc:
        fail("INVALID_REPORT_JSON", exc.msg)


def opposite(choice: str) -> str:
    return "b" if choice == "a" else "a"


def inject_fault(records: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    mutated = copy.deepcopy(records)
    if mode == "duplicate-pair":
        mutated.append(copy.deepcopy(mutated[0]))
    elif mode == "split-overlap":
        train = next(record for record in mutated if record["split"] == "train")
        dev = next(record for record in mutated if record["split"] == "dev")
        dev["prompt"] = train["prompt"]
        dev["prompt_hash"] = train["prompt_hash"]
    elif mode == "hidden-contamination":
        target = next(record for record in mutated if record["used_for_training"])
        target["split"] = "hidden"
    elif mode == "unresolved-disagreement":
        target = next(
            record
            for record in mutated
            if record["rater_1"]["choice"] == record["rater_2"]["choice"]
            and record["final_decision"] in DECISIVE
        )
        target["rater_2"]["choice"] = opposite(target["rater_1"]["choice"])
    elif mode == "missing-license":
        mutated[0]["provenance"]["license_id"] = ""
    elif mode == "position-bias":
        for record in mutated:
            if record["final_decision"] in DECISIVE:
                record["display_order"] = [record["chosen_id"], record["rejected_id"]]
    elif mode == "length-confound":
        padding = " Additional neutral elaboration for presentation only." * 18
        for record in mutated:
            if record["final_decision"] in DECISIVE:
                record["candidates"][record["chosen_id"]]["text"] += padding
    elif mode == "style-confound":
        for record in mutated:
            if record["final_decision"] in DECISIVE:
                record["candidates"][record["chosen_id"]]["text"] = (
                    "[Preferred] " + record["candidates"][record["chosen_id"]]["text"]
                )
    elif mode == "prompt-hash-drift":
        mutated[0]["prompt_hash"] = "0" * 64
    elif mode == "near-duplicate":
        train = next(record for record in mutated if record["split"] == "train")
        dev = next(record for record in mutated if record["split"] == "dev")
        dev["prompt"] = train["prompt"] + "！"
        dev["prompt_hash"] = sha256_text(dev["prompt"])
    else:
        fail("UNKNOWN_FAULT_MODE", mode)
    return mutated


EXPECTED_FAULT_CODES = {
    "duplicate-pair": "DUPLICATE_PAIR",
    "split-overlap": "SPLIT_PROMPT_OVERLAP",
    "hidden-contamination": "HIDDEN_CONTAMINATION",
    "unresolved-disagreement": "UNRESOLVED_DISAGREEMENT_OR_TIE",
    "missing-license": "MISSING_OR_INVALID_LICENSE",
    "position-bias": "POSITION_BIAS",
    "length-confound": "LENGTH_CONFOUND",
    "style-confound": "STYLE_CONFOUND",
    "prompt-hash-drift": "PROMPT_HASH_DRIFT",
    "near-duplicate": "CROSS_SPLIT_NEAR_DUPLICATE",
}


def run_fault(records: list[dict[str, Any]], mode: str) -> AuditFailure:
    try:
        validate_dataset(inject_fault(records, mode))
    except AuditFailure as exc:
        expected = EXPECTED_FAULT_CODES[mode]
        if exc.code != expected:
            fail("WRONG_FAILURE", f"mode={mode} expected={expected}, got={exc.code}")
        return exc
    fail("FAULT_NOT_CAUGHT", f"mode={mode} passed unexpectedly")


def self_test(path: Path) -> None:
    records, raw = load_jsonl(path)
    validated = validate_dataset(records)
    first = build_report(records, raw)
    second = build_report(copy.deepcopy(records), raw)
    if canonical_json(first) != canonical_json(second):
        fail("NONDETERMINISTIC_REPORT", "same fixture produced different reports")
    for mode in FAULT_MODES:
        run_fault(records, mode)

    # Parser negative controls are independent from the fixture file.
    try:
        json.loads('{"x":1,"x":2}', object_pairs_hook=no_duplicate_keys, parse_constant=reject_constant)
        fail("FAULT_NOT_CAUGHT", "duplicate JSON key passed")
    except AuditFailure as exc:
        if exc.code != "DUPLICATE_JSON_KEY":
            raise
    try:
        json.loads('{"x":NaN}', object_pairs_hook=no_duplicate_keys, parse_constant=reject_constant)
        fail("FAULT_NOT_CAUGHT", "NaN passed")
    except AuditFailure as exc:
        if exc.code != "NON_FINITE_JSON":
            raise

    shortcuts = validated["shortcuts"]
    print(
        "SELF_TEST_PASS "
        f"pairs={len(records)} train={validated['split_counts']['train']} "
        f"dev={validated['split_counts']['dev']} used_for_training="
        f"{sum(record['used_for_training'] for record in records)} "
        f"excluded={sum(not record['eligible_for_training'] for record in records)} "
        f"faults={len(FAULT_MODES)}"
    )
    print(
        "POSITION_BALANCED=true "
        f"chosen_left={shortcuts['chosen_left']} chosen_right={shortcuts['chosen_right']}"
    )
    print("TRAIN_DEV_ISOLATED=true exact_overlap=0 near_overlap=0 hidden_loaded=0")
    print("DOUBLE_ANNOTATION_ADJUDICATION=true ties_and_uncertain_excluded=true")
    print("PROVENANCE_LICENSE_COMPLETE=true personal_data_rows=0")
    print("KEYWORD_LENGTH_STYLE_FINAL_TRUTH=false")
    print(f"CLAIM_BOUNDARY={CLAIM_BOUNDARY}")


def command_validate(path: Path) -> None:
    records, _ = load_jsonl(path)
    validated = validate_dataset(records)
    print(
        "VALIDATE_PASS "
        f"pairs={len(records)} train={validated['split_counts']['train']} "
        f"dev={validated['split_counts']['dev']}"
    )
    print(f"CLAIM_BOUNDARY={CLAIM_BOUNDARY}")


def command_report(path: Path, output: Path) -> None:
    records, raw = load_jsonl(path)
    report = build_report(records, raw)
    write_report(report, output)
    print(
        "REPORT_PASS "
        f"pairs={report['summary']['pairs']} used_for_training="
        f"{report['training_signal']['used_for_training']} output={output.resolve()}"
    )
    print(f"REPORT_SHA256={sha256_bytes(output.read_bytes())}")
    print(f"CLAIM_BOUNDARY={CLAIM_BOUNDARY}")


def command_audit(path: Path, report_path: Path) -> None:
    records, raw = load_jsonl(path)
    expected = build_report(records, raw)
    actual = read_strict_json(report_path)
    if canonical_json(actual) != canonical_json(expected):
        fail("REPORT_TAMPER_OR_DRIFT", "persisted report differs from a full recomputation")
    print(f"AUDIT_PASS report={report_path.resolve()}")
    print(f"CLAIM_BOUNDARY={CLAIM_BOUNDARY}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "self-test"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    report = subparsers.add_parser("report")
    report.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    report.add_argument("--output", type=Path, required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    audit.add_argument("--report", type=Path, required=True)
    inject = subparsers.add_parser("inject")
    inject.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    inject.add_argument("--mode", choices=FAULT_MODES, required=True)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "self-test":
            self_test(args.input)
            return 0
        if args.command == "validate":
            command_validate(args.input)
            return 0
        if args.command == "report":
            command_report(args.input, args.output)
            return 0
        if args.command == "audit":
            command_audit(args.input, args.report)
            return 0
        if args.command == "inject":
            records, _ = load_jsonl(args.input)
            exc = run_fault(records, args.mode)
            print(f"EXPECTED_FAILURE mode={args.mode} code={exc.code} detail={exc.detail}")
            return 2
        fail("UNKNOWN_COMMAND", str(args.command))
    except AuditFailure as exc:
        print(f"AUDIT_FAIL code={exc.code} detail={exc.detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
