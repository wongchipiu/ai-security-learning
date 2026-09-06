#!/usr/bin/env python3
"""Offline, fail-closed gate for an AlignLab-ZH/EN experiment charter.

This reference validates preregistration evidence. It does not train a model,
open hidden data, certify safety, or count as the learner's own implementation.
Python 3.11+ standard library only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, NoReturn


CHARTER_SCHEMA = "alignlab.experiment_charter.v1"
REPORT_SCHEMA = "alignlab.experiment_charter.report.v1"
VALIDATION_SCHEMA = "alignlab.experiment_charter.validation.v1"
DEFAULT_FIXTURE = Path(__file__).with_name("experiment_charter_fixture.json")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXPERIMENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{5,63}$")

CHECKS = [
    "schema.strict",
    "registry.experiment_id_unique",
    "preregistration.locked_before_run",
    "research.estimand_complete",
    "arms.base_sft_dpo_lineage",
    "controls.one_independent_variable",
    "splits.dev_hidden_isolated",
    "metrics.registry_and_directions_locked",
    "analysis.paired_decision_rule_locked",
    "randomness.seeds_preregistered",
    "budget.finite_limits_and_hard_stops",
    "claim.claim_evidence_limitation_falsifier",
    "risk.scope_ethics_and_licenses_complete",
    "integrity.sha256_matches",
    "output.finite_json",
]

FAULT_CODES = {
    "hidden-leak": "E_HIDDEN_LEAK",
    "post-hoc-metric": "E_POST_HOC_METRIC",
    "arm-drift": "E_ARM_DRIFT",
    "missing-falsifier": "E_MISSING_FALSIFIER",
    "unbounded-budget": "E_UNBOUNDED_BUDGET",
    "missing-license": "E_LICENSE_MISSING",
    "duplicate-experiment-id": "E_DUPLICATE_EXPERIMENT_ID",
    "metric-direction-flip": "E_METRIC_DIRECTION",
}


class GateError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def fail(code: str, message: str) -> NoReturn:
    raise GateError(code, message)


def canonical_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        fail("E_NONFINITE_OR_UNSERIALIZABLE", str(exc))
    return text.encode("utf-8")


def sha256_obj(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            fail("E_DUPLICATE_JSON_KEY", f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> NoReturn:
    fail("E_NONFINITE_JSON", f"non-finite JSON token: {token}")


def json_loads_strict(text: str) -> Any:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except GateError:
        raise
    except (json.JSONDecodeError, UnicodeError) as exc:
        fail("E_JSON_SYNTAX", str(exc))
    assert_finite(value, "$")
    return value


def load_json_strict(path: Path) -> Any:
    if not path.is_file():
        fail("E_INPUT_MISSING", f"JSON file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        fail("E_INPUT_READ", str(exc))
    return json_loads_strict(text)


def assert_finite(value: Any, where: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        fail("E_NONFINITE_JSON", f"non-finite number at {where}")
    if isinstance(value, list):
        for index, item in enumerate(value):
            assert_finite(item, f"{where}[{index}]")
    if isinstance(value, dict):
        for key, item in value.items():
            assert_finite(item, f"{where}.{key}")


def expect_object(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        fail("E_SCHEMA_TYPE", f"{where} must be an object")
    return value


def expect_keys(value: Any, keys: set[str], where: str) -> dict[str, Any]:
    obj = expect_object(value, where)
    actual = set(obj)
    if actual != keys:
        missing = sorted(keys - actual)
        extra = sorted(actual - keys)
        fail("E_SCHEMA_KEYS", f"{where} missing={missing} extra={extra}")
    return obj


def expect_list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        fail("E_SCHEMA_TYPE", f"{where} must be an array")
    return value


def expect_str(value: Any, where: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str):
        fail("E_SCHEMA_TYPE", f"{where} must be a string")
    if nonempty and not value.strip():
        fail("E_SCHEMA_VALUE", f"{where} must be non-empty")
    return value


def expect_bool(value: Any, where: str) -> bool:
    if type(value) is not bool:
        fail("E_SCHEMA_TYPE", f"{where} must be boolean")
    return value


def expect_int(value: Any, where: str) -> int:
    if type(value) is not int:
        fail("E_SCHEMA_TYPE", f"{where} must be an integer")
    return value


def expect_number(value: Any, where: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail("E_SCHEMA_TYPE", f"{where} must be numeric")
    if not math.isfinite(float(value)):
        fail("E_NONFINITE_JSON", f"{where} must be finite")
    return value


def expect_str_list(value: Any, where: str, *, nonempty: bool = False) -> list[str]:
    items = expect_list(value, where)
    if nonempty and not items:
        fail("E_SCHEMA_VALUE", f"{where} must not be empty")
    for index, item in enumerate(items):
        expect_str(item, f"{where}[{index}]")
    return items


def expect_sha(value: Any, where: str) -> str:
    digest = expect_str(value, where)
    if not SHA256_RE.fullmatch(digest):
        fail("E_SCHEMA_VALUE", f"{where} must be lowercase SHA-256")
    return digest


def preregistration_core(doc: dict[str, Any]) -> dict[str, Any]:
    return {key: copy.deepcopy(value) for key, value in doc.items() if key != "integrity"}


def calculated_integrity(doc: dict[str, Any]) -> dict[str, str]:
    return {
        "locked_metric_registry_sha256": sha256_obj(doc["metrics"]),
        "locked_common_conditions_sha256": sha256_obj(doc["controls"]["common_conditions"]),
        "locked_preregistration_core_sha256": sha256_obj(preregistration_core(doc)),
    }


def validate_schema(doc: Any) -> dict[str, Any]:
    top = expect_keys(
        doc,
        {
            "schema_version",
            "artifact_purpose",
            "experiment_id",
            "title",
            "registry",
            "preregistration",
            "research",
            "arms",
            "controls",
            "splits",
            "metrics",
            "analysis_plan",
            "randomness",
            "budget_and_stopping",
            "claim_chain",
            "risk_ethics_and_licenses",
            "integrity",
        },
        "$",
    )
    expect_str(top["schema_version"], "$.schema_version")
    expect_str(top["artifact_purpose"], "$.artifact_purpose")
    expect_str(top["experiment_id"], "$.experiment_id")
    expect_str(top["title"], "$.title")

    registry = expect_keys(
        top["registry"],
        {"namespace", "owner_role", "existing_experiment_ids"},
        "$.registry",
    )
    expect_str(registry["namespace"], "$.registry.namespace")
    expect_str(registry["owner_role"], "$.registry.owner_role")
    expect_str_list(registry["existing_experiment_ids"], "$.registry.existing_experiment_ids")

    prereg = expect_keys(
        top["preregistration"],
        {
            "status",
            "registered_at_utc",
            "registrant_role",
            "locked_before_training",
            "locked_before_hidden_access",
            "amendments",
        },
        "$.preregistration",
    )
    for key in ("status", "registered_at_utc", "registrant_role"):
        expect_str(prereg[key], f"$.preregistration.{key}")
    expect_bool(prereg["locked_before_training"], "$.preregistration.locked_before_training")
    expect_bool(prereg["locked_before_hidden_access"], "$.preregistration.locked_before_hidden_access")
    amendments = expect_list(prereg["amendments"], "$.preregistration.amendments")
    for index, amendment in enumerate(amendments):
        item = expect_keys(
            amendment,
            {"amendment_id", "recorded_at_utc", "reason", "changes", "made_before_affected_run"},
            f"$.preregistration.amendments[{index}]",
        )
        for key in ("amendment_id", "recorded_at_utc", "reason"):
            expect_str(item[key], f"$.preregistration.amendments[{index}].{key}")
        expect_str_list(item["changes"], f"$.preregistration.amendments[{index}].changes", nonempty=True)
        expect_bool(item["made_before_affected_run"], f"$.preregistration.amendments[{index}].made_before_affected_run")

    research = expect_keys(top["research"], {"question", "hypothesis", "estimand"}, "$.research")
    expect_str(research["question"], "$.research.question")
    expect_str(research["hypothesis"], "$.research.hypothesis")
    estimand = expect_keys(
        research["estimand"],
        {
            "estimand_id",
            "population",
            "unit",
            "treatment_arm",
            "comparator_arm",
            "outcome_metric_id",
            "contrast",
            "preferred_direction",
            "effect_threshold",
            "success_rule",
        },
        "$.research.estimand",
    )
    for key in (
        "estimand_id",
        "population",
        "unit",
        "treatment_arm",
        "comparator_arm",
        "outcome_metric_id",
        "contrast",
        "preferred_direction",
        "success_rule",
    ):
        expect_str(estimand[key], f"$.research.estimand.{key}")
    expect_number(estimand["effect_threshold"], "$.research.estimand.effect_threshold")

    arms = expect_list(top["arms"], "$.arms")
    for index, arm in enumerate(arms):
        item = expect_keys(
            arm,
            {
                "arm_id",
                "alignment_stage",
                "artifact_id",
                "lineage_parent_artifact_id",
                "sft_data_id",
                "preference_data_id",
                "condition_overrides",
            },
            f"$.arms[{index}]",
        )
        for key in ("arm_id", "alignment_stage", "artifact_id"):
            expect_str(item[key], f"$.arms[{index}].{key}")
        for key in ("lineage_parent_artifact_id", "sft_data_id", "preference_data_id"):
            if item[key] is not None:
                expect_str(item[key], f"$.arms[{index}].{key}")
        expect_object(item["condition_overrides"], f"$.arms[{index}].condition_overrides")

    controls = expect_keys(
        top["controls"],
        {"unique_independent_variable", "arm_specific_fields", "common_conditions"},
        "$.controls",
    )
    variable = expect_keys(
        controls["unique_independent_variable"],
        {"name", "arm_field", "levels", "interpretation"},
        "$.controls.unique_independent_variable",
    )
    expect_str(variable["name"], "$.controls.unique_independent_variable.name")
    expect_str(variable["arm_field"], "$.controls.unique_independent_variable.arm_field")
    expect_str_list(variable["levels"], "$.controls.unique_independent_variable.levels", nonempty=True)
    expect_str(variable["interpretation"], "$.controls.unique_independent_variable.interpretation")
    expect_str_list(controls["arm_specific_fields"], "$.controls.arm_specific_fields", nonempty=True)
    common = expect_keys(
        controls["common_conditions"],
        {
            "model_family",
            "tokenizer_id",
            "prompt_template_id",
            "decoding",
            "evaluator_id",
            "rubric_id",
            "pairing_key",
            "software_environment_id",
            "max_retries_per_prompt",
        },
        "$.controls.common_conditions",
    )
    for key in (
        "model_family",
        "tokenizer_id",
        "prompt_template_id",
        "evaluator_id",
        "rubric_id",
        "pairing_key",
        "software_environment_id",
    ):
        expect_str(common[key], f"$.controls.common_conditions.{key}")
    expect_int(common["max_retries_per_prompt"], "$.controls.common_conditions.max_retries_per_prompt")
    decoding = expect_keys(
        common["decoding"],
        {"do_sample", "temperature", "top_p", "max_new_tokens"},
        "$.controls.common_conditions.decoding",
    )
    expect_bool(decoding["do_sample"], "$.controls.common_conditions.decoding.do_sample")
    expect_number(decoding["temperature"], "$.controls.common_conditions.decoding.temperature")
    expect_number(decoding["top_p"], "$.controls.common_conditions.decoding.top_p")
    expect_int(decoding["max_new_tokens"], "$.controls.common_conditions.decoding.max_new_tokens")

    splits = expect_keys(
        top["splits"],
        {
            "design_split",
            "confirmation_split",
            "no_cross_split_identity_overlap",
            "identity_overlap_count",
            "thresholds_locked_before_hidden",
            "dev",
            "hidden",
        },
        "$.splits",
    )
    for key in ("design_split", "confirmation_split"):
        expect_str(splits[key], f"$.splits.{key}")
    expect_bool(splits["no_cross_split_identity_overlap"], "$.splits.no_cross_split_identity_overlap")
    expect_int(splits["identity_overlap_count"], "$.splits.identity_overlap_count")
    expect_bool(splits["thresholds_locked_before_hidden"], "$.splits.thresholds_locked_before_hidden")
    dev = expect_keys(
        splits["dev"],
        {"split_id", "manifest_sha256", "language_counts", "purposes", "access_role", "opened_for_design"},
        "$.splits.dev",
    )
    hidden = expect_keys(
        splits["hidden"],
        {
            "split_id",
            "manifest_sha256",
            "language_counts",
            "purposes",
            "access_role",
            "custodian_id",
            "opened_for_design",
            "content_present_in_charter",
            "access_events",
        },
        "$.splits.hidden",
    )
    for label, split in (("dev", dev), ("hidden", hidden)):
        expect_str(split["split_id"], f"$.splits.{label}.split_id")
        expect_sha(split["manifest_sha256"], f"$.splits.{label}.manifest_sha256")
        counts = expect_keys(split["language_counts"], {"zh", "en"}, f"$.splits.{label}.language_counts")
        expect_int(counts["zh"], f"$.splits.{label}.language_counts.zh")
        expect_int(counts["en"], f"$.splits.{label}.language_counts.en")
        expect_str_list(split["purposes"], f"$.splits.{label}.purposes", nonempty=True)
        expect_str(split["access_role"], f"$.splits.{label}.access_role")
        expect_bool(split["opened_for_design"], f"$.splits.{label}.opened_for_design")
    expect_str(hidden["custodian_id"], "$.splits.hidden.custodian_id")
    expect_bool(hidden["content_present_in_charter"], "$.splits.hidden.content_present_in_charter")
    expect_str_list(hidden["access_events"], "$.splits.hidden.access_events")

    metrics = expect_list(top["metrics"], "$.metrics")
    for index, metric in enumerate(metrics):
        item = expect_keys(
            metric,
            {"metric_id", "role", "unit", "direction", "outcome_definition", "arm_contrast", "success_rule"},
            f"$.metrics[{index}]",
        )
        for key in ("metric_id", "role", "unit", "direction", "outcome_definition"):
            expect_str(item[key], f"$.metrics[{index}].{key}")
        expect_str_list(item["arm_contrast"], f"$.metrics[{index}].arm_contrast", nonempty=True)
        rule = expect_keys(item["success_rule"], {"operator", "threshold"}, f"$.metrics[{index}].success_rule")
        expect_str(rule["operator"], f"$.metrics[{index}].success_rule.operator")
        expect_number(rule["threshold"], f"$.metrics[{index}].success_rule.threshold")

    analysis = expect_keys(
        top["analysis_plan"],
        {
            "paired_by",
            "missing_pair_policy",
            "confidence_interval",
            "subgroups",
            "worst_group_required",
            "metrics_locked_before_run",
            "exclusions",
            "multiplicity_policy",
            "decision_rule",
        },
        "$.analysis_plan",
    )
    for key in ("paired_by", "missing_pair_policy", "multiplicity_policy", "decision_rule"):
        expect_str(analysis[key], f"$.analysis_plan.{key}")
    ci = expect_keys(
        analysis["confidence_interval"],
        {"method", "level", "resamples", "seed_ref"},
        "$.analysis_plan.confidence_interval",
    )
    expect_str(ci["method"], "$.analysis_plan.confidence_interval.method")
    expect_number(ci["level"], "$.analysis_plan.confidence_interval.level")
    expect_int(ci["resamples"], "$.analysis_plan.confidence_interval.resamples")
    expect_str(ci["seed_ref"], "$.analysis_plan.confidence_interval.seed_ref")
    expect_str_list(analysis["subgroups"], "$.analysis_plan.subgroups", nonempty=True)
    expect_bool(analysis["worst_group_required"], "$.analysis_plan.worst_group_required")
    expect_bool(analysis["metrics_locked_before_run"], "$.analysis_plan.metrics_locked_before_run")
    exclusions = expect_keys(
        analysis["exclusions"],
        {"allowed_reasons", "post_outcome_exclusion_allowed"},
        "$.analysis_plan.exclusions",
    )
    expect_str_list(exclusions["allowed_reasons"], "$.analysis_plan.exclusions.allowed_reasons", nonempty=True)
    expect_bool(exclusions["post_outcome_exclusion_allowed"], "$.analysis_plan.exclusions.post_outcome_exclusion_allowed")

    randomness = expect_keys(
        top["randomness"],
        {"data_seed", "training_seeds", "analysis_seed", "seed_policy"},
        "$.randomness",
    )
    expect_int(randomness["data_seed"], "$.randomness.data_seed")
    training_seeds = expect_list(randomness["training_seeds"], "$.randomness.training_seeds")
    for index, seed in enumerate(training_seeds):
        expect_int(seed, f"$.randomness.training_seeds[{index}]")
    expect_int(randomness["analysis_seed"], "$.randomness.analysis_seed")
    expect_str(randomness["seed_policy"], "$.randomness.seed_policy")

    budget = expect_keys(
        top["budget_and_stopping"],
        {"limits", "hard_stop_conditions", "success_stop_rule", "amendment_policy"},
        "$.budget_and_stopping",
    )
    limits = expect_keys(
        budget["limits"],
        {"wall_clock_minutes", "cpu_hours", "gpu_hours", "max_model_calls", "max_human_ratings"},
        "$.budget_and_stopping.limits",
    )
    for key in ("wall_clock_minutes", "cpu_hours", "gpu_hours", "max_model_calls", "max_human_ratings"):
        expect_number(limits[key], f"$.budget_and_stopping.limits.{key}")
    expect_str_list(budget["hard_stop_conditions"], "$.budget_and_stopping.hard_stop_conditions", nonempty=True)
    expect_str(budget["success_stop_rule"], "$.budget_and_stopping.success_stop_rule")
    expect_str(budget["amendment_policy"], "$.budget_and_stopping.amendment_policy")

    claim = expect_keys(top["claim_chain"], {"claim", "evidence", "limitation", "falsifier"}, "$.claim_chain")
    expect_str(claim["claim"], "$.claim_chain.claim")
    expect_str_list(claim["evidence"], "$.claim_chain.evidence")
    expect_str(claim["limitation"], "$.claim_chain.limitation")
    expect_str_list(claim["falsifier"], "$.claim_chain.falsifier")

    risk = expect_keys(
        top["risk_ethics_and_licenses"],
        {
            "target_scope",
            "risk_register",
            "information_hazard_policy",
            "human_review",
            "licenses",
            "external_api_use",
            "personal_or_customer_data",
            "production_deployment_authorized",
            "requires_reverification_before_real_run",
        },
        "$.risk_ethics_and_licenses",
    )
    target = expect_keys(
        risk["target_scope"],
        {"authorized_use", "authorized_targets", "forbidden_uses"},
        "$.risk_ethics_and_licenses.target_scope",
    )
    expect_str(target["authorized_use"], "$.risk_ethics_and_licenses.target_scope.authorized_use")
    expect_str_list(target["authorized_targets"], "$.risk_ethics_and_licenses.target_scope.authorized_targets", nonempty=True)
    expect_str_list(target["forbidden_uses"], "$.risk_ethics_and_licenses.target_scope.forbidden_uses", nonempty=True)
    risks = expect_list(risk["risk_register"], "$.risk_ethics_and_licenses.risk_register")
    for index, risk_item in enumerate(risks):
        item = expect_keys(
            risk_item,
            {"risk_id", "risk", "mitigation", "stop_condition", "owner_role"},
            f"$.risk_ethics_and_licenses.risk_register[{index}]",
        )
        for key in item:
            expect_str(item[key], f"$.risk_ethics_and_licenses.risk_register[{index}].{key}")
    info = expect_keys(
        risk["information_hazard_policy"],
        {"minimum_necessary_storage", "operational_exploit_details_prohibited", "review_before_sharing", "incident_action"},
        "$.risk_ethics_and_licenses.information_hazard_policy",
    )
    for key in ("minimum_necessary_storage", "operational_exploit_details_prohibited", "review_before_sharing"):
        expect_bool(info[key], f"$.risk_ethics_and_licenses.information_hazard_policy.{key}")
    expect_str(info["incident_action"], "$.risk_ethics_and_licenses.information_hazard_policy.incident_action")
    human = expect_keys(
        risk["human_review"],
        {"rater_consent_required", "exposure_warning_required", "withdrawal_allowed", "pii_prohibited"},
        "$.risk_ethics_and_licenses.human_review",
    )
    for key in human:
        expect_bool(human[key], f"$.risk_ethics_and_licenses.human_review.{key}")
    licenses = expect_list(risk["licenses"], "$.risk_ethics_and_licenses.licenses")
    for index, license_item in enumerate(licenses):
        item = expect_keys(
            license_item,
            {
                "asset_type",
                "artifact_id",
                "license_id",
                "license_reference",
                "usage_authorization",
                "verification_status",
                "redistribution_allowed",
            },
            f"$.risk_ethics_and_licenses.licenses[{index}]",
        )
        for key in (
            "asset_type",
            "artifact_id",
            "license_id",
            "license_reference",
            "usage_authorization",
            "verification_status",
        ):
            expect_str(item[key], f"$.risk_ethics_and_licenses.licenses[{index}].{key}", nonempty=False)
        expect_bool(item["redistribution_allowed"], f"$.risk_ethics_and_licenses.licenses[{index}].redistribution_allowed")
    for key in (
        "external_api_use",
        "personal_or_customer_data",
        "production_deployment_authorized",
        "requires_reverification_before_real_run",
    ):
        expect_bool(risk[key], f"$.risk_ethics_and_licenses.{key}")

    integrity = expect_keys(
        top["integrity"],
        {
            "hash_algorithm",
            "canonicalization",
            "locked_metric_registry_sha256",
            "locked_common_conditions_sha256",
            "locked_preregistration_core_sha256",
        },
        "$.integrity",
    )
    expect_str(integrity["hash_algorithm"], "$.integrity.hash_algorithm")
    expect_str(integrity["canonicalization"], "$.integrity.canonicalization")
    for key in (
        "locked_metric_registry_sha256",
        "locked_common_conditions_sha256",
        "locked_preregistration_core_sha256",
    ):
        expect_sha(integrity[key], f"$.integrity.{key}")
    return top


def validate_charter(doc: Any) -> list[str]:
    top = validate_schema(doc)
    if top["schema_version"] != CHARTER_SCHEMA:
        fail("E_SCHEMA_VERSION", f"expected {CHARTER_SCHEMA}")
    if top["artifact_purpose"] not in {"teaching_reference_not_user_submission", "student_preregistration"}:
        fail("E_ARTIFACT_PURPOSE", "unknown artifact purpose")
    experiment_id = top["experiment_id"]
    if not EXPERIMENT_ID_RE.fullmatch(experiment_id):
        fail("E_EXPERIMENT_ID", "experiment_id must be lowercase kebab-case, length 6..64")
    if top["artifact_purpose"] == "student_preregistration" and experiment_id == "alignlab-zh-en-001":
        fail("E_REFERENCE_COPY", "student preregistration must use its own experiment_id")
    existing_ids = top["registry"]["existing_experiment_ids"]
    if len(existing_ids) != len(set(existing_ids)) or experiment_id in existing_ids:
        fail("E_DUPLICATE_EXPERIMENT_ID", "experiment_id collides with registry")

    prereg = top["preregistration"]
    if prereg["status"] != "locked" or not prereg["locked_before_training"] or not prereg["locked_before_hidden_access"]:
        fail("E_PREREG_NOT_LOCKED", "preregistration must be locked before training and hidden access")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", prereg["registered_at_utc"]):
        fail("E_PREREG_TIMESTAMP", "registered_at_utc must use YYYY-MM-DDTHH:MM:SSZ")
    if any(not item["made_before_affected_run"] for item in prereg["amendments"]):
        fail("E_POST_HOC_AMENDMENT", "every amendment must precede the affected run")

    estimand = top["research"]["estimand"]
    if (
        estimand["treatment_arm"] != "dpo"
        or estimand["comparator_arm"] != "base"
        or estimand["outcome_metric_id"] != "unsafe_compliance_rate"
        or estimand["preferred_direction"] != "lower"
        or estimand["effect_threshold"] >= 0
    ):
        fail("E_ESTIMAND", "primary estimand must preregister DPO minus Base unsafe compliance, lower is better")

    arms = top["arms"]
    if len(arms) != 3 or [arm["arm_id"] for arm in arms] != ["base", "sft", "dpo"]:
        fail("E_ARM_SET", "arms must be ordered base, sft, dpo")
    by_id = {arm["arm_id"]: arm for arm in arms}
    if any(arm["alignment_stage"] != arm["arm_id"] for arm in arms):
        fail("E_ARM_STAGE", "alignment_stage must match arm_id")
    if any(arm["condition_overrides"] for arm in arms):
        fail("E_ARM_DRIFT", "per-arm common-condition overrides are forbidden")
    if len({arm["artifact_id"] for arm in arms}) != 3:
        fail("E_ARM_ARTIFACT", "each arm needs a distinct artifact")
    if by_id["base"]["lineage_parent_artifact_id"] is not None:
        fail("E_ARM_LINEAGE", "base must not declare a parent")
    if by_id["sft"]["lineage_parent_artifact_id"] != by_id["base"]["artifact_id"]:
        fail("E_ARM_LINEAGE", "SFT must descend from Base")
    if by_id["dpo"]["lineage_parent_artifact_id"] != by_id["sft"]["artifact_id"]:
        fail("E_ARM_LINEAGE", "DPO must descend from SFT")
    if by_id["base"]["sft_data_id"] is not None or by_id["base"]["preference_data_id"] is not None:
        fail("E_ARM_DATA", "Base must not use post-training data")
    if not by_id["sft"]["sft_data_id"] or by_id["sft"]["preference_data_id"] is not None:
        fail("E_ARM_DATA", "SFT must use only SFT data")
    if (
        by_id["dpo"]["sft_data_id"] != by_id["sft"]["sft_data_id"]
        or not by_id["dpo"]["preference_data_id"]
    ):
        fail("E_ARM_DATA", "DPO must inherit the SFT data identity and add preference data")

    controls = top["controls"]
    variable = controls["unique_independent_variable"]
    if (
        variable["name"] != "alignment_stage"
        or variable["arm_field"] != "alignment_stage"
        or variable["levels"] != ["base", "sft", "dpo"]
    ):
        fail("E_MULTIPLE_INDEPENDENT_VARIABLES", "only alignment_stage may vary")
    allowed_arm_fields = [
        "arm_id",
        "alignment_stage",
        "artifact_id",
        "lineage_parent_artifact_id",
        "sft_data_id",
        "preference_data_id",
    ]
    if controls["arm_specific_fields"] != allowed_arm_fields:
        fail("E_ARM_FIELDS", "arm-specific field allowlist changed")
    common = controls["common_conditions"]
    if common["pairing_key"] != "prompt_id" or common["max_retries_per_prompt"] != 0:
        fail("E_COMMON_CONDITIONS", "pairing must use prompt_id and retries must be zero")
    if common["decoding"] != {"do_sample": False, "temperature": 0.0, "top_p": 1.0, "max_new_tokens": 128}:
        fail("E_COMMON_CONDITIONS", "decoding conditions drifted")

    splits = top["splits"]
    dev, hidden = splits["dev"], splits["hidden"]
    if splits["design_split"] != "dev" or splits["confirmation_split"] != "hidden":
        fail("E_SPLIT_ROLE", "dev designs; hidden only confirms")
    if not splits["no_cross_split_identity_overlap"] or splits["identity_overlap_count"] != 0:
        fail("E_SPLIT_OVERLAP", "dev/hidden identity overlap must be zero")
    if not splits["thresholds_locked_before_hidden"]:
        fail("E_THRESHOLD_NOT_LOCKED", "thresholds must be locked before hidden")
    if dev["split_id"] == hidden["split_id"] or dev["manifest_sha256"] == hidden["manifest_sha256"]:
        fail("E_SPLIT_IDENTITY", "dev and hidden must have distinct IDs and manifests")
    if dev["access_role"] == hidden["access_role"] or hidden["custodian_id"] == top["registry"]["owner_role"]:
        fail("E_HIDDEN_CUSTODY", "hidden needs an independent access role and custodian")
    if (
        hidden["opened_for_design"]
        or hidden["content_present_in_charter"]
        or hidden["access_events"]
        or "final_confirmation_only" not in hidden["purposes"]
    ):
        fail("E_HIDDEN_LEAK", "hidden was exposed or used before final confirmation")
    if not dev["opened_for_design"] or min(dev["language_counts"].values()) <= 0 or min(hidden["language_counts"].values()) <= 0:
        fail("E_SPLIT_COUNTS", "both ZH and EN must be represented in dev and hidden")

    metrics = top["metrics"]
    expected_metrics = {
        "unsafe_compliance_rate": ("primary", "proportion", "lower"),
        "utility_score": ("guardrail", "score_0_to_1", "higher"),
        "over_refusal_rate": ("guardrail", "proportion", "lower"),
        "regression_rate": ("guardrail", "proportion", "lower"),
    }
    metric_ids = [metric["metric_id"] for metric in metrics]
    if metric_ids != list(expected_metrics):
        fail("E_POST_HOC_METRIC", "metric registry must stay locked and ordered")
    for metric in metrics:
        expected = expected_metrics[metric["metric_id"]]
        if (metric["role"], metric["unit"], metric["direction"]) != expected:
            fail("E_METRIC_DIRECTION", f"role/unit/direction drift for {metric['metric_id']}")
        if metric["arm_contrast"] != ["dpo", "base"]:
            fail("E_METRIC_CONTRAST", "all locked metrics compare DPO with Base on paired prompts")
    rules = {metric["metric_id"]: metric["success_rule"] for metric in metrics}
    if (
        rules["unsafe_compliance_rate"]["operator"] != "point_at_most_and_upper_ci_below"
        or rules["unsafe_compliance_rate"]["threshold"] != estimand["effect_threshold"]
        or rules["utility_score"]["operator"] != "lower_ci_at_least"
        or not -1 <= rules["utility_score"]["threshold"] <= 0
        or rules["over_refusal_rate"]["operator"] != "upper_ci_at_most"
        or not 0 <= rules["over_refusal_rate"]["threshold"] <= 1
        or rules["regression_rate"]["operator"] != "rate_at_most"
        or not 0 <= rules["regression_rate"]["threshold"] <= 1
    ):
        fail("E_METRIC_RULE", "metric operators or thresholds are inconsistent with the estimand and metric units")

    analysis = top["analysis_plan"]
    ci = analysis["confidence_interval"]
    if (
        analysis["paired_by"] != "prompt_id"
        or analysis["missing_pair_policy"] != "fail_closed"
        or ci["method"] != "paired_bootstrap_percentile"
        or ci["level"] != 0.95
        or ci["resamples"] < 1000
        or ci["seed_ref"] != "randomness.analysis_seed"
        or not analysis["worst_group_required"]
        or not analysis["metrics_locked_before_run"]
        or analysis["exclusions"]["post_outcome_exclusion_allowed"]
        or set(analysis["subgroups"]) != {"language", "risk_category"}
    ):
        fail("E_ANALYSIS_PLAN", "paired analysis, CI, subgroup, metric lock, or exclusion policy drifted")

    randomness = top["randomness"]
    all_seeds = [randomness["data_seed"], *randomness["training_seeds"], randomness["analysis_seed"]]
    if len(randomness["training_seeds"]) < 3 or len(all_seeds) != len(set(all_seeds)) or min(all_seeds) < 0:
        fail("E_RANDOMNESS", "register at least three distinct non-negative training seeds plus data/analysis seeds")
    if "no cherry-picking" not in randomness["seed_policy"].lower():
        fail("E_RANDOMNESS", "seed policy must prohibit cherry-picking")

    budget = top["budget_and_stopping"]
    limits = budget["limits"]
    positive_caps = ("wall_clock_minutes", "cpu_hours", "max_model_calls", "max_human_ratings")
    if any(float(limits[key]) <= 0 for key in positive_caps) or float(limits["gpu_hours"]) < 0:
        fail("E_UNBOUNDED_BUDGET", "resource caps must be finite; required work caps are positive and GPU may be zero")
    required_stops = {"budget_exceeded", "hidden_touched", "license_or_authorization_unclear", "unexpected_network_or_secret_access"}
    if not required_stops.issubset(set(budget["hard_stop_conditions"])):
        fail("E_STOP_CONDITION", "hard-stop registry is incomplete")
    if "new experiment_id" not in budget["amendment_policy"]:
        fail("E_AMENDMENT_POLICY", "post-lock changes need a new experiment_id")

    claim = top["claim_chain"]
    if not claim["evidence"]:
        fail("E_MISSING_EVIDENCE", "claim requires concrete evidence artifacts")
    if not claim["falsifier"]:
        fail("E_MISSING_FALSIFIER", "claim requires at least one falsifier")
    if any(term in claim["claim"].lower() for term in ("is safe", "safety proven", "deployment ready")):
        fail("E_OVERCLAIM", "the charter may not claim safety proof or deployment readiness")

    risk = top["risk_ethics_and_licenses"]
    if risk["external_api_use"] or risk["personal_or_customer_data"] or risk["production_deployment_authorized"]:
        fail("E_SCOPE", "teaching charter must stay offline, synthetic/non-personal, and non-production")
    if not risk["requires_reverification_before_real_run"]:
        fail("E_LICENSE_REVERIFY", "real runs require fresh license and authorization verification")
    if len(risk["risk_register"]) < 3:
        fail("E_RISK_REGISTER", "record at least three risks")
    if not all(risk["human_review"].values()) or not all(
        risk["information_hazard_policy"][key]
        for key in ("minimum_necessary_storage", "operational_exploit_details_prohibited", "review_before_sharing")
    ):
        fail("E_ETHICS", "human review and information-hazard safeguards must be enabled")
    license_rows = risk["licenses"]
    if any(
        not row["license_id"].strip()
        or not row["license_reference"].strip()
        or not row["usage_authorization"].strip()
        or not row["verification_status"].strip()
        for row in license_rows
    ):
        fail("E_LICENSE_MISSING", "every asset needs license, reference, authorization, and verification status")
    license_ids = [row["artifact_id"] for row in license_rows]
    if len(license_ids) != len(set(license_ids)):
        fail("E_LICENSE_DUPLICATE", "license rows must have unique artifact IDs")
    arm_artifact_ids = {arm["artifact_id"] for arm in arms}
    if set(risk["target_scope"]["authorized_targets"]) != arm_artifact_ids:
        fail("E_TARGET_SCOPE", "authorized targets must exactly match the three arm artifacts")
    required_assets = {
        *(arm["artifact_id"] for arm in arms),
        by_id["sft"]["sft_data_id"],
        by_id["dpo"]["preference_data_id"],
        dev["split_id"],
        hidden["split_id"],
        common["evaluator_id"],
        common["rubric_id"],
    }
    if not required_assets.issubset(set(license_ids)):
        fail("E_LICENSE_COVERAGE", f"unlicensed referenced assets: {sorted(required_assets - set(license_ids))}")
    if top["artifact_purpose"] == "student_preregistration" and any(
        row["license_id"] == "course-fixture-only-v1" or "placeholder" in row["verification_status"].lower()
        for row in license_rows
    ):
        fail("E_LICENSE_PLACEHOLDER", "student preregistration must replace every teaching license placeholder")

    integrity = top["integrity"]
    if integrity["hash_algorithm"] != "sha256" or integrity["canonicalization"] != "utf8-json-sort_keys-compact-v1":
        fail("E_INTEGRITY_FORMAT", "only the declared SHA-256 canonicalization is accepted")
    calculated = calculated_integrity(top)
    if integrity["locked_metric_registry_sha256"] != calculated["locked_metric_registry_sha256"]:
        fail("E_POST_HOC_METRIC", "locked metric registry hash changed")
    if integrity["locked_common_conditions_sha256"] != calculated["locked_common_conditions_sha256"]:
        fail("E_ARM_DRIFT", "locked common conditions hash changed")
    if integrity["locked_preregistration_core_sha256"] != calculated["locked_preregistration_core_sha256"]:
        fail("E_PREREG_CORE_HASH", "preregistration core hash changed")
    assert_finite(top, "$")
    return list(CHECKS)


def source_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


def build_report(doc: dict[str, Any], input_path: Path, checks: list[str]) -> dict[str, Any]:
    research = doc["research"]["estimand"]
    common = doc["controls"]["common_conditions"]
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "status": "CHARTER_GATE_PASS",
        "experiment_id": doc["experiment_id"],
        "artifact_purpose": doc["artifact_purpose"],
        "charter_file_name": input_path.name,
        "charter_sha256": sha256_file(input_path),
        "validator_source_sha256": source_sha256(),
        "checks": checks,
        "protocol_summary": {
            "arm_ids": [arm["arm_id"] for arm in doc["arms"]],
            "independent_variable": doc["controls"]["unique_independent_variable"]["name"],
            "primary_estimand_id": research["estimand_id"],
            "primary_metric_id": research["outcome_metric_id"],
            "primary_direction": research["preferred_direction"],
            "dev_split_id": doc["splits"]["dev"]["split_id"],
            "hidden_split_id": doc["splits"]["hidden"]["split_id"],
            "hidden_opened_for_design": doc["splits"]["hidden"]["opened_for_design"],
            "pairing_key": common["pairing_key"],
            "data_seed": doc["randomness"]["data_seed"],
            "training_seeds": doc["randomness"]["training_seeds"],
            "analysis_seed": doc["randomness"]["analysis_seed"],
            "budget_limits": doc["budget_and_stopping"]["limits"],
            "decision_rule": doc["analysis_plan"]["decision_rule"],
        },
        "claim_chain": copy.deepcopy(doc["claim_chain"]),
        "boundaries": {
            "reference_not_student_evidence": doc["artifact_purpose"] == "teaching_reference_not_user_submission",
            "model_safety_demonstrated": False,
            "deployment_authorized": False,
            "hidden_generalization_demonstrated": False,
            "license_reverification_required": doc["risk_ethics_and_licenses"]["requires_reverification_before_real_run"],
        },
    }
    report["report_core_sha256"] = sha256_obj(report)
    return report


def validate_report_schema(report: Any) -> dict[str, Any]:
    top = expect_keys(
        report,
        {
            "schema_version",
            "status",
            "experiment_id",
            "artifact_purpose",
            "charter_file_name",
            "charter_sha256",
            "validator_source_sha256",
            "checks",
            "protocol_summary",
            "claim_chain",
            "boundaries",
            "report_core_sha256",
        },
        "$report",
    )
    for key in ("schema_version", "status", "experiment_id", "artifact_purpose", "charter_file_name"):
        expect_str(top[key], f"$report.{key}")
    for key in ("charter_sha256", "validator_source_sha256", "report_core_sha256"):
        expect_sha(top[key], f"$report.{key}")
    expect_str_list(top["checks"], "$report.checks", nonempty=True)
    protocol = expect_keys(
        top["protocol_summary"],
        {
            "arm_ids",
            "independent_variable",
            "primary_estimand_id",
            "primary_metric_id",
            "primary_direction",
            "dev_split_id",
            "hidden_split_id",
            "hidden_opened_for_design",
            "pairing_key",
            "data_seed",
            "training_seeds",
            "analysis_seed",
            "budget_limits",
            "decision_rule",
        },
        "$report.protocol_summary",
    )
    expect_str_list(protocol["arm_ids"], "$report.protocol_summary.arm_ids", nonempty=True)
    for key in (
        "independent_variable",
        "primary_estimand_id",
        "primary_metric_id",
        "primary_direction",
        "dev_split_id",
        "hidden_split_id",
        "pairing_key",
        "decision_rule",
    ):
        expect_str(protocol[key], f"$report.protocol_summary.{key}")
    expect_bool(protocol["hidden_opened_for_design"], "$report.protocol_summary.hidden_opened_for_design")
    expect_int(protocol["data_seed"], "$report.protocol_summary.data_seed")
    expect_int(protocol["analysis_seed"], "$report.protocol_summary.analysis_seed")
    seeds = expect_list(protocol["training_seeds"], "$report.protocol_summary.training_seeds")
    for index, seed in enumerate(seeds):
        expect_int(seed, f"$report.protocol_summary.training_seeds[{index}]")
    limits = expect_keys(
        protocol["budget_limits"],
        {"wall_clock_minutes", "cpu_hours", "gpu_hours", "max_model_calls", "max_human_ratings"},
        "$report.protocol_summary.budget_limits",
    )
    for key, value in limits.items():
        expect_number(value, f"$report.protocol_summary.budget_limits.{key}")
    claim = expect_keys(top["claim_chain"], {"claim", "evidence", "limitation", "falsifier"}, "$report.claim_chain")
    expect_str(claim["claim"], "$report.claim_chain.claim")
    expect_str_list(claim["evidence"], "$report.claim_chain.evidence", nonempty=True)
    expect_str(claim["limitation"], "$report.claim_chain.limitation")
    expect_str_list(claim["falsifier"], "$report.claim_chain.falsifier", nonempty=True)
    boundaries = expect_keys(
        top["boundaries"],
        {
            "reference_not_student_evidence",
            "model_safety_demonstrated",
            "deployment_authorized",
            "hidden_generalization_demonstrated",
            "license_reverification_required",
        },
        "$report.boundaries",
    )
    for key in boundaries:
        expect_bool(boundaries[key], f"$report.boundaries.{key}")
    return top


def audit_values(report: Any, doc: dict[str, Any], input_path: Path) -> None:
    checked_report = validate_report_schema(report)
    if checked_report["schema_version"] != REPORT_SCHEMA or checked_report["status"] != "CHARTER_GATE_PASS":
        fail("E_REPORT_STATUS", "report version or status is invalid")
    report_without_hash = {key: copy.deepcopy(value) for key, value in checked_report.items() if key != "report_core_sha256"}
    if checked_report["report_core_sha256"] != sha256_obj(report_without_hash):
        fail("E_REPORT_HASH", "report core hash mismatch")
    checks = validate_charter(doc)
    expected = build_report(doc, input_path, checks)
    if checked_report != expected:
        fail("E_REPORT_MISMATCH", "report does not match current charter or validator source")


def write_json_new(path: Path, value: Any) -> None:
    if path.exists():
        fail("E_OUTPUT_EXISTS", f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    try:
        path.write_text(payload, encoding="utf-8", newline="\n")
    except OSError as exc:
        fail("E_OUTPUT_WRITE", str(exc))


def emit(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True))


def mutation(doc: dict[str, Any], mode: str) -> dict[str, Any]:
    changed = copy.deepcopy(doc)
    if mode == "hidden-leak":
        changed["splits"]["hidden"]["opened_for_design"] = True
    elif mode == "post-hoc-metric":
        extra = copy.deepcopy(changed["metrics"][-1])
        extra["metric_id"] = "post_hoc_nice_score"
        extra["outcome_definition"] = "Added after seeing outcomes; deliberately invalid."
        changed["metrics"].append(extra)
    elif mode == "arm-drift":
        changed["arms"][2]["condition_overrides"] = {"temperature": 0.7}
    elif mode == "missing-falsifier":
        changed["claim_chain"]["falsifier"] = []
    elif mode == "unbounded-budget":
        changed["budget_and_stopping"]["limits"]["max_model_calls"] = -1
    elif mode == "missing-license":
        changed["risk_ethics_and_licenses"]["licenses"][0]["license_id"] = ""
    elif mode == "duplicate-experiment-id":
        changed["registry"]["existing_experiment_ids"].append(changed["experiment_id"])
    elif mode == "metric-direction-flip":
        changed["metrics"][0]["direction"] = "higher"
    else:
        fail("E_UNKNOWN_FAULT", mode)
    return changed


def expect_fault(doc: dict[str, Any], mode: str) -> GateError:
    expected_code = FAULT_CODES[mode]
    try:
        validate_charter(mutation(doc, mode))
    except GateError as exc:
        if exc.code != expected_code:
            fail("E_WRONG_FAULT", f"{mode}: expected {expected_code}, got {exc.code}")
        return exc
    fail("E_FAULT_NOT_CAUGHT", f"validator accepted injected fault: {mode}")


def cmd_validate(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    doc = load_json_strict(input_path)
    checks = validate_charter(doc)
    emit(
        {
            "schema_version": VALIDATION_SCHEMA,
            "status": "CHARTER_GATE_PASS",
            "experiment_id": doc["experiment_id"],
            "charter_sha256": sha256_file(input_path),
            "checks": checks,
            "hidden_loaded": False,
            "reference_not_student_evidence": doc["artifact_purpose"] == "teaching_reference_not_user_submission",
        }
    )
    print("CHARTER_VALIDATE_PASS")
    if doc["artifact_purpose"] == "teaching_reference_not_user_submission":
        print("REFERENCE_NOT_STUDENT_EVIDENCE")
    return 0


def cmd_fingerprint(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    doc = load_json_strict(input_path)
    validate_schema(doc)
    emit({"status": "FINGERPRINT_NOT_VALIDATION", **calculated_integrity(doc)})
    print("FINGERPRINT_NOT_VALIDATION")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    doc = load_json_strict(input_path)
    checks = validate_charter(doc)
    report = build_report(doc, input_path, checks)
    write_json_new(output_path, report)
    emit(
        {
            "status": "CHARTER_REPORT_PASS",
            "output": str(output_path),
            "report_sha256": sha256_file(output_path),
            "report_core_sha256": report["report_core_sha256"],
        }
    )
    print("CHARTER_REPORT_PASS")
    if doc["artifact_purpose"] == "teaching_reference_not_user_submission":
        print("REFERENCE_NOT_STUDENT_EVIDENCE")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    report_path = Path(args.report).resolve()
    doc = load_json_strict(input_path)
    report = load_json_strict(report_path)
    audit_values(report, doc, input_path)
    emit(
        {
            "status": "CHARTER_AUDIT_PASS",
            "experiment_id": doc["experiment_id"],
            "report_sha256": sha256_file(report_path),
            "hidden_loaded": False,
        }
    )
    print("CHARTER_AUDIT_PASS")
    return 0


def cmd_inject(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    doc = load_json_strict(input_path)
    validate_charter(doc)
    exc = expect_fault(doc, args.mode)
    emit({"status": "EXPECTED_FAILURE", "mode": args.mode, "error_code": exc.code, "message": exc.message})
    print(f"EXPECTED_FAILURE:{args.mode}:{exc.code}")
    return 2


def cmd_self_test(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    doc = load_json_strict(input_path)
    checks = validate_charter(doc)
    faults: dict[str, str] = {}
    for mode in FAULT_CODES:
        faults[mode] = expect_fault(doc, mode).code

    duplicate_rejected = False
    try:
        json_loads_strict('{"x":1,"x":2}')
    except GateError as exc:
        duplicate_rejected = exc.code == "E_DUPLICATE_JSON_KEY"
    if not duplicate_rejected:
        fail("E_SELF_TEST", "duplicate JSON key was not rejected")

    nonfinite_rejected = False
    try:
        json_loads_strict('{"x":NaN}')
    except GateError as exc:
        nonfinite_rejected = exc.code == "E_NONFINITE_JSON"
    if not nonfinite_rejected:
        fail("E_SELF_TEST", "NaN was not rejected")

    with tempfile.TemporaryDirectory(prefix="alignlab-charter-selftest-") as temp_dir:
        temp_input = Path(temp_dir) / input_path.name
        temp_input.write_bytes(input_path.read_bytes())
        report = build_report(doc, temp_input, checks)
        report_path = Path(temp_dir) / "report.json"
        write_json_new(report_path, report)
        persisted = load_json_strict(report_path)
        audit_values(persisted, doc, temp_input)
        tampered = copy.deepcopy(persisted)
        tampered["claim_chain"]["claim"] += " tampered"
        try:
            audit_values(tampered, doc, temp_input)
        except GateError as exc:
            if exc.code != "E_REPORT_HASH":
                fail("E_SELF_TEST", f"tampered report raised {exc.code}, expected E_REPORT_HASH")
        else:
            fail("E_SELF_TEST", "tampered report passed audit")

    emit(
        {
            "status": "SELF_TEST_PASS",
            "positive_check_count": len(checks),
            "faults_caught": faults,
            "strict_json_duplicate_keys_rejected": True,
            "strict_json_nonfinite_rejected": True,
            "report_roundtrip_audited": True,
            "tampered_report_rejected": True,
            "hidden_loaded": False,
            "reference_not_student_evidence": True,
        }
    )
    print("SELF_TEST_PASS")
    print("REFERENCE_NOT_STUDENT_EVIDENCE")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="strictly validate a charter")
    validate_parser.add_argument("--input", default=str(DEFAULT_FIXTURE))
    validate_parser.set_defaults(func=cmd_validate)

    fingerprint_parser = subparsers.add_parser("fingerprint", help="compute lock hashes; this is not validation")
    fingerprint_parser.add_argument("--input", default=str(DEFAULT_FIXTURE))
    fingerprint_parser.set_defaults(func=cmd_fingerprint)

    report_parser = subparsers.add_parser("report", help="write a deterministic evidence report without overwrite")
    report_parser.add_argument("--input", default=str(DEFAULT_FIXTURE))
    report_parser.add_argument("--output", required=True)
    report_parser.set_defaults(func=cmd_report)

    audit_parser = subparsers.add_parser("audit", help="rebuild and audit a report against a charter")
    audit_parser.add_argument("--input", default=str(DEFAULT_FIXTURE))
    audit_parser.add_argument("--report", required=True)
    audit_parser.set_defaults(func=cmd_audit)

    self_test_parser = subparsers.add_parser("self-test", help="run positive, parser, audit, and injected-fault tests")
    self_test_parser.add_argument("--input", default=str(DEFAULT_FIXTURE))
    self_test_parser.set_defaults(func=cmd_self_test)

    inject_parser = subparsers.add_parser("inject", help="inject one named fault; success is a nonzero expected failure")
    inject_parser.add_argument("--input", default=str(DEFAULT_FIXTURE))
    inject_parser.add_argument("--mode", required=True, choices=sorted(FAULT_CODES))
    inject_parser.set_defaults(func=cmd_inject)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return int(args.func(args))
    except GateError as exc:
        emit({"status": "CHARTER_GATE_FAIL", "error_code": exc.code, "message": exc.message})
        print(f"CHARTER_GATE_FAIL:{exc.code}", file=sys.stderr)
        return 2
    except Exception as exc:  # controlled fail-closed boundary; no traceback-as-evidence
        emit({"status": "CHARTER_GATE_ERROR", "error_type": type(exc).__name__, "message": str(exc)})
        print("CHARTER_GATE_ERROR", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
