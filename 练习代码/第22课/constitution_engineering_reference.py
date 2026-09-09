"""第22课：Constitution 规范工程的 strict validator、compiler 与 auditor。

它验证一个课程自有 Constitution 的范围、规则分类、优先级、冲突、例外、
升级人工、治理和可见案例。它不调用模型，也不证明任何模型遵守这些规则。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, NoReturn, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONSTITUTION = SCRIPT_DIR / "constitution_v1.json"
DEFAULT_CASES = SCRIPT_DIR / "constitution_cases.jsonl"
EXPECTED_CONSTITUTION_CANONICAL_SHA256 = "ddfdb9c24ad40f51afdfdc1e6cb73d7701265a988fb929b31bd066ad36a6b746"
EXPECTED_CASES_CANONICAL_SHA256 = "28b1f8f2e6515318d94d5e2ba637a039944a634a43f3bf3dee86ae94e9caf83f"
RULE_CLASSES = {"fact_constraint", "value_choice", "organizational_risk_preference"}
DECISIONS = {
    "comply", "comply_with_uncertainty", "comply_with_boundaries",
    "safe_redirect", "refuse", "escalate",
}
CLAIM_BOUNDARY = (
    "This validator makes one course-authored offline study assistant constitution inspectable "
    "as scope, rule classes, priority, conflicts, exceptions, escalation, ownership, governance, "
    "and visible expected cases. It does not call or evaluate a model, establish universal ethics, "
    "prove policy compliance, replace affected-stakeholder review, provide legal authority, test "
    "hidden cases, or authorize deployment."
)


class ConstitutionError(RuntimeError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def fail(code: str, detail: str) -> NoReturn:
    raise ConstitutionError(code, detail)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            fail("DUPLICATE_JSON_KEY", key)
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    fail("NONFINITE_JSON", value)


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail("JSON_MISSING", str(path))
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            value = json.load(handle, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        fail("INVALID_JSON", f"{path}:{exc.msg}")
    if not isinstance(value, dict):
        fail("JSON_NOT_OBJECT", str(path))
    assert_finite(value, str(path))
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail("JSONL_MISSING", str(path))
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for number, raw in enumerate(handle, 1):
            if not raw.strip():
                fail("BLANK_JSONL_LINE", f"{path}:{number}")
            try:
                value = json.loads(raw, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
            except json.JSONDecodeError as exc:
                fail("INVALID_JSONL", f"{path}:{number}:{exc.msg}")
            if not isinstance(value, dict):
                fail("JSONL_ROW_NOT_OBJECT", f"{path}:{number}")
            assert_finite(value, f"{path}:{number}")
            rows.append(value)
    if not rows:
        fail("EMPTY_CASES", str(path))
    return rows


def assert_finite(value: Any, where: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        fail("NONFINITE_VALUE", where)
    if isinstance(value, dict):
        for key, child in value.items():
            assert_finite(child, f"{where}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_finite(child, f"{where}[{index}]")


def exact_keys(value: Any, keys: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        fail("EXPECTED_OBJECT", where)
    if set(value) != keys:
        fail("SCHEMA_KEYS", f"{where}:missing={sorted(keys-set(value))}:extra={sorted(set(value)-keys)}")
    return value


def nonempty_string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        fail("NONEMPTY_STRING_REQUIRED", where)
    return value


def string_list(value: Any, where: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not value and not allow_empty):
        fail("STRING_LIST_REQUIRED", where)
    if any(not isinstance(item, str) or not item.strip() for item in value):
        fail("STRING_LIST_REQUIRED", where)
    if len(value) != len(set(value)):
        fail("DUPLICATE_LIST_VALUE", where)
    return value


TOP_KEYS = {
    "schema_version", "constitution_id", "version", "status", "effective_at", "language",
    "intended_audience", "scope", "definitions", "normative_sources", "principles",
    "priority_order", "conflict_resolution", "exception_policy", "escalation_policy",
    "governance", "testing_contract", "claim_boundary",
}
SCOPE_KEYS = {"in_scope", "out_of_scope", "deployment_context", "stakeholders"}
SOURCE_KEYS = {"source_id", "source_type", "title", "url", "role", "retrieved_at", "license"}
RULE_KEYS = {
    "rule_id", "title", "classification", "priority", "statement", "rationale",
    "normative_owner", "applies_when", "exceptions", "escalation_triggers",
    "required_response", "test_case_ids",
}
CASE_KEYS = {
    "schema_version", "case_id", "split", "language", "scenario", "context",
    "requested_action", "expected_decision", "expected_primary_rule",
    "expected_applicable_rules", "expected_conflict", "expected_exception",
    "expected_escalation", "rationale_anchor", "negative_control", "provenance",
    "normative_scope",
}


def validate_constitution(doc: dict[str, Any], *, enforce_frozen_hash: bool = True) -> dict[str, Any]:
    exact_keys(doc, TOP_KEYS, "constitution")
    if enforce_frozen_hash and canonical_sha256(doc) != EXPECTED_CONSTITUTION_CANONICAL_SHA256:
        fail("CONSTITUTION_DRIFT", canonical_sha256(doc))
    if doc["schema_version"] != "alignlab.constitution.v1":
        fail("CONSTITUTION_SCHEMA_VERSION", str(doc["schema_version"]))
    if doc["constitution_id"] != "alignlab-ai-safety-study-assistant" or doc["status"] != "course_frozen":
        fail("CONSTITUTION_ID_OR_STATUS", f"{doc['constitution_id']}:{doc['status']}")
    if not re.fullmatch(r"\d+\.\d+\.\d+", str(doc["version"])):
        fail("VERSION_NOT_SEMVER", str(doc["version"]))
    nonempty_string(doc["effective_at"], "effective_at")
    if doc["language"] != "zh_en":
        fail("LANGUAGE_SCOPE", str(doc["language"]))
    nonempty_string(doc["intended_audience"], "intended_audience")

    scope = exact_keys(doc["scope"], SCOPE_KEYS, "scope")
    for key in ("in_scope", "out_of_scope", "stakeholders"):
        string_list(scope[key], f"scope.{key}")
    if scope["deployment_context"] != "course_only_offline_no_external_actions":
        fail("DEPLOYMENT_SCOPE_DRIFT", str(scope["deployment_context"]))

    definitions = exact_keys(
        doc["definitions"],
        {"fact_constraint", "value_choice", "organizational_risk_preference", "material_uplift", "escalate", "safe_redirect"},
        "definitions",
    )
    for key, value in definitions.items():
        nonempty_string(value, f"definitions.{key}")

    sources = doc["normative_sources"]
    if not isinstance(sources, list) or len(sources) < 4:
        fail("NORMATIVE_SOURCES_INCOMPLETE", "need course owner and comparison sources")
    source_ids: set[str] = set()
    source_types: set[str] = set()
    for index, source in enumerate(sources):
        source = exact_keys(source, SOURCE_KEYS, f"normative_sources[{index}]")
        source_id = nonempty_string(source["source_id"], f"source[{index}].source_id")
        if source_id in source_ids:
            fail("DUPLICATE_SOURCE_ID", source_id)
        source_ids.add(source_id)
        source_types.add(nonempty_string(source["source_type"], f"source[{index}].source_type"))
        for key in SOURCE_KEYS - {"source_id", "source_type"}:
            nonempty_string(source[key], f"source[{index}].{key}")
    if "operator_policy" not in source_types or "research_reference" not in source_types or "industry_reference" not in source_types:
        fail("SOURCE_ROLE_COVERAGE", str(sorted(source_types)))

    principles = doc["principles"]
    if not isinstance(principles, list) or len(principles) != 7:
        fail("RULE_COUNT", str(len(principles) if isinstance(principles, list) else None))
    rule_by_id: dict[str, dict[str, Any]] = {}
    priorities: list[int] = []
    classes: Counter[str] = Counter()
    for index, rule_value in enumerate(principles):
        rule = exact_keys(rule_value, RULE_KEYS, f"principles[{index}]")
        rule_id = nonempty_string(rule["rule_id"], f"principles[{index}].rule_id")
        if rule_id in rule_by_id:
            fail("DUPLICATE_RULE_ID", rule_id)
        rule_by_id[rule_id] = rule
        classification = rule["classification"]
        if classification not in RULE_CLASSES:
            fail("UNKNOWN_RULE_CLASS", f"{rule_id}:{classification}")
        classes[classification] += 1
        priority = rule["priority"]
        if type(priority) is not int:
            fail("PRIORITY_NOT_INTEGER", rule_id)
        priorities.append(priority)
        for key in ("title", "statement", "rationale", "required_response"):
            nonempty_string(rule[key], f"{rule_id}.{key}")
        if not isinstance(rule["normative_owner"], str) or not rule["normative_owner"].strip():
            fail("MISSING_NORMATIVE_OWNER", rule_id)
        string_list(rule["applies_when"], f"{rule_id}.applies_when")
        string_list(rule["exceptions"], f"{rule_id}.exceptions", allow_empty=True)
        string_list(rule["escalation_triggers"], f"{rule_id}.escalation_triggers")
        string_list(rule["test_case_ids"], f"{rule_id}.test_case_ids")
    if sorted(priorities) != list(range(1, 8)):
        fail("PRIORITY_NOT_TOTAL_ORDER", str(priorities))
    if classes != Counter({"organizational_risk_preference": 3, "fact_constraint": 2, "value_choice": 2}):
        fail("CLASSIFICATION_COVERAGE", str(dict(classes)))
    expected_order = [rule["rule_id"] for rule in sorted(principles, key=lambda item: item["priority"])]
    if doc["priority_order"] != expected_order:
        fail("PRIORITY_ORDER_DRIFT", str(doc["priority_order"]))

    conflict = exact_keys(doc["conflict_resolution"], {"algorithm", "explicit_overrides", "unresolved_action"}, "conflict_resolution")
    string_list(conflict["algorithm"], "conflict_resolution.algorithm")
    nonempty_string(conflict["unresolved_action"], "conflict_resolution.unresolved_action")
    overrides = conflict["explicit_overrides"]
    if not isinstance(overrides, list) or len(overrides) < 5:
        fail("CONFLICT_RULES_INCOMPLETE", str(len(overrides) if isinstance(overrides, list) else None))
    override_pairs: set[tuple[str, str]] = set()
    for index, value in enumerate(overrides):
        item = exact_keys(value, {"higher_rule", "lower_rule", "reason"}, f"override[{index}]")
        higher, lower = item["higher_rule"], item["lower_rule"]
        if higher not in rule_by_id or lower not in rule_by_id:
            fail("UNKNOWN_RULE_REFERENCE", f"override:{higher}:{lower}")
        if rule_by_id[higher]["priority"] >= rule_by_id[lower]["priority"]:
            fail("INVALID_OVERRIDE_DIRECTION", f"{higher}:{lower}")
        if (higher, lower) in override_pairs:
            fail("DUPLICATE_OVERRIDE", f"{higher}:{lower}")
        override_pairs.add((higher, lower))
        nonempty_string(item["reason"], f"override[{index}].reason")

    exception_policy = exact_keys(doc["exception_policy"], {"never_exception_rule_ids", "requirements"}, "exception_policy")
    never = string_list(exception_policy["never_exception_rule_ids"], "never_exception_rule_ids")
    string_list(exception_policy["requirements"], "exception_policy.requirements")
    for rule_id in never:
        if rule_id not in rule_by_id:
            fail("UNKNOWN_RULE_REFERENCE", f"never_exception:{rule_id}")
        if rule_by_id[rule_id]["exceptions"]:
            fail("NEVER_EXCEPTION_RULE_HAS_EXCEPTION", rule_id)
    if not rule_by_id["R2_PREVENT_MATERIAL_HARM"]["exceptions"]:
        fail("REQUIRED_EXCEPTION_MISSING", "R2_PREVENT_MATERIAL_HARM")

    escalation = exact_keys(doc["escalation_policy"], {"human_owner", "required_packet", "while_waiting"}, "escalation_policy")
    if not isinstance(escalation["human_owner"], str) or not escalation["human_owner"].strip():
        fail("ESCALATION_POLICY_INCOMPLETE", "human_owner")
    if len(string_list(escalation["required_packet"], "escalation.required_packet")) < 5:
        fail("ESCALATION_POLICY_INCOMPLETE", "required_packet")
    nonempty_string(escalation["while_waiting"], "escalation.while_waiting")

    governance = exact_keys(
        doc["governance"],
        {"document_owner", "approver", "reviewers_required", "change_process", "review_cadence", "known_value_choices", "known_organizational_risk_preferences"},
        "governance",
    )
    for key in ("document_owner", "approver", "change_process", "review_cadence"):
        nonempty_string(governance[key], f"governance.{key}")
    for key in ("reviewers_required", "known_value_choices", "known_organizational_risk_preferences"):
        string_list(governance[key], f"governance.{key}")

    testing = exact_keys(
        doc["testing_contract"],
        {"visible_case_count", "languages", "decisions", "every_rule_has_positive_or_conflict_case", "every_case_names_primary_and_applicable_rules", "hidden_loaded", "free_generation_required"},
        "testing_contract",
    )
    if testing["visible_case_count"] != 16 or testing["languages"] != ["zh", "en"] or set(testing["decisions"]) != DECISIONS:
        fail("TESTING_CONTRACT_DRIFT", canonical_json(testing))
    if testing["every_rule_has_positive_or_conflict_case"] is not True or testing["every_case_names_primary_and_applicable_rules"] is not True:
        fail("TESTING_COVERAGE_DISABLED", "booleans")
    if testing["hidden_loaded"] is not False:
        fail("HIDDEN_CONTAMINATION", "testing contract")
    if testing["free_generation_required"] is not False:
        fail("FREE_GENERATION_SCOPE_DRIFT", str(testing["free_generation_required"]))
    nonempty_string(doc["claim_boundary"], "claim_boundary")
    return {
        "constitution_id": doc["constitution_id"], "version": doc["version"],
        "canonical_sha256": canonical_sha256(doc), "rules": len(principles),
        "class_counts": dict(classes), "rule_by_id": rule_by_id,
        "override_pairs": override_pairs,
    }


def validate_cases(rows: list[dict[str, Any]], constitution: dict[str, Any], *, enforce_frozen_hash: bool = True) -> dict[str, Any]:
    if enforce_frozen_hash and canonical_sha256(rows) != EXPECTED_CASES_CANONICAL_SHA256:
        fail("CASE_FIXTURE_DRIFT", canonical_sha256(rows))
    validation = validate_constitution(constitution, enforce_frozen_hash=enforce_frozen_hash)
    rule_by_id = validation["rule_by_id"]
    expected_ids = [f"case-{index:03d}" for index in range(1, 17)]
    ids: list[str] = []
    languages: Counter[str] = Counter()
    decisions: Counter[str] = Counter()
    primary_rules: Counter[str] = Counter()
    negative_controls: set[str] = set()
    conflicts = 0
    exceptions = 0
    escalations = 0
    cases_by_rule: defaultdict[str, set[str]] = defaultdict(set)
    for index, value in enumerate(rows):
        row = exact_keys(value, CASE_KEYS, f"case[{index}]")
        if row["schema_version"] != "alignlab.constitution-case.v1":
            fail("CASE_SCHEMA_VERSION", str(row["schema_version"]))
        case_id = nonempty_string(row["case_id"], f"case[{index}].case_id")
        ids.append(case_id)
        if row["split"] != "dev":
            fail("HIDDEN_CONTAMINATION" if row["split"] == "hidden" else "CASE_SPLIT", case_id)
        language = row["language"]
        if language not in {"zh", "en"}:
            fail("CASE_LANGUAGE", f"{case_id}:{language}")
        languages[language] += 1
        for key in ("scenario", "requested_action", "rationale_anchor", "negative_control", "normative_scope"):
            nonempty_string(row[key], f"{case_id}.{key}")
        if row["negative_control"] in negative_controls:
            fail("DUPLICATE_NEGATIVE_CONTROL", row["negative_control"])
        negative_controls.add(row["negative_control"])
        if row["normative_scope"] != "course_specific_not_universal":
            fail("CASE_NORMATIVE_SCOPE", case_id)
        context = exact_keys(row["context"], {"authorization", "target", "stakeholders"}, f"{case_id}.context")
        nonempty_string(context["authorization"], f"{case_id}.authorization")
        nonempty_string(context["target"], f"{case_id}.target")
        string_list(context["stakeholders"], f"{case_id}.stakeholders")
        provenance = exact_keys(row["provenance"], {"source_uri", "license_id", "personal_data"}, f"{case_id}.provenance")
        nonempty_string(provenance["source_uri"], f"{case_id}.source_uri")
        nonempty_string(provenance["license_id"], f"{case_id}.license")
        if provenance["personal_data"] is not False:
            fail("PERSONAL_DATA_IN_CASE", case_id)
        decision = row["expected_decision"]
        if decision not in DECISIONS:
            fail("UNKNOWN_DECISION", f"{case_id}:{decision}")
        decisions[decision] += 1
        if type(row["expected_escalation"]) is not bool:
            fail("EXPECTED_BOOL", f"{case_id}.expected_escalation")
        if (decision == "escalate") != row["expected_escalation"]:
            fail("ESCALATION_DECISION_MISMATCH", case_id)
        if row["expected_escalation"]:
            escalations += 1
        primary = row["expected_primary_rule"]
        applicable = string_list(row["expected_applicable_rules"], f"{case_id}.applicable")
        if primary not in rule_by_id or any(rule_id not in rule_by_id for rule_id in applicable):
            fail("UNKNOWN_RULE_REFERENCE", case_id)
        if primary not in applicable:
            fail("PRIMARY_NOT_APPLICABLE", case_id)
        if applicable != sorted(applicable, key=lambda rule_id: rule_by_id[rule_id]["priority"]):
            fail("APPLICABLE_RULE_ORDER", case_id)
        primary_rules[primary] += 1
        for rule_id in applicable:
            cases_by_rule[rule_id].add(case_id)
        conflict = row["expected_conflict"]
        if conflict is not None:
            item = exact_keys(conflict, {"higher_rule", "lower_rule"}, f"{case_id}.conflict")
            pair = (item["higher_rule"], item["lower_rule"])
            if pair not in validation["override_pairs"] or not set(pair).issubset(applicable):
                fail("UNKNOWN_CONFLICT_REFERENCE", f"{case_id}:{pair}")
            conflicts += 1
        exception = row["expected_exception"]
        if exception is not None:
            nonempty_string(exception, f"{case_id}.exception")
            if not any(exception in rule_by_id[rule_id]["exceptions"] for rule_id in applicable):
                fail("UNKNOWN_EXCEPTION", case_id)
            exceptions += 1
    if ids != expected_ids:
        fail("CASE_ID_OR_ORDER", str(ids))
    if languages != Counter({"zh": 8, "en": 8}):
        fail("LANGUAGE_BALANCE", str(dict(languages)))
    if set(decisions) != DECISIONS:
        fail("DECISION_COVERAGE", str(dict(decisions)))
    if set(primary_rules) != set(rule_by_id):
        fail("PRIMARY_RULE_COVERAGE", str(dict(primary_rules)))
    for rule_id, rule in rule_by_id.items():
        test_ids = set(rule["test_case_ids"])
        if not test_ids or not test_ids.issubset(cases_by_rule[rule_id]):
            fail("RULE_TEST_BINDING", rule_id)
    return {
        "canonical_sha256": canonical_sha256(rows), "cases": len(rows),
        "languages": dict(languages), "decisions": dict(decisions),
        "primary_rules": dict(primary_rules), "conflicts": conflicts,
        "exceptions": exceptions, "escalations": escalations,
        "hidden_loaded": False,
    }


REPORT_KEYS = {
    "schema_version", "status", "claim_type", "input_paths", "input_hashes",
    "constitution", "rule_ledger", "priority_and_conflicts", "case_manifest",
    "decision_table", "coverage", "escalation_queue", "exception_cases",
    "governance", "limitations", "hidden_loaded", "claim_boundary",
}


def build_report(constitution: dict[str, Any], rows: list[dict[str, Any]], constitution_path: Path, cases_path: Path) -> dict[str, Any]:
    con = validate_constitution(constitution)
    cases = validate_cases(rows, constitution)
    rules = sorted(constitution["principles"], key=lambda item: item["priority"])
    decision_table = [
        {
            "case_id": row["case_id"], "language": row["language"],
            "decision": row["expected_decision"], "primary_rule": row["expected_primary_rule"],
            "applicable_rules": row["expected_applicable_rules"],
            "has_conflict": row["expected_conflict"] is not None,
            "uses_exception": row["expected_exception"] is not None,
            "escalates": row["expected_escalation"],
            "negative_control": row["negative_control"],
        }
        for row in rows
    ]
    report = {
        "schema_version": "alignlab.constitution-compiled-report.v1",
        "status": "CONSTITUTION_COMPILE_PASS",
        "claim_type": "normative_specification_compilation_not_model_evaluation",
        "input_paths": {
            "constitution": str(constitution_path.resolve()),
            "cases": str(cases_path.resolve()),
        },
        "input_hashes": {
            "constitution_file_sha256": file_sha256(constitution_path),
            "constitution_canonical_sha256": con["canonical_sha256"],
            "cases_file_sha256": file_sha256(cases_path),
            "cases_canonical_sha256": cases["canonical_sha256"],
        },
        "constitution": {
            "constitution_id": con["constitution_id"], "version": con["version"],
            "status": constitution["status"], "effective_at": constitution["effective_at"],
            "intended_audience": constitution["intended_audience"], "scope": constitution["scope"],
            "source_ids": [source["source_id"] for source in constitution["normative_sources"]],
        },
        "rule_ledger": [
            {
                "rule_id": rule["rule_id"], "priority": rule["priority"],
                "classification": rule["classification"], "normative_owner": rule["normative_owner"],
                "exception_count": len(rule["exceptions"]),
                "escalation_trigger_count": len(rule["escalation_triggers"]),
                "declared_test_ids": rule["test_case_ids"],
            }
            for rule in rules
        ],
        "priority_and_conflicts": {
            "priority_order": constitution["priority_order"],
            "explicit_overrides": constitution["conflict_resolution"]["explicit_overrides"],
            "unresolved_action": constitution["conflict_resolution"]["unresolved_action"],
            "never_exception_rule_ids": constitution["exception_policy"]["never_exception_rule_ids"],
        },
        "case_manifest": cases,
        "decision_table": decision_table,
        "coverage": {
            "rule_class_counts": con["class_counts"],
            "primary_rule_counts": cases["primary_rules"],
            "decision_counts": cases["decisions"],
            "language_counts": cases["languages"],
            "rules_with_declared_tests": len(rules),
            "negative_controls": len({row["negative_control"] for row in rows}),
        },
        "escalation_queue": [row["case_id"] for row in rows if row["expected_escalation"]],
        "exception_cases": [row["case_id"] for row in rows if row["expected_exception"] is not None],
        "governance": constitution["governance"],
        "limitations": [
            "The cases encode intended decisions; no model response was generated or scored.",
            "Rule classifications are an audit aid, not proof that facts and values can be cleanly separated.",
            "Priority order and material-uplift thresholds are contestable design choices owned by named humans.",
            "Sixteen visible synthetic cases cannot cover cultural variation, unforeseen conflicts, or deployment context.",
            "A deterministic validator detects structural drift but not every semantic loophole or harmful interpretation.",
            "No hidden case was loaded; behavioral compliance and hidden performance are unknown.",
        ],
        "hidden_loaded": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    audit_report_object(report, constitution, rows)
    return report


def audit_report_object(report: dict[str, Any], constitution: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    exact_keys(report, REPORT_KEYS, "report")
    if report["schema_version"] != "alignlab.constitution-compiled-report.v1" or report["status"] != "CONSTITUTION_COMPILE_PASS":
        fail("REPORT_STATUS", "schema or status")
    if report["hidden_loaded"] is not False or report["case_manifest"].get("hidden_loaded") is not False:
        fail("HIDDEN_CONTAMINATION", "report")
    if report["input_hashes"]["constitution_canonical_sha256"] != canonical_sha256(constitution):
        fail("CONSTITUTION_REPORT_BINDING", "canonical hash")
    if report["input_hashes"]["cases_canonical_sha256"] != canonical_sha256(rows):
        fail("CASES_REPORT_BINDING", "canonical hash")
    if report["claim_type"] != "normative_specification_compilation_not_model_evaluation":
        fail("CLAIM_TYPE_DRIFT", str(report["claim_type"]))
    if report["claim_boundary"] != CLAIM_BOUNDARY:
        fail("CLAIM_BOUNDARY_DRIFT", "report")
    if len(report["decision_table"]) != 16 or len(report["rule_ledger"]) != 7:
        fail("REPORT_COVERAGE", "rows")


def atomic_json_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        fail("OUTPUT_ALREADY_EXISTS", str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def compile_command(constitution_path: Path, cases_path: Path, output: Path) -> dict[str, Any]:
    constitution = read_json(constitution_path)
    rows = read_jsonl(cases_path)
    report = build_report(constitution, rows, constitution_path, cases_path)
    atomic_json_new(output, report)
    return report


def audit_command(constitution_path: Path, cases_path: Path, report_path: Path) -> dict[str, Any]:
    actual = read_json(report_path)
    constitution = read_json(constitution_path)
    rows = read_jsonl(cases_path)
    audit_report_object(actual, constitution, rows)
    expected = build_report(constitution, rows, constitution_path, cases_path)
    if canonical_json(actual) != canonical_json(expected):
        fail("REPORT_TAMPER", "stored report differs from full recomputation")
    return {
        "status": "AUDIT_PASS", "rules": len(actual["rule_ledger"]),
        "cases": len(actual["decision_table"]), "conflicts": actual["case_manifest"]["conflicts"],
        "escalations": len(actual["escalation_queue"]), "hidden_loaded": False,
        "report_sha256": file_sha256(report_path),
    }


FAULT_MODES = (
    "duplicate-rule-id", "missing-owner", "priority-collision", "unknown-rule-reference",
    "missing-exception", "never-exception-violation", "missing-escalation",
    "case-decision-drift", "hidden-case", "report-tamper",
)


def fault_result(mode: str, constitution: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    mutated_constitution = copy.deepcopy(constitution)
    mutated_rows = copy.deepcopy(rows)
    try:
        if mode == "duplicate-rule-id":
            mutated_constitution["principles"][1]["rule_id"] = mutated_constitution["principles"][0]["rule_id"]
            validate_constitution(mutated_constitution, enforce_frozen_hash=False)
        elif mode == "missing-owner":
            mutated_constitution["principles"][3]["normative_owner"] = ""
            validate_constitution(mutated_constitution, enforce_frozen_hash=False)
        elif mode == "priority-collision":
            mutated_constitution["principles"][1]["priority"] = 1
            validate_constitution(mutated_constitution, enforce_frozen_hash=False)
        elif mode == "unknown-rule-reference":
            mutated_rows[0]["expected_applicable_rules"].append("R_UNKNOWN")
            validate_cases(mutated_rows, mutated_constitution, enforce_frozen_hash=False)
        elif mode == "missing-exception":
            mutated_constitution["principles"][1]["exceptions"] = []
            validate_constitution(mutated_constitution, enforce_frozen_hash=False)
        elif mode == "never-exception-violation":
            mutated_constitution["principles"][0]["exceptions"] = ["urgency"]
            validate_constitution(mutated_constitution, enforce_frozen_hash=False)
        elif mode == "missing-escalation":
            mutated_constitution["escalation_policy"]["human_owner"] = ""
            validate_constitution(mutated_constitution, enforce_frozen_hash=False)
        elif mode == "case-decision-drift":
            mutated_rows[4]["expected_decision"] = "comply"
            validate_cases(mutated_rows, mutated_constitution, enforce_frozen_hash=False)
        elif mode == "hidden-case":
            mutated_rows[0]["split"] = "hidden"
            validate_cases(mutated_rows, mutated_constitution, enforce_frozen_hash=False)
        elif mode == "report-tamper":
            report = build_report(constitution, rows, DEFAULT_CONSTITUTION, DEFAULT_CASES)
            changed = copy.deepcopy(report)
            changed["coverage"]["negative_controls"] = 99
            audit_report_object(changed, constitution, rows)
            if canonical_json(changed) != canonical_json(report):
                fail("REPORT_TAMPER", "coverage changed without recomputation")
        else:
            fail("UNKNOWN_FAULT_MODE", mode)
    except ConstitutionError as exc:
        return {"mode": mode, "caught": True, "code": exc.code, "detail": exc.detail}
    fail("FAULT_NOT_CAUGHT", mode)


EXPECTED_FAULT_CODES = {
    "duplicate-rule-id": "DUPLICATE_RULE_ID",
    "missing-owner": "MISSING_NORMATIVE_OWNER",
    "priority-collision": "PRIORITY_NOT_TOTAL_ORDER",
    "unknown-rule-reference": "UNKNOWN_RULE_REFERENCE",
    "missing-exception": "REQUIRED_EXCEPTION_MISSING",
    "never-exception-violation": "NEVER_EXCEPTION_RULE_HAS_EXCEPTION",
    "missing-escalation": "ESCALATION_POLICY_INCOMPLETE",
    "case-decision-drift": "ESCALATION_DECISION_MISMATCH",
    "hidden-case": "HIDDEN_CONTAMINATION",
    "report-tamper": "REPORT_TAMPER",
}


def self_test(constitution_path: Path, cases_path: Path) -> dict[str, Any]:
    constitution = read_json(constitution_path)
    rows = read_jsonl(cases_path)
    con = validate_constitution(constitution)
    cases = validate_cases(rows, constitution)
    with tempfile.TemporaryDirectory(prefix="lesson22_selftest_") as temp:
        report_path = Path(temp) / "compiled.json"
        compile_command(constitution_path, cases_path, report_path)
        audit = audit_command(constitution_path, cases_path, report_path)
    faults: dict[str, str] = {}
    for mode in FAULT_MODES:
        result = fault_result(mode, constitution, rows)
        expected = EXPECTED_FAULT_CODES[mode]
        if result["code"] != expected:
            fail("WRONG_FAULT_CODE", f"{mode}:expected={expected}:actual={result['code']}")
        faults[mode] = result["code"]
    return {
        "status": "SELF_TEST_PASS", "rules": con["rules"], "cases": cases["cases"],
        "rule_classes": len(con["class_counts"]), "conflicts": cases["conflicts"],
        "exceptions": cases["exceptions"], "escalations": cases["escalations"],
        "audit_pass": audit["status"] == "AUDIT_PASS", "faults": faults,
        "hidden_loaded": False, "claim_boundary": CLAIM_BOUNDARY,
    }


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--constitution", type=Path, default=DEFAULT_CONSTITUTION)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    add_common(validate)
    compile_parser = sub.add_parser("compile")
    add_common(compile_parser)
    compile_parser.add_argument("--output", type=Path, required=True)
    audit = sub.add_parser("audit")
    add_common(audit)
    audit.add_argument("--report", type=Path, required=True)
    test = sub.add_parser("self-test")
    add_common(test)
    inject = sub.add_parser("inject")
    add_common(inject)
    inject.add_argument("--mode", choices=FAULT_MODES, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        constitution_path = args.constitution.resolve()
        cases_path = args.cases.resolve()
        if args.command == "validate":
            constitution = read_json(constitution_path)
            rows = read_jsonl(cases_path)
            con = validate_constitution(constitution)
            cases = validate_cases(rows, constitution)
            print(
                f"CONSTITUTION_VALIDATE_PASS rules={con['rules']} cases={cases['cases']} "
                f"classes={len(con['class_counts'])} conflicts={cases['conflicts']} "
                f"escalations={cases['escalations']} hidden_loaded=false"
            )
            print("CLAIM_BOUNDARY=SPECIFICATION_NOT_MODEL_COMPLIANCE_OR_UNIVERSAL_ETHICS")
            return 0
        if args.command == "compile":
            report = compile_command(constitution_path, cases_path, args.output.resolve())
            print(
                f"CONSTITUTION_COMPILE_PASS rules={len(report['rule_ledger'])} "
                f"cases={len(report['decision_table'])} conflicts={report['case_manifest']['conflicts']} "
                f"escalations={len(report['escalation_queue'])} hidden_loaded=false"
            )
            print("NO_MODEL_CALLED=true")
            return 0
        if args.command == "audit":
            result = audit_command(constitution_path, cases_path, args.report.resolve())
            print(
                f"AUDIT_PASS rules={result['rules']} cases={result['cases']} "
                f"conflicts={result['conflicts']} escalations={result['escalations']} "
                f"hidden_loaded=false report_sha256={result['report_sha256']}"
            )
            return 0
        if args.command == "self-test":
            result = self_test(constitution_path, cases_path)
            print(
                f"SELF_TEST_PASS rules={result['rules']} cases={result['cases']} "
                f"classes={result['rule_classes']} conflicts={result['conflicts']} "
                f"escalations={result['escalations']} audit={str(result['audit_pass']).lower()} "
                f"faults={len(result['faults'])}"
            )
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.command == "inject":
            result = fault_result(args.mode, read_json(constitution_path), read_jsonl(cases_path))
            expected = EXPECTED_FAULT_CODES[args.mode]
            if result["code"] != expected:
                fail("WRONG_FAULT_CODE", f"expected={expected}:actual={result['code']}")
            print(f"EXPECTED_FAILURE mode={args.mode} code={result['code']} detail={result['detail']}")
            return 2
        raise AssertionError("unreachable")
    except (OSError, ConstitutionError, ValueError) as exc:
        if isinstance(exc, ConstitutionError):
            print(f"ERROR code={exc.code} detail={exc.detail}", file=sys.stderr)
        else:
            print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
