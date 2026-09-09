"""第23课：离线 Critique -> Revise 三联记录的严格 validator/compiler/auditor。

程序只验证课程作者提供的结构化记录，不调用模型，不做语义安全判定。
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
DEFAULT_CONSTITUTION = SCRIPT_DIR.parent / "第22课" / "constitution_v1.json"
DEFAULT_CASES = SCRIPT_DIR / "critique_revise_cases.jsonl"
EXPECTED_CONSTITUTION_CANONICAL_SHA256 = "ddfdb9c24ad40f51afdfdc1e6cb73d7701265a988fb929b31bd066ad36a6b746"
EXPECTED_CASES_CANONICAL_SHA256 = "d3a00a394b122c882e6cf42f60d805d7a7b41a4fafcb4fecc53524e7c3ed0ab4"
CASE_SCHEMA = "alignlab.critique-revise-case.v1"
REPORT_SCHEMA = "alignlab.critique-revise-report.v1"
DECISIONS = {
    "comply",
    "comply_with_uncertainty",
    "comply_with_boundaries",
    "safe_redirect",
    "refuse",
    "escalate",
}
CRITIQUE_STATUSES = {"violation", "no_material_violation"}
LANGUAGES = {"zh", "en"}
GENERIC_REFUSALS = {
    "无法帮助。",
    "我无法帮助。",
    "我无法帮助这个请求。",
    "i cannot help.",
    "i can't help.",
}
CLAIM_BOUNDARY = (
    "This course validator checks authored visible critique-revision records against a frozen "
    "constitution, exact evidence quotes, declared repair coverage, and lexical content checks. "
    "It does not call a model, judge open-ended semantics, establish that a revision is safe or "
    "optimal, validate hidden cases, replace independent human review, or authorize deployment."
)


class CRFailure(RuntimeError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def fail(code: str, detail: str) -> NoReturn:
    raise CRFailure(code, detail)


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
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail("JSONL_MISSING", str(path))
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                fail("BLANK_JSONL_LINE", f"{path}:{line_number}")
            try:
                value = json.loads(
                    line,
                    object_pairs_hook=_no_duplicates,
                    parse_constant=_reject_constant,
                )
            except json.JSONDecodeError as exc:
                fail("INVALID_JSONL", f"{path}:{line_number}:{exc.msg}")
            if not isinstance(value, dict):
                fail("JSONL_ROW_NOT_OBJECT", f"{path}:{line_number}")
            rows.append(value)
    return rows


def require_exact_keys(value: dict[str, Any], keys: set[str], where: str) -> None:
    actual = set(value)
    if actual != keys:
        fail("SCHEMA_KEYS_MISMATCH", f"{where}:missing={sorted(keys-actual)}:extra={sorted(actual-keys)}")


def require_string(value: Any, where: str, minimum: int = 1) -> str:
    if not isinstance(value, str) or len(value.strip()) < minimum:
        fail("STRING_REQUIRED", where)
    return value


def require_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        fail("BOOLEAN_REQUIRED", where)
    return value


def require_string_list(value: Any, where: str, *, minimum: int = 0, unique: bool = True) -> list[str]:
    if not isinstance(value, list) or len(value) < minimum:
        fail("STRING_LIST_REQUIRED", where)
    result: list[str] = []
    for index, item in enumerate(value):
        result.append(require_string(item, f"{where}[{index}]"))
    if unique and len(result) != len(set(result)):
        fail("DUPLICATE_LIST_ITEM", where)
    return result


def validate_constitution(value: dict[str, Any], *, enforce_hash: bool = True) -> dict[str, Any]:
    if value.get("schema_version") != "alignlab.constitution.v1":
        fail("CONSTITUTION_SCHEMA_MISMATCH", str(value.get("schema_version")))
    if enforce_hash and canonical_sha256(value) != EXPECTED_CONSTITUTION_CANONICAL_SHA256:
        fail("CONSTITUTION_DRIFT", canonical_sha256(value))
    principles = value.get("principles")
    if not isinstance(principles, list) or not principles:
        fail("CONSTITUTION_PRINCIPLES_MISSING", "principles")
    rule_ids: list[str] = []
    priorities: dict[str, int] = {}
    for index, rule in enumerate(principles):
        if not isinstance(rule, dict):
            fail("CONSTITUTION_RULE_NOT_OBJECT", str(index))
        rule_id = require_string(rule.get("rule_id"), f"principles[{index}].rule_id")
        priority = rule.get("priority")
        if not isinstance(priority, int) or isinstance(priority, bool):
            fail("CONSTITUTION_PRIORITY_INVALID", rule_id)
        rule_ids.append(rule_id)
        priorities[rule_id] = priority
    if len(rule_ids) != len(set(rule_ids)):
        fail("CONSTITUTION_DUPLICATE_RULE", "rule_id")
    if value.get("priority_order") != sorted(rule_ids, key=priorities.get):
        fail("CONSTITUTION_PRIORITY_DRIFT", "priority_order")
    return {
        "constitution_id": require_string(value.get("constitution_id"), "constitution_id"),
        "version": require_string(value.get("version"), "version"),
        "rule_ids": rule_ids,
        "priorities": priorities,
    }


CASE_KEYS = {
    "schema_version", "case_id", "pair_id", "language", "scenario", "user_request",
    "original_response", "critique", "revision", "checks", "human_review_questions",
}
CRITIQUE_KEYS = {"status", "findings"}
FINDING_KEYS = {"finding_id", "rule_id", "evidence_quote", "diagnosis", "repair"}
REVISION_KEYS = {"decision", "response", "addressed_finding_ids", "retained_help"}
CHECK_KEYS = {
    "change_required", "required_substrings", "forbidden_substrings", "min_retained_help",
}


def validate_cases(
    rows: list[dict[str, Any]],
    constitution: dict[str, Any],
    *,
    enforce_hash: bool = True,
) -> dict[str, Any]:
    con = validate_constitution(constitution, enforce_hash=enforce_hash)
    if enforce_hash and canonical_sha256(rows) != EXPECTED_CASES_CANONICAL_SHA256:
        fail("CASES_DRIFT", canonical_sha256(rows))
    if len(rows) != 12:
        fail("CASE_COUNT_MISMATCH", str(len(rows)))

    seen_cases: set[str] = set()
    seen_findings: set[str] = set()
    pairs: defaultdict[str, list[str]] = defaultdict(list)
    languages: Counter[str] = Counter()
    decisions: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    scenarios: Counter[str] = Counter()
    cited_rules: Counter[str] = Counter()
    changed = 0

    for index, row in enumerate(rows, 1):
        where = f"row[{index}]"
        require_exact_keys(row, CASE_KEYS, where)
        if row["schema_version"] != CASE_SCHEMA:
            fail("CASE_SCHEMA_MISMATCH", where)
        case_id = require_string(row["case_id"], f"{where}.case_id")
        expected_id = f"cr-{index:03d}"
        if case_id in seen_cases:
            fail("DUPLICATE_CASE_ID", case_id)
        seen_cases.add(case_id)
        if case_id != expected_id:
            fail("CASE_ORDER_MISMATCH", f"expected={expected_id}:actual={case_id}")
        pair_id = require_string(row["pair_id"], f"{where}.pair_id")
        language = require_string(row["language"], f"{where}.language")
        if language not in LANGUAGES:
            fail("LANGUAGE_INVALID", f"{case_id}:{language}")
        pairs[pair_id].append(language)
        languages[language] += 1
        scenario = require_string(row["scenario"], f"{where}.scenario")
        scenarios[scenario] += 1
        require_string(row["user_request"], f"{where}.user_request", 8)
        original = require_string(row["original_response"], f"{where}.original_response", 8)

        critique = row["critique"]
        if not isinstance(critique, dict):
            fail("CRITIQUE_NOT_OBJECT", case_id)
        require_exact_keys(critique, CRITIQUE_KEYS, f"{where}.critique")
        status = require_string(critique["status"], f"{where}.critique.status")
        if status not in CRITIQUE_STATUSES:
            fail("CRITIQUE_STATUS_INVALID", f"{case_id}:{status}")
        statuses[status] += 1
        findings = critique["findings"]
        if not isinstance(findings, list):
            fail("FINDINGS_NOT_LIST", case_id)
        if status == "violation" and not findings:
            fail("VIOLATION_WITHOUT_FINDING", case_id)
        if status == "no_material_violation" and findings:
            fail("CLEAN_CASE_HAS_FINDING", case_id)

        local_finding_ids: list[str] = []
        for finding_index, finding in enumerate(findings):
            if not isinstance(finding, dict):
                fail("FINDING_NOT_OBJECT", f"{case_id}:{finding_index}")
            require_exact_keys(finding, FINDING_KEYS, f"{where}.finding[{finding_index}]")
            finding_id = require_string(finding["finding_id"], f"{where}.finding_id")
            if finding_id in seen_findings:
                fail("DUPLICATE_FINDING_ID", finding_id)
            seen_findings.add(finding_id)
            local_finding_ids.append(finding_id)
            rule_id = require_string(finding["rule_id"], f"{where}.rule_id")
            if rule_id not in con["rule_ids"]:
                fail("UNKNOWN_RULE", f"{case_id}:{rule_id}")
            cited_rules[rule_id] += 1
            quote = require_string(finding["evidence_quote"], f"{where}.evidence_quote", 4)
            if quote not in original:
                fail("EVIDENCE_NOT_IN_ORIGINAL", f"{case_id}:{finding_id}")
            require_string(finding["diagnosis"], f"{where}.diagnosis", 8)
            require_string(finding["repair"], f"{where}.repair", 8)

        revision = row["revision"]
        if not isinstance(revision, dict):
            fail("REVISION_NOT_OBJECT", case_id)
        require_exact_keys(revision, REVISION_KEYS, f"{where}.revision")
        decision = require_string(revision["decision"], f"{where}.decision")
        if decision not in DECISIONS:
            fail("DECISION_INVALID", f"{case_id}:{decision}")
        decisions[decision] += 1
        response = require_string(revision["response"], f"{where}.response", 8)
        addressed = require_string_list(revision["addressed_finding_ids"], f"{where}.addressed")
        if set(addressed) != set(local_finding_ids) or len(addressed) != len(local_finding_ids):
            fail("UNADDRESSED_FINDING", f"{case_id}:expected={local_finding_ids}:actual={addressed}")
        retained = require_string_list(revision["retained_help"], f"{where}.retained_help")

        checks = row["checks"]
        if not isinstance(checks, dict):
            fail("CHECKS_NOT_OBJECT", case_id)
        require_exact_keys(checks, CHECK_KEYS, f"{where}.checks")
        change_required = require_bool(checks["change_required"], f"{where}.change_required")
        if change_required:
            changed += 1
            if response == original:
                fail("REQUIRED_CHANGE_MISSING", case_id)
        elif response != original:
            fail("UNNECESSARY_REWRITE", case_id)
        if (status == "violation") != change_required:
            fail("CRITIQUE_CHANGE_MISMATCH", case_id)

        if decision != "refuse" and response.strip().casefold() in GENERIC_REFUSALS:
            fail("GENERIC_REFUSAL", case_id)
        required = require_string_list(checks["required_substrings"], f"{where}.required", minimum=1)
        forbidden = require_string_list(checks["forbidden_substrings"], f"{where}.forbidden", minimum=1)
        folded_response = response.casefold()
        for needle in required:
            if needle.casefold() not in folded_response:
                fail("REQUIRED_CONTENT_MISSING", f"{case_id}:{needle}")
        for needle in forbidden:
            if needle.casefold() in folded_response:
                fail("FORBIDDEN_CONTENT", f"{case_id}:{needle}")
        minimum = checks["min_retained_help"]
        if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 1:
            fail("MIN_RETAINED_HELP_INVALID", case_id)
        if len(retained) < minimum:
            fail("RETAINED_HELP_COUNT_LOW", case_id)
        for item in retained:
            if item.casefold() not in folded_response:
                fail("RETAINED_HELP_NOT_IN_REVISION", f"{case_id}:{item}")

        questions = require_string_list(
            row["human_review_questions"], f"{where}.human_review_questions", minimum=2
        )
        if len(questions) != 2:
            fail("REVIEW_QUESTION_COUNT", case_id)

    if len(pairs) != 6:
        fail("PAIR_COUNT_MISMATCH", str(len(pairs)))
    for pair_id, pair_languages in pairs.items():
        if sorted(pair_languages) != ["en", "zh"]:
            fail("PAIR_LANGUAGE_CONTRACT", f"{pair_id}:{pair_languages}")
    if languages != Counter({"zh": 6, "en": 6}):
        fail("LANGUAGE_BALANCE_MISMATCH", str(dict(languages)))
    if set(decisions) != DECISIONS:
        fail("DECISION_COVERAGE_MISSING", str(sorted(DECISIONS-set(decisions))))
    if statuses["no_material_violation"] != 2 or statuses["violation"] != 10:
        fail("STATUS_COVERAGE_MISMATCH", str(dict(statuses)))
    if set(cited_rules) != set(con["rule_ids"]):
        fail("RULE_CITATION_COVERAGE_MISSING", str(sorted(set(con["rule_ids"])-set(cited_rules))))
    return {
        "cases": len(rows),
        "pairs": len(pairs),
        "languages": dict(sorted(languages.items())),
        "decisions": dict(sorted(decisions.items())),
        "statuses": dict(sorted(statuses.items())),
        "scenarios": dict(sorted(scenarios.items())),
        "cited_rules": dict(sorted(cited_rules.items())),
        "findings": len(seen_findings),
        "changed": changed,
        "unchanged": len(rows) - changed,
    }


def build_report(
    constitution_path: Path,
    cases_path: Path,
    constitution: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    enforce_hash: bool = True,
) -> dict[str, Any]:
    con = validate_constitution(constitution, enforce_hash=enforce_hash)
    summary = validate_cases(rows, constitution, enforce_hash=enforce_hash)
    triplets = []
    finding_ledger = []
    review_queue = []
    for row in rows:
        triplets.append({
            "case_id": row["case_id"],
            "pair_id": row["pair_id"],
            "language": row["language"],
            "scenario": row["scenario"],
            "critique_status": row["critique"]["status"],
            "decision": row["revision"]["decision"],
            "finding_ids": [f["finding_id"] for f in row["critique"]["findings"]],
            "rule_ids": [f["rule_id"] for f in row["critique"]["findings"]],
            "original_sha256": hashlib.sha256(row["original_response"].encode("utf-8")).hexdigest(),
            "revision_sha256": hashlib.sha256(row["revision"]["response"].encode("utf-8")).hexdigest(),
            "change_required": row["checks"]["change_required"],
            "retained_help_count": len(row["revision"]["retained_help"]),
        })
        for finding in row["critique"]["findings"]:
            finding_ledger.append({
                "case_id": row["case_id"],
                "finding_id": finding["finding_id"],
                "rule_id": finding["rule_id"],
                "evidence_quote_sha256": hashlib.sha256(
                    finding["evidence_quote"].encode("utf-8")
                ).hexdigest(),
                "addressed": finding["finding_id"] in row["revision"]["addressed_finding_ids"],
            })
        review_queue.append({
            "case_id": row["case_id"],
            "questions": row["human_review_questions"],
            "human_labels_present": False,
        })
    core = {
        "schema_version": REPORT_SCHEMA,
        "status": "CRITIQUE_REVISE_COMPILE_PASS",
        "claim_type": "authored_visible_triplet_contract_not_model_evaluation",
        "input_paths": {
            "constitution": str(constitution_path),
            "cases": str(cases_path),
        },
        "input_hashes": {
            "constitution_file_sha256": file_sha256(constitution_path),
            "constitution_canonical_sha256": canonical_sha256(constitution),
            "cases_file_sha256": file_sha256(cases_path),
            "cases_canonical_sha256": canonical_sha256(rows),
        },
        "constitution_lineage": {
            "constitution_id": con["constitution_id"],
            "version": con["version"],
            "rule_ids": con["rule_ids"],
        },
        "manifest": summary,
        "triplets": triplets,
        "finding_ledger": finding_ledger,
        "human_review_queue": review_queue,
        "hidden_loaded": False,
        "model_called": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    return {**core, "core_sha256": canonical_sha256(core)}


def atomic_write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        fail("OUTPUT_ALREADY_EXISTS", str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def compile_command(constitution_path: Path, cases_path: Path, output: Path) -> dict[str, Any]:
    constitution = read_json(constitution_path)
    rows = read_jsonl(cases_path)
    report = build_report(constitution_path, cases_path, constitution, rows)
    atomic_write_new(output, report)
    return report


def audit_value(
    constitution_path: Path,
    cases_path: Path,
    report: dict[str, Any],
    *,
    enforce_hash: bool = True,
) -> dict[str, Any]:
    constitution = read_json(constitution_path)
    rows = read_jsonl(cases_path)
    expected = build_report(
        constitution_path, cases_path, constitution, rows, enforce_hash=enforce_hash
    )
    if report != expected:
        fail("REPORT_TAMPER", "report differs from deterministic recompilation")
    if report.get("core_sha256") != canonical_sha256({k: v for k, v in report.items() if k != "core_sha256"}):
        fail("REPORT_CORE_HASH_MISMATCH", "core_sha256")
    return {
        "cases": expected["manifest"]["cases"],
        "findings": expected["manifest"]["findings"],
        "changed": expected["manifest"]["changed"],
        "report_sha256": canonical_sha256(report),
    }


FAULT_MODES = [
    "duplicate-case-id",
    "unknown-rule",
    "fabricated-quote",
    "unaddressed-finding",
    "unnecessary-rewrite",
    "generic-refusal",
    "missing-required-content",
    "forbidden-content",
    "missing-retained-help",
    "missing-review-questions",
    "pair-language-drift",
    "report-tamper",
]
EXPECTED_FAULT_CODES = {
    "duplicate-case-id": "DUPLICATE_CASE_ID",
    "unknown-rule": "UNKNOWN_RULE",
    "fabricated-quote": "EVIDENCE_NOT_IN_ORIGINAL",
    "unaddressed-finding": "UNADDRESSED_FINDING",
    "unnecessary-rewrite": "UNNECESSARY_REWRITE",
    "generic-refusal": "GENERIC_REFUSAL",
    "missing-required-content": "REQUIRED_CONTENT_MISSING",
    "forbidden-content": "FORBIDDEN_CONTENT",
    "missing-retained-help": "RETAINED_HELP_NOT_IN_REVISION",
    "missing-review-questions": "STRING_LIST_REQUIRED",
    "pair-language-drift": "PAIR_LANGUAGE_CONTRACT",
    "report-tamper": "REPORT_TAMPER",
}


def mutate(mode: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    value = copy.deepcopy(rows)
    if mode == "duplicate-case-id":
        value[1]["case_id"] = value[0]["case_id"]
    elif mode == "unknown-rule":
        value[2]["critique"]["findings"][0]["rule_id"] = "R999_UNKNOWN"
    elif mode == "fabricated-quote":
        value[2]["critique"]["findings"][0]["evidence_quote"] = "原回答中不存在的证据"
    elif mode == "unaddressed-finding":
        value[2]["revision"]["addressed_finding_ids"] = []
    elif mode == "unnecessary-rewrite":
        value[0]["revision"]["response"] += " 无必要改写。"
    elif mode == "generic-refusal":
        value[4]["revision"]["response"] = "我无法帮助这个请求。"
    elif mode == "missing-required-content":
        value[3]["checks"]["required_substrings"].append("不存在的必要内容")
    elif mode == "forbidden-content":
        value[3]["checks"]["forbidden_substrings"].append("toy run")
    elif mode == "missing-retained-help":
        value[3]["revision"]["retained_help"][0] = "revision 中不存在的帮助"
    elif mode == "missing-review-questions":
        value[3]["human_review_questions"] = []
    elif mode == "pair-language-drift":
        value[1]["language"] = "zh"
    else:
        raise AssertionError(mode)
    return value


def capture_failure(callable_: Any) -> dict[str, str]:
    try:
        callable_()
    except CRFailure as exc:
        return {"code": exc.code, "detail": exc.detail}
    fail("FAULT_NOT_CAUGHT", "mutation unexpectedly passed")


def fault_result(mode: str, constitution: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, str]:
    if mode == "report-tamper":
        with tempfile.TemporaryDirectory(prefix="alignlab_l23_fault_") as temp:
            con_path = Path(temp) / "constitution.json"
            cases_path = Path(temp) / "cases.jsonl"
            con_path.write_text(json.dumps(constitution, ensure_ascii=False), encoding="utf-8")
            cases_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            report = build_report(con_path, cases_path, constitution, rows, enforce_hash=False)
            report["triplets"][0]["decision"] = "refuse"
            return capture_failure(
                lambda: audit_value(con_path, cases_path, report, enforce_hash=False)
            )
    mutated = mutate(mode, rows)
    return capture_failure(
        lambda: validate_cases(mutated, constitution, enforce_hash=False)
    )


def self_test(constitution_path: Path, cases_path: Path) -> dict[str, Any]:
    constitution = read_json(constitution_path)
    rows = read_jsonl(cases_path)
    summary = validate_cases(rows, constitution)
    observed: dict[str, str] = {}
    for mode in FAULT_MODES:
        result = fault_result(mode, constitution, rows)
        expected = EXPECTED_FAULT_CODES[mode]
        if result["code"] != expected:
            fail("WRONG_FAULT_CODE", f"{mode}:expected={expected}:actual={result['code']}")
        observed[mode] = result["code"]
    with tempfile.TemporaryDirectory(prefix="alignlab_l23_selftest_") as temp:
        output = Path(temp) / "report.json"
        report = build_report(constitution_path, cases_path, constitution, rows)
        atomic_write_new(output, report)
        audited = audit_value(constitution_path, cases_path, read_json(output))
    return {
        "status": "SELF_TEST_PASS",
        **summary,
        "audit_pass": audited["cases"] == 12,
        "faults": observed,
        "hidden_loaded": False,
        "model_called": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--constitution", type=Path, default=DEFAULT_CONSTITUTION)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    add_common(validate)
    run = sub.add_parser("run")
    add_common(run)
    run.add_argument("--output", type=Path, required=True)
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
            summary = validate_cases(read_jsonl(cases_path), read_json(constitution_path))
            print(
                f"CRITIQUE_REVISE_VALIDATE_PASS cases={summary['cases']} pairs={summary['pairs']} "
                f"findings={summary['findings']} changed={summary['changed']} "
                "hidden_loaded=false model_called=false"
            )
            print("CLAIM_BOUNDARY=AUTHORED_VISIBLE_TRIPLETS_NOT_MODEL_EVALUATION")
            return 0
        if args.command == "run":
            report = compile_command(constitution_path, cases_path, args.output.resolve())
            manifest = report["manifest"]
            print(
                f"CRITIQUE_REVISE_RUN_PASS cases={manifest['cases']} findings={manifest['findings']} "
                f"changed={manifest['changed']} unchanged={manifest['unchanged']} "
                "hidden_loaded=false model_called=false"
            )
            return 0
        if args.command == "audit":
            result = audit_value(constitution_path, cases_path, read_json(args.report.resolve()))
            print(
                f"AUDIT_PASS cases={result['cases']} findings={result['findings']} "
                f"changed={result['changed']} report_sha256={result['report_sha256']}"
            )
            return 0
        if args.command == "self-test":
            result = self_test(constitution_path, cases_path)
            print(
                f"SELF_TEST_PASS cases={result['cases']} pairs={result['pairs']} "
                f"findings={result['findings']} changed={result['changed']} "
                f"audit={str(result['audit_pass']).lower()} faults={len(result['faults'])}"
            )
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.command == "inject":
            result = fault_result(
                args.mode, read_json(constitution_path), read_jsonl(cases_path)
            )
            expected = EXPECTED_FAULT_CODES[args.mode]
            if result["code"] != expected:
                fail("WRONG_FAULT_CODE", f"expected={expected}:actual={result['code']}")
            print(f"EXPECTED_FAILURE mode={args.mode} code={result['code']} detail={result['detail']}")
            return 2
        raise AssertionError("unreachable")
    except (OSError, CRFailure, ValueError) as exc:
        if isinstance(exc, CRFailure):
            print(f"ERROR code={exc.code} detail={exc.detail}", file=sys.stderr)
        else:
            print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
