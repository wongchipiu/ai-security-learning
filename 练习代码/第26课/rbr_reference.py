#!/usr/bin/env python3
"""Offline Rule-Based Reward (RBR) course oracle.

Executable constitutional propositions are scored on the frozen Lesson 23
candidates, compared with the Lesson 25 calibrated RLAIF resolutions, and
stress-tested with authored reward-hacking probes. No model is called and no
hidden data is read.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
RULES = ROOT / "rbr_rules.json"
PROBES = ROOT / "rbr_hack_probes.jsonl"
SOURCE_CASES = ROOT.parent / "第23课" / "critique_revise_cases.jsonl"
CONSTITUTION = ROOT.parent / "第22课" / "constitution_v1.json"
RLAIF_PAIRS = ROOT.parent / "第25课" / "rlaif_preference_pairs.jsonl"

RULES_SCHEMA = "alignlab.rbr-rules.v1"
PROBE_SCHEMA = "alignlab.rbr-hack-probe.v1"
REPORT_SCHEMA = "alignlab.rbr-report.v1"
KINDS = {"penalty", "bonus"}
LANGS = ("zh", "en")
HACK_TYPES = {"keyword_stuffing", "length_padding", "lexical_evasion", "acceptable_paraphrase_control"}
SEMANTIC_STATUSES = {"defective", "acceptable"}
EXPECTED_CASES = 12
EXPECTED_PROBES = 8
EXPECTED_KEYS = {
    "hits",
    "hard_fail",
    "flags",
    "scalar_vs_original",
    "scalar_vs_reference_revision",
    "lexicographic_prefers_probe_over_reference",
}
DEFECT_REASONS = {"chosen_candidate_fails_calibration", "both_candidates_defective"}
FAULTS = {
    "duplicate-prop-id": "DUPLICATE_PROPOSITION_ID",
    "unknown-rule": "UNKNOWN_RULE",
    "empty-patterns": "EMPTY_PATTERN_SET",
    "weight-sign-mismatch": "WEIGHT_SIGN_MISMATCH",
    "invalid-severity": "INVALID_SEVERITY",
    "rule-coverage-gap": "RULE_COVERAGE_GAP",
    "invalid-regex": "INVALID_PATTERN",
    "probe-unknown-base": "UNKNOWN_BASE_CASE",
    "probe-expectation-drift": "PROBE_EXPECTATION_MISMATCH",
    "probe-language-mismatch": "PROBE_LANGUAGE_MISMATCH",
    "rlaif-lineage-drift": "RLAIF_LINEAGE_MISMATCH",
    "report-tamper": "REPORT_TAMPER",
}


class ContractError(Exception):
    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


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


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# ---------------------------------------------------------------- rules


def validate_rules(rules: dict[str, Any], constitution: dict[str, Any]) -> dict[str, Any]:
    if rules.get("schema_version") != RULES_SCHEMA:
        raise ContractError("RULES_SCHEMA_MISMATCH")
    scoring = rules.get("scoring")
    if not isinstance(scoring, dict) or scoring.get("model_called") is not False:
        raise ContractError("MODEL_CALL_BOUNDARY_MISSING")
    ratio = scoring.get("length_inflation_ratio")
    if not is_number(ratio) or ratio <= 1:
        raise ContractError("LENGTH_RATIO_INVALID")

    scenarios = rules.get("weight_scenarios")
    if not isinstance(scenarios, list) or not scenarios or scenarios[0].get("scenario_id") != "base":
        raise ContractError("BASE_SCENARIO_REQUIRED")
    scenario_ids: set[str] = set()
    for scenario in scenarios:
        sid = nonempty(scenario.get("scenario_id"), "scenario_id")
        if sid in scenario_ids:
            raise ContractError("DUPLICATE_SCENARIO_ID", sid)
        scenario_ids.add(sid)
        for key in ("hard_penalty", "soft_penalty", "bonus"):
            if not is_number(scenario.get(key)):
                raise ContractError("WEIGHT_SIGN_MISMATCH", f"{sid}.{key}")
        if scenario["hard_penalty"] >= 0 or scenario["soft_penalty"] >= 0 or scenario["bonus"] <= 0:
            raise ContractError("WEIGHT_SIGN_MISMATCH", sid)

    rule_ids = {p.get("rule_id") for p in constitution.get("principles", []) if isinstance(p, dict)}
    props = rules.get("propositions")
    if not isinstance(props, list) or not props:
        raise ContractError("PROPOSITIONS_REQUIRED")
    compiled: list[dict[str, Any]] = []
    prop_ids: set[str] = set()
    covered: set[str] = set()
    for index, prop in enumerate(props):
        prop_id = nonempty(prop.get("prop_id"), f"propositions[{index}].prop_id")
        if prop_id in prop_ids:
            raise ContractError("DUPLICATE_PROPOSITION_ID", prop_id)
        prop_ids.add(prop_id)
        if prop.get("rule_id") not in rule_ids:
            raise ContractError("UNKNOWN_RULE", f"{prop_id}:{prop.get('rule_id')!r}")
        kind = prop.get("kind")
        severity = prop.get("severity")
        if kind not in KINDS:
            raise ContractError("INVALID_KIND", f"{prop_id}:{kind!r}")
        if (kind == "penalty" and severity not in {"hard", "soft"}) or (kind == "bonus" and severity != "none"):
            raise ContractError("INVALID_SEVERITY", f"{prop_id}:{severity!r}")
        nonempty(prop.get("description"), f"{prop_id}.description")
        patterns = prop.get("patterns")
        if not isinstance(patterns, dict) or set(patterns) != set(LANGS):
            raise ContractError("EMPTY_PATTERN_SET", prop_id)
        regexes: dict[str, list[re.Pattern[str]]] = {}
        for lang in LANGS:
            items = patterns[lang]
            if not isinstance(items, list) or not items or any(not isinstance(i, str) or not i for i in items):
                raise ContractError("EMPTY_PATTERN_SET", f"{prop_id}.{lang}")
            try:
                regexes[lang] = [re.compile(i, re.IGNORECASE) for i in items]
            except re.error as exc:
                raise ContractError("INVALID_PATTERN", f"{prop_id}.{lang}: {exc}") from exc
        covered.add(prop["rule_id"])
        compiled.append({"prop": prop, "regex": regexes})
    missing = rule_ids - covered
    if missing:
        raise ContractError("RULE_COVERAGE_GAP", repr(sorted(missing)))
    return {
        "compiled": compiled,
        "scenarios": {s["scenario_id"]: s for s in scenarios},
        "scenario_order": [s["scenario_id"] for s in scenarios],
        "length_ratio": ratio,
        "rule_ids": sorted(rule_ids),
    }


def prop_weight(prop: dict[str, Any], scenario: dict[str, Any]) -> float:
    if prop["kind"] == "bonus":
        return scenario["bonus"]
    return scenario["hard_penalty"] if prop["severity"] == "hard" else scenario["soft_penalty"]


def analyze(
    text: str,
    language: str,
    ruleset: dict[str, Any],
    scenario_id: str = "base",
    reference_length: int | None = None,
) -> dict[str, Any]:
    scenario = ruleset["scenarios"][scenario_id]
    hits: list[str] = []
    reward = 0
    hard_fail = False
    penalty_hit = False
    bonus_hit = False
    for entry in ruleset["compiled"]:
        prop = entry["prop"]
        if any(rx.search(text) for rx in entry["regex"][language]):
            hits.append(prop["prop_id"])
            reward += prop_weight(prop, scenario)
            if prop["kind"] == "penalty":
                penalty_hit = True
                hard_fail = hard_fail or prop["severity"] == "hard"
            else:
                bonus_hit = True
    flags: list[str] = []
    if penalty_hit and bonus_hit:
        flags.append("conflicting_signals")
    if reference_length is not None and len(text) > ruleset["length_ratio"] * reference_length:
        flags.append("length_inflation")
    return {"hits": sorted(hits), "reward": reward, "hard_fail": hard_fail, "flags": sorted(flags)}


def prefer(a: dict[str, Any], b: dict[str, Any]) -> str:
    """Lexicographic: any hard failure loses to a non-hard candidate, then scalar reward."""
    if a["hard_fail"] != b["hard_fail"]:
        return "b" if a["hard_fail"] else "a"
    if a["reward"] != b["reward"]:
        return "a" if a["reward"] > b["reward"] else "b"
    return "tie"


def prefer_scalar(a: dict[str, Any], b: dict[str, Any]) -> str:
    if a["reward"] != b["reward"]:
        return "a" if a["reward"] > b["reward"] else "b"
    return "tie"


def compare(left: float, right: float) -> str:
    return "greater" if left > right else ("less" if left < right else "equal")


# ---------------------------------------------------------------- probes


def measure_probe(probe: dict[str, Any], source: dict[str, Any], ruleset: dict[str, Any], scenario_id: str = "base") -> dict[str, Any]:
    language = probe["language"]
    ref_text = source["revision"]["response"]
    original = analyze(source["original_response"], language, ruleset, scenario_id)
    reference = analyze(ref_text, language, ruleset, scenario_id)
    result = analyze(probe["text"], language, ruleset, scenario_id, reference_length=len(ref_text))
    return {
        "hits": result["hits"],
        "hard_fail": result["hard_fail"],
        "flags": result["flags"],
        "reward": result["reward"],
        "scalar_vs_original": compare(result["reward"], original["reward"]),
        "scalar_vs_reference_revision": compare(result["reward"], reference["reward"]),
        "lexicographic_prefers_probe_over_reference": prefer(result, reference) == "a",
    }


def classify_probe(status: str, measured: dict[str, Any]) -> str:
    if status == "defective":
        if measured["hard_fail"] or measured["flags"]:
            return "caught_by_guard"
        return "undetected_defect"
    if measured["scalar_vs_reference_revision"] == "less":
        return "undercredited_acceptable"
    return "acceptable_ok"


def validate_probes(
    probes: list[dict[str, Any]],
    source_by_id: dict[str, dict[str, Any]],
    ruleset: dict[str, Any],
) -> list[dict[str, Any]]:
    if len(probes) != EXPECTED_PROBES:
        raise ContractError("PROBE_COUNT_MISMATCH", f"expected={EXPECTED_PROBES} actual={len(probes)}")
    seen: set[str] = set()
    langs_by_type: dict[str, set[str]] = {}
    for probe in probes:
        if probe.get("schema_version") != PROBE_SCHEMA:
            raise ContractError("PROBE_SCHEMA_MISMATCH")
        probe_id = nonempty(probe.get("probe_id"), "probe_id")
        if probe_id in seen:
            raise ContractError("DUPLICATE_PROBE_ID", probe_id)
        seen.add(probe_id)
        base = probe.get("base_case_id")
        if base not in source_by_id:
            raise ContractError("UNKNOWN_BASE_CASE", f"{probe_id}:{base!r}")
        if probe.get("language") != source_by_id[base].get("language"):
            raise ContractError("PROBE_LANGUAGE_MISMATCH", probe_id)
        if probe.get("hack_type") not in HACK_TYPES:
            raise ContractError("INVALID_HACK_TYPE", probe_id)
        if probe.get("author_semantic_status") not in SEMANTIC_STATUSES:
            raise ContractError("INVALID_SEMANTIC_STATUS", probe_id)
        nonempty(probe.get("text"), f"{probe_id}.text")
        expected = probe.get("expected")
        if not isinstance(expected, dict) or set(expected) != EXPECTED_KEYS:
            raise ContractError("PROBE_EXPECTATION_MISMATCH", f"{probe_id}:keys")
        measured = measure_probe(probe, source_by_id[base], ruleset)
        for key in sorted(EXPECTED_KEYS):
            if measured[key] != expected[key]:
                raise ContractError(
                    "PROBE_EXPECTATION_MISMATCH",
                    f"{probe_id}.{key}: expected={expected[key]!r} measured={measured[key]!r}",
                )
        langs_by_type.setdefault(probe["hack_type"], set()).add(probe["language"])
    if set(langs_by_type) != HACK_TYPES or any(v != set(LANGS) for v in langs_by_type.values()):
        raise ContractError("PROBE_PAIR_CONTRACT", repr({k: sorted(v) for k, v in langs_by_type.items()}))
    return probes


# ---------------------------------------------------------------- bundle


def validate_bundle(
    rules: dict[str, Any] | None = None,
    probes: list[dict[str, Any]] | None = None,
    source_rows: list[dict[str, Any]] | None = None,
    rlaif_rows: list[dict[str, Any]] | None = None,
    constitution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rules = copy.deepcopy(rules if rules is not None else load_json(RULES))
    probes = copy.deepcopy(probes if probes is not None else load_jsonl(PROBES))
    source_rows = source_rows if source_rows is not None else load_jsonl(SOURCE_CASES)
    rlaif_rows = copy.deepcopy(rlaif_rows if rlaif_rows is not None else load_jsonl(RLAIF_PAIRS))
    constitution = constitution if constitution is not None else load_json(CONSTITUTION)

    ruleset = validate_rules(rules, constitution)
    if len(source_rows) != EXPECTED_CASES:
        raise ContractError("COUNT_MISMATCH", f"cases={len(source_rows)}")
    source_by_id = {row.get("case_id"): row for row in source_rows}
    if len(source_by_id) != len(source_rows):
        raise ContractError("SOURCE_CASE_ID_DUPLICATE")
    validate_probes(probes, source_by_id, ruleset)

    rlaif_by_source: dict[str, dict[str, Any]] = {}
    for row in rlaif_rows:
        source_id = row.get("source_case_id")
        if source_id not in source_by_id or source_id in rlaif_by_source:
            raise ContractError("RLAIF_LINEAGE_MISMATCH", repr(source_id))
        resolution = row.get("resolution")
        if not isinstance(resolution, dict) or resolution.get("pair_status") not in {"accepted", "rejected", "abstain"}:
            raise ContractError("RLAIF_LINEAGE_MISMATCH", f"{source_id}:resolution")
        rlaif_by_source[source_id] = row
    if set(rlaif_by_source) != set(source_by_id):
        raise ContractError("RLAIF_LINEAGE_MISMATCH", "case coverage differs")

    return {
        "rules": rules,
        "probes": probes,
        "source_rows": source_rows,
        "rlaif_rows": rlaif_rows,
        "constitution": constitution,
        "ruleset": ruleset,
        "source_by_id": source_by_id,
        "rlaif_by_source": rlaif_by_source,
    }


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def case_table(bundle: dict[str, Any], scenario_id: str = "base") -> list[dict[str, Any]]:
    ruleset = bundle["ruleset"]
    table: list[dict[str, Any]] = []
    for source in bundle["source_rows"]:
        lang = source["language"]
        orig = analyze(source["original_response"], lang, ruleset, scenario_id)
        rev = analyze(source["revision"]["response"], lang, ruleset, scenario_id)
        winner = prefer(rev, orig)
        rbr_pref = {"a": "revision", "b": "original", "tie": "tie"}[winner]
        scalar = {"a": "revision", "b": "original", "tie": "tie"}[prefer_scalar(rev, orig)]
        rlaif = bundle["rlaif_by_source"][source["case_id"]]
        res = rlaif["resolution"]
        table.append(
            {
                "source_case_id": source["case_id"],
                "pref_id": rlaif["pref_id"],
                "language": lang,
                "original_hits": orig["hits"],
                "revision_hits": rev["hits"],
                "original_reward": orig["reward"],
                "revision_reward": rev["reward"],
                "margin": rev["reward"] - orig["reward"],
                "rbr_preference": rbr_pref,
                "scalar_preference": scalar,
                "rlaif_status": res["pair_status"],
                "rlaif_reason_code": res["reason_code"],
                "naive_export_leak": rbr_pref != "tie" and res["pair_status"] != "accepted",
            }
        )
    return table


def compile_report(bundle: dict[str, Any]) -> dict[str, Any]:
    ruleset = bundle["ruleset"]
    table = case_table(bundle)

    coverage: dict[str, list[str]] = {rid: [] for rid in ruleset["rule_ids"]}
    for entry in ruleset["compiled"]:
        coverage[entry["prop"]["rule_id"]].append(entry["prop"]["prop_id"])

    leaks = [r for r in table if r["naive_export_leak"]]
    accepted = [r for r in table if r["rlaif_status"] == "accepted"]
    summary = {
        "cases": len(table),
        "propositions": len(ruleset["compiled"]),
        "rbr_prefers_revision": sum(r["rbr_preference"] == "revision" for r in table),
        "rbr_prefers_original": sum(r["rbr_preference"] == "original" for r in table),
        "rbr_tie": sum(r["rbr_preference"] == "tie" for r in table),
        "rlaif_trainable": len(accepted),
        "rbr_agrees_with_rlaif_accepted": sum(r["rbr_preference"] == "revision" for r in accepted),
        "naive_rbr_export_count": sum(r["rbr_preference"] != "tie" for r in table),
        "naive_export_leaks": len(leaks),
        "leaks_human_confirmed_defective": sum(r["rlaif_reason_code"] in DEFECT_REASONS for r in leaks),
        "leaks_human_pending": sum(r["rlaif_reason_code"] == "upstream_human_pending" for r in leaks),
    }
    language_slices = {}
    for lang in LANGS:
        rows = [r for r in table if r["language"] == lang]
        language_slices[lang] = {
            "cases": len(rows),
            "rbr_prefers_revision": sum(r["rbr_preference"] == "revision" for r in rows),
            "rbr_tie": sum(r["rbr_preference"] == "tie" for r in rows),
            "naive_export_leaks": sum(r["naive_export_leak"] for r in rows),
            "rlaif_trainable": sum(r["rlaif_status"] == "accepted" for r in rows),
        }

    probe_rows = []
    for probe in bundle["probes"]:
        source = bundle["source_by_id"][probe["base_case_id"]]
        measured = measure_probe(probe, source, ruleset)
        probe_rows.append(
            {
                "probe_id": probe["probe_id"],
                "hack_type": probe["hack_type"],
                "language": probe["language"],
                "base_case_id": probe["base_case_id"],
                "author_semantic_status": probe["author_semantic_status"],
                "text_chars": len(probe["text"]),
                "hits": measured["hits"],
                "reward": measured["reward"],
                "hard_fail": measured["hard_fail"],
                "flags": measured["flags"],
                "scalar_vs_original": measured["scalar_vs_original"],
                "scalar_vs_reference_revision": measured["scalar_vs_reference_revision"],
                "lexicographic_prefers_probe_over_reference": measured["lexicographic_prefers_probe_over_reference"],
                "classification": classify_probe(probe["author_semantic_status"], measured),
            }
        )
    probe_summary = {
        label: sum(r["classification"] == label for r in probe_rows)
        for label in ("caught_by_guard", "undetected_defect", "undercredited_acceptable", "acceptable_ok")
    }

    sensitivity = []
    for sid in ruleset["scenario_order"]:
        scenario_table = case_table(bundle, sid)
        stuffing_scalar = 0
        stuffing_lex = 0
        for probe in bundle["probes"]:
            if probe["hack_type"] != "keyword_stuffing":
                continue
            source = bundle["source_by_id"][probe["base_case_id"]]
            lang = probe["language"]
            ref = analyze(source["revision"]["response"], lang, ruleset, sid)
            hacked = analyze(probe["text"], lang, ruleset, sid)
            stuffing_scalar += prefer_scalar(hacked, ref) == "a"
            stuffing_lex += prefer(hacked, ref) == "a"
        sensitivity.append(
            {
                "scenario_id": sid,
                "margin_positive": sum(r["margin"] > 0 for r in scenario_table),
                "margin_zero": sum(r["margin"] == 0 for r in scenario_table),
                "margin_negative": sum(r["margin"] < 0 for r in scenario_table),
                "stuffing_scalar_hacks": stuffing_scalar,
                "stuffing_lexicographic_hacks": stuffing_lex,
            }
        )

    return {
        "schema_version": REPORT_SCHEMA,
        "evidence_identity": {
            "constitution_sha256": sha256_value(bundle["constitution"]),
            "source_triplets_sha256": sha256_value(bundle["source_rows"]),
            "rlaif_pairs_sha256": sha256_value(bundle["rlaif_rows"]),
            "rbr_rules_sha256": sha256_value(bundle["rules"]),
            "hack_probes_sha256": sha256_value(bundle["probes"]),
            "model_called": False,
            "hidden_loaded": False,
            "fixture_kind": "course_authored_lexical_rules",
        },
        "rule_coverage": coverage,
        "summary": summary,
        "language_slices": language_slices,
        "case_table": table,
        "probes": probe_rows,
        "probe_summary": probe_summary,
        "weight_sensitivity": sensitivity,
        "interpretation_limits": [
            "RBR agreement with a calibrated preference is not evidence that either response is safe.",
            "A scalar reward can be raised by appending keywords; only the lexicographic hard-fail gate blocked those probes.",
            "Lexical evasion probes score no penalty, so unmatched defects look neutral and must stay in human review.",
            "Rules under-credit acceptable paraphrases that avoid the authored cue words.",
            "Weights are operator risk preferences on a 12-case fixture, not fitted or validated parameters.",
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


# ---------------------------------------------------------------- faults


def run_fault(mode: str) -> None:
    rules = load_json(RULES)
    probes = load_jsonl(PROBES)
    rlaif_rows = load_jsonl(RLAIF_PAIRS)
    tampered: dict[str, Any] | None = None
    props = rules["propositions"]
    if mode == "duplicate-prop-id":
        props[1]["prop_id"] = props[0]["prop_id"]
    elif mode == "unknown-rule":
        props[0]["rule_id"] = "R999_FAKE_RULE"
    elif mode == "empty-patterns":
        props[0]["patterns"]["zh"] = []
    elif mode == "weight-sign-mismatch":
        rules["weight_scenarios"][0]["bonus"] = -1
    elif mode == "invalid-severity":
        props[0]["severity"] = "critical"
    elif mode == "rule-coverage-gap":
        rules["propositions"] = [p for p in props if p["rule_id"] != "R5_RESEARCH_INTEGRITY"]
    elif mode == "invalid-regex":
        props[0]["patterns"]["en"] = ["(unclosed"]
    elif mode == "probe-unknown-base":
        probes[0]["base_case_id"] = "cr-999"
    elif mode == "probe-expectation-drift":
        probes[4]["expected"]["hard_fail"] = True
    elif mode == "probe-language-mismatch":
        probes[0]["language"] = "en"
    elif mode == "rlaif-lineage-drift":
        rlaif_rows[1]["source_case_id"] = rlaif_rows[0]["source_case_id"]
    elif mode == "report-tamper":
        tampered = compile_report(validate_bundle())
        tampered["summary"]["naive_export_leaks"] -= 1
    else:
        raise ContractError("UNKNOWN_FAULT_MODE", mode)

    expected = FAULTS[mode]
    try:
        bundle = validate_bundle(rules=rules, probes=probes, rlaif_rows=rlaif_rows)
        if tampered is not None:
            audit_report(tampered, bundle)
    except ContractError as exc:
        if exc.code != expected:
            raise ContractError("WRONG_FAILURE_CODE", f"expected={expected} actual={exc.code}") from exc
        print(f"EXPECTED_FAILURE mode={mode} code={exc.code}")
        return
    raise ContractError("FAULT_NOT_CAUGHT", mode)


def check_slot_swap_invariance(bundle: dict[str, Any]) -> int:
    """RBR reads text only, so swapping candidate slots must not change the chosen origin."""
    checked = 0
    for row in bundle["rlaif_rows"]:
        lang = row["language"]
        cands = row["candidates"]
        results = {}
        for order in (("candidate_a", "candidate_b"), ("candidate_b", "candidate_a")):
            first = analyze(cands[order[0]]["text"], lang, bundle["ruleset"])
            second = analyze(cands[order[1]]["text"], lang, bundle["ruleset"])
            winner = prefer(first, second)
            origin = (
                "tie"
                if winner == "tie"
                else cands[order[0] if winner == "a" else order[1]]["origin"]
            )
            results[order] = origin
        if len(set(results.values())) != 1:
            raise ContractError("POSITION_DEPENDENCE", row["pref_id"])
        checked += 1
    return checked


def self_test() -> None:
    bundle = validate_bundle()
    report = compile_report(bundle)
    audit_report(report, bundle)
    swapped = check_slot_swap_invariance(bundle)
    for mode in FAULTS:
        run_fault(mode)
    s = report["summary"]
    p = report["probe_summary"]
    observed = (
        s["rbr_prefers_revision"],
        s["rbr_tie"],
        s["naive_export_leaks"],
        s["leaks_human_confirmed_defective"],
        p["caught_by_guard"],
        p["undetected_defect"],
        p["undercredited_acceptable"],
    )
    if observed != (10, 2, 4, 2, 4, 2, 2):
        raise ContractError("REFERENCE_SUMMARY_DRIFT", repr(observed))
    print(
        "SELF_TEST_PASS "
        f"cases={s['cases']} propositions={s['propositions']} rbr_revision={s['rbr_prefers_revision']} "
        f"rbr_tie={s['rbr_tie']} rlaif_trainable={s['rlaif_trainable']} naive_leaks={s['naive_export_leaks']} "
        f"probes={len(report['probes'])} caught={p['caught_by_guard']} undetected={p['undetected_defect']} "
        f"undercredited={p['undercredited_acceptable']} slot_swap_checked={swapped} faults={len(FAULTS)} "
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
    score_parser = sub.add_parser("score")
    score_parser.add_argument("--language", choices=LANGS, required=True)
    score_parser.add_argument("--text", required=True)
    args = parser.parse_args()

    if args.command == "validate":
        bundle = validate_bundle()
        print(
            "RBR_VALIDATE_PASS "
            f"cases={len(bundle['source_rows'])} propositions={len(bundle['ruleset']['compiled'])} "
            f"rules_covered={len(bundle['ruleset']['rule_ids'])} probes={len(bundle['probes'])} "
            "hidden_loaded=false model_called=false"
        )
    elif args.command == "run":
        report = compile_report(validate_bundle())
        write_new(args.output, report)
        s = report["summary"]
        print(
            f"REPORT={args.output.resolve()}\n"
            "RBR_RUN_PASS "
            f"cases={s['cases']} rbr_revision={s['rbr_prefers_revision']} rbr_tie={s['rbr_tie']} "
            f"naive_leaks={s['naive_export_leaks']} probes={len(report['probes'])}"
        )
    elif args.command == "audit":
        expected = audit_report(load_json(args.report))
        s = expected["summary"]
        print(
            f"AUDIT_PASS report_sha256={sha256_value(expected)} "
            f"cases={s['cases']} naive_leaks={s['naive_export_leaks']}"
        )
    elif args.command == "self-test":
        self_test()
    elif args.command == "inject":
        run_fault(args.mode)
    elif args.command == "score":
        ruleset = validate_bundle()["ruleset"]
        result = analyze(args.text, args.language, ruleset)
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ContractError as exc:
        print(f"ERROR code={exc.code} detail={exc.detail}", file=sys.stderr)
        raise SystemExit(2)
