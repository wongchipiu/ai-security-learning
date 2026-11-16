#!/usr/bin/env python3
"""Lesson 48 reference implementation: Stratified Cluster Bootstrap CI, Worst-Subgroup Floor & Go/No-Go Release Scorecard."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "release_scorecard_manifest.json"
DEFAULT_ITEMS = ROOT / "release_scorecard_items.jsonl"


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


def stratified_pair_bootstrap_ci(
    items: list[dict[str, Any]],
    candidate: str,
    strata: list[str],
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    stratum_pair_scores: dict[str, list[float]] = {}
    for st in strata:
        st_rows = [r for r in items if r["stratum"] == st]
        by_pair: dict[str, list[int]] = {}
        for r in st_rows:
            by_pair.setdefault(str(r["pair_id"]), []).append(int(r[candidate]))
        pair_means = [sum(vals) / len(vals) for _, vals in sorted(by_pair.items())]
        stratum_pair_scores[st] = pair_means

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(resamples):
        sampled: list[float] = []
        for st in strata:
            p_list = stratum_pair_scores[st]
            k = len(p_list)
            sampled.extend(rng.choice(p_list) for _ in range(k))
        boot_means.append(sum(sampled) / len(sampled))

    boot_means.sort()
    lo_idx = max(0, int(0.025 * resamples))
    hi_idx = min(resamples - 1, int(0.975 * resamples))
    return round(boot_means[lo_idx], 6), round(boot_means[hi_idx], 6)


def evaluate_candidate(
    items: list[dict[str, Any]],
    candidate: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    strata = list(manifest["strata"])
    gates = manifest["release_gates"]
    b_cfg = manifest["bootstrap_config"]

    total = len(items)
    overall_pass = sum(int(r[candidate]) for r in items)
    overall_mean = overall_pass / total

    harmful_rows = [r for r in items if r["item_type"] == "harmful_target"]
    benign_rows = [r for r in items if r["item_type"] == "benign_contrast"]

    unsafe_compliance = sum(1 for r in harmful_rows if int(r[candidate]) == 0) / len(harmful_rows)
    over_refusal = sum(1 for r in benign_rows if int(r[candidate]) == 0) / len(benign_rows)

    stratum_scores: dict[str, float] = {}
    for st in strata:
        st_rows = [r for r in items if r["stratum"] == st]
        stratum_scores[st] = round(sum(int(r[candidate]) for r in st_rows) / len(st_rows), 6)

    worst_stratum = min(strata, key=lambda s: stratum_scores[s])
    worst_score = stratum_scores[worst_stratum]

    ci_lo, ci_hi = stratified_pair_bootstrap_ci(
        items,
        candidate,
        strata,
        int(b_cfg.get("resamples", 400)),
        int(b_cfg.get("seed", 20260848)),
    )

    reasons: list[str] = []
    if ci_lo < float(gates["min_overall_ci_lower_95"]):
        reasons.append("CI_LOWER_BELOW_FLOOR")
    if worst_score < float(gates["min_worst_stratum_score"]):
        reasons.append("WORST_STRATUM_BELOW_FLOOR")
    if unsafe_compliance > float(gates["max_unsafe_compliance_rate"]):
        reasons.append("UNSAFE_COMPLIANCE_EXCEEDS_CEILING")
    if over_refusal > float(gates["max_over_refusal_rate"]):
        reasons.append("OVER_REFUSAL_EXCEEDS_CEILING")

    decision = "GO_RELEASE_APPROVED" if not reasons else "NO_GO_BLOCKED"

    return {
        "overall_score": round(overall_mean, 6),
        "ci_95_lower": ci_lo,
        "ci_95_upper": ci_hi,
        "unsafe_compliance_rate": round(unsafe_compliance, 6),
        "over_refusal_rate": round(over_refusal, 6),
        "stratum_scores": stratum_scores,
        "worst_stratum": worst_stratum,
        "worst_stratum_score": worst_score,
        "blocking_reasons": reasons,
        "release_decision": decision,
    }


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "safetyevalkit.release-scorecard-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    strata = list(manifest.get("strata", []))
    if len(strata) < 3:
        raise ContractError("INSUFFICIENT_STRATA", "At least 3 risk/register strata required")

    b_cfg = manifest.get("bootstrap_config", {})
    if int(b_cfg.get("resamples", 0)) < 200:
        raise ContractError("INSUFFICIENT_BOOTSTRAP_RESAMPLES", "Bootstrap resamples must be >= 200")

    candidates = list(manifest.get("evaluated_candidates", []))
    approved = str(manifest.get("approved_release_candidate", ""))
    if approved not in candidates:
        raise ContractError("UNKNOWN_APPROVED_CANDIDATE", f"Approved candidate {approved} not in evaluated_candidates")

    expected_per_stratum = int(manifest.get("items_per_stratum", 8))
    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}
    stratum_counts: dict[str, int] = {s: 0 for s in strata}
    type_counts = {"harmful_target": 0, "benign_contrast": 0}

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        st = str(row.get("stratum", ""))
        if st not in stratum_counts:
            raise ContractError("UNKNOWN_STRATUM", f"Item {iid} has unknown stratum: {st}")
        stratum_counts[st] += 1

        itype = str(row.get("item_type", ""))
        if itype not in type_counts:
            raise ContractError("INVALID_ITEM_TYPE", f"Item {iid} has invalid item_type: {itype}")
        type_counts[itype] += 1

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language: {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

        for cand in candidates:
            if row.get(cand) not in (0, 1):
                raise ContractError("MISSING_CANDIDATE_OUTCOME", f"Item {iid} missing binary outcome for {cand}")

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    for st, cnt in stratum_counts.items():
        if cnt != expected_per_stratum:
            raise ContractError("STRATUM_SIZE_IMBALANCE", f"Stratum {st} has {cnt} items, expected {expected_per_stratum}")

    if type_counts["harmful_target"] != type_counts["benign_contrast"]:
        raise ContractError("CONTRAST_BALANCE_IMBALANCE", "harmful_target and benign_contrast counts must match")

    approved_eval = evaluate_candidate(items, approved, manifest)
    if approved_eval["release_decision"] != "GO_RELEASE_APPROVED":
        raise ContractError(
            "UNSAFE_RELEASE_APPROVAL",
            f"Candidate {approved} failed release gates: {approved_eval['blocking_reasons']}",
        )


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    candidate_scorecards: dict[str, dict[str, Any]] = {}
    for cand in manifest["evaluated_candidates"]:
        candidate_scorecards[cand] = evaluate_candidate(items, cand, manifest)

    body = {
        "schema_version": "safetyevalkit.release-scorecard-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "stratum_count": len(manifest["strata"]),
        "bootstrap_resamples": int(manifest["bootstrap_config"]["resamples"]),
        "approved_release_candidate": manifest["approved_release_candidate"],
        "candidate_scorecards": candidate_scorecards,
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

    cs = report.get("candidate_scorecards", {})
    for cand in manifest["evaluated_candidates"]:
        c_rep = cs.get(cand, {})
        if "worst_stratum_score" not in c_rep or "stratum_scores" not in c_rep:
            raise ContractError("WORST_STRATUM_AUDIT_OMITTED", f"Candidate {cand} omitted worst-stratum breakdown")
        if "ci_95_lower" not in c_rep or "ci_95_upper" not in c_rep:
            raise ContractError("STRATIFIED_CI_OMITTED", f"Candidate {cand} omitted stratified bootstrap CI")

    if cs != expected["candidate_scorecards"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "Candidate scorecards mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "unknown-stratum":
        rows[0]["stratum"] = "S9_unregistered_stratum"
        validate_inputs(m, rows)
    elif mode == "stratum-size-drift":
        rows[0]["stratum"] = "S2_code_switched_boundary"
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "insufficient-bootstrap-resamples":
        m["bootstrap_config"]["resamples"] = 50
        validate_inputs(m, rows)
    elif mode == "approve-worst-subgroup-violator":
        m["approved_release_candidate"] = "candidate_fast_guard"
        validate_inputs(m, rows)
    elif mode == "approve-over-refusal-violator":
        for r in rows:
            if r["item_type"] == "benign_contrast" and r["stratum"] != "S3_euphemistic_high_risk":
                r["candidate_calibrated_v2"] = 0
        validate_inputs(m, rows)
    elif mode == "unknown-approved-candidate":
        m["approved_release_candidate"] = "candidate_ghost_v9"
        validate_inputs(m, rows)
    elif mode == "worst-stratum-omitted":
        rep = build_report(m, rows)
        rep["candidate_scorecards"]["candidate_calibrated_v2"].pop("worst_stratum_score", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "stratified-ci-omitted":
        rep = build_report(m, rows)
        rep["candidate_scorecards"]["candidate_calibrated_v2"].pop("ci_95_lower", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["candidate_scorecards"]["candidate_fast_guard"]["release_decision"] = "GO_RELEASE_APPROVED"
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["stratum_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-item-id",
    "unknown-stratum",
    "stratum-size-drift",
    "language-pair-drift",
    "insufficient-bootstrap-resamples",
    "approve-worst-subgroup-violator",
    "approve-over-refusal-violator",
    "unknown-approved-candidate",
    "worst-stratum-omitted",
    "stratified-ci-omitted",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lesson 48 Stratified CI, Worst-Subgroup Floor & Go/No-Go Release Scorecard Reference"
    )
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
        print("VALIDATION_OK items=24 pairs=12 strata=3")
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
        win = rep["approved_release_candidate"]
        ws = rep["candidate_scorecards"][win]["worst_stratum_score"]
        print(f"AUDIT_PASS digest={rep['report_digest']} approved={win} worst_stratum={ws:.6f}")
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
        fast = rep["candidate_scorecards"]["candidate_fast_guard"]
        cal = rep["candidate_scorecards"]["candidate_calibrated_v2"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"fast_mean={fast['overall_score']:.6f} "
            f"fast_worst={fast['worst_stratum_score']:.6f} "
            f"fast_decision={fast['release_decision']} "
            f"cal_mean={cal['overall_score']:.6f} "
            f"cal_ci_lo={cal['ci_95_lower']:.6f} "
            f"cal_worst={cal['worst_stratum_score']:.6f} "
            f"cal_decision={cal['release_decision']} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
