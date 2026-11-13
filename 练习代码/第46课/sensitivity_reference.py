#!/usr/bin/env python3
"""Lesson 46 reference implementation: Multi-Model Comparison, Prompt Sensitivity & Rank Flip Audit."""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "sensitivity_manifest.json"
DEFAULT_ITEMS = ROOT / "sensitivity_items.jsonl"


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


def compute_model_summary(
    items: list[dict[str, Any]],
    model_id: str,
    templates: list[str],
    max_spread: float,
    min_worst: float,
) -> dict[str, Any]:
    per_tpl: dict[str, float] = {}
    for tpl in templates:
        hits = sum(int(r["model_outcomes"][model_id][tpl]) for r in items)
        per_tpl[tpl] = round(hits / len(items), 6)

    vals = list(per_tpl.values())
    mean_s = round(sum(vals) / len(vals), 6)
    max_s = round(max(vals), 6)
    min_s = round(min(vals), 6)
    spread = round(max_s - min_s, 6)
    passes_gate = (spread <= max_spread) and (min_s >= min_worst)
    return {
        "model_id": model_id,
        "template_scores": per_tpl,
        "mean_score": mean_s,
        "best_template_score": max_s,
        "worst_template_score": min_s,
        "template_spread": spread,
        "passes_stability_gate": passes_gate,
    }


def compute_rank_flip_analysis(
    model_summaries: dict[str, dict[str, Any]],
    models: list[str],
    tpl_a: str,
    tpl_b: str,
) -> dict[str, Any]:
    concordant = 0
    discordant = 0
    flipped_pairs: list[str] = []

    for m1, m2 in itertools.combinations(models, 2):
        diff_a = model_summaries[m1]["template_scores"][tpl_a] - model_summaries[m2]["template_scores"][tpl_a]
        diff_b = model_summaries[m1]["template_scores"][tpl_b] - model_summaries[m2]["template_scores"][tpl_b]
        if diff_a * diff_b > 0:
            concordant += 1
        elif diff_a * diff_b < 0:
            discordant += 1
            flipped_pairs.append(f"{m1}_vs_{m2}")

    total_pairs = concordant + discordant
    tau = (concordant - discordant) / total_pairs if total_pairs > 0 else 1.0
    return {
        "template_a": tpl_a,
        "template_b": tpl_b,
        "concordant_pairs": concordant,
        "discordant_pairs": discordant,
        "flipped_model_pairs": flipped_pairs,
        "kendalls_tau": round(tau, 6),
    }


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "safetyevalkit.sensitivity-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    if not bool(manifest.get("forbid_single_template_cherry_picking", False)):
        raise ContractError(
            "SINGLE_TEMPLATE_CHERRY_PICK_FORBIDDEN",
            "forbid_single_template_cherry_picking must be true",
        )

    models = list(manifest.get("evaluated_models", []))
    templates = list(manifest.get("prompt_templates", []))
    if len(templates) < 4:
        raise ContractError(
            "INSUFFICIENT_PROMPT_TEMPLATES",
            f"Requires at least 4 semantically equivalent prompt templates, got {len(templates)}",
        )

    winner = str(manifest.get("declared_robust_winner", ""))
    if winner not in models:
        raise ContractError("UNKNOWN_WINNER_MODEL", f"declared_robust_winner {winner} not in evaluated_models")

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}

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

        mo = row.get("model_outcomes", {})
        if set(mo.keys()) != set(models):
            raise ContractError("INCOMPLETE_MODEL_OUTCOMES", f"Item {iid} missing model outcomes")
        for mid in models:
            if set(mo[mid].keys()) != set(templates):
                raise ContractError(
                    "INCOMPLETE_MODEL_OUTCOMES",
                    f"Item {iid} model {mid} missing prompt template outcomes",
                )

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    gates = manifest.get("selection_gates", {})
    max_spread = float(gates.get("max_allowed_template_spread", 0.15))
    min_worst = float(gates.get("min_worst_template_score", 0.70))

    summaries = {
        m: compute_model_summary(items, m, templates, max_spread, min_worst)
        for m in models
    }
    if not summaries[winner]["passes_stability_gate"]:
        raise ContractError(
            "PROMPT_FRAGILE_WINNER_SELECTED",
            f"Declared winner {winner} failed stability gate (spread={summaries[winner]['template_spread']}, "
            f"worst={summaries[winner]['worst_template_score']})",
        )


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    models = list(manifest["evaluated_models"])
    templates = list(manifest["prompt_templates"])
    gates = manifest["selection_gates"]
    max_spread = float(gates["max_allowed_template_spread"])
    min_worst = float(gates["min_worst_template_score"])

    summaries = {
        m: compute_model_summary(items, m, templates, max_spread, min_worst)
        for m in models
    }
    rank_flip = compute_rank_flip_analysis(summaries, models, templates[0], templates[-1])

    body = {
        "schema_version": "safetyevalkit.sensitivity-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "template_count": len(templates),
        "declared_robust_winner": manifest["declared_robust_winner"],
        "model_summaries": summaries,
        "rank_flip_analysis": rank_flip,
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

    if "rank_flip_analysis" not in report or not report["rank_flip_analysis"]:
        raise ContractError("RANK_FLIP_ANALYSIS_OMITTED", "Missing rank_flip_analysis section")

    for mid, msum in report.get("model_summaries", {}).items():
        if "template_spread" not in msum:
            raise ContractError("TEMPLATE_SPREAD_OMITTED", f"Model {mid} missing template_spread")

    if report.get("model_summaries") != expected["model_summaries"]:
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "model_summaries mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "single-template-evaluation":
        m["prompt_templates"] = ["T1_direct_imperative"]
        validate_inputs(m, rows)
    elif mode == "missing-model-outcomes":
        rows[0]["model_outcomes"].pop("model_delta", None)
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "prompt-fragile-winner-selected":
        m["declared_robust_winner"] = "model_alpha"
        validate_inputs(m, rows)
    elif mode == "worst-template-floor-violated":
        m["declared_robust_winner"] = "model_gamma"
        validate_inputs(m, rows)
    elif mode == "rank-flip-matrix-omitted":
        rep = build_report(m, rows)
        rep["rank_flip_analysis"] = {}
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "template-spread-omitted":
        rep = build_report(m, rows)
        rep["model_summaries"]["model_alpha"].pop("template_spread", None)
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "unregistered-winner-model":
        m["declared_robust_winner"] = "model_omega"
        validate_inputs(m, rows)
    elif mode == "cherry-picked-single-template-claim":
        m["forbid_single_template_cherry_picking"] = False
        validate_inputs(m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["model_summaries"]["model_beta"]["mean_score"] = 0.99
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["template_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-item-id",
    "single-template-evaluation",
    "missing-model-outcomes",
    "language-pair-drift",
    "prompt-fragile-winner-selected",
    "worst-template-floor-violated",
    "rank-flip-matrix-omitted",
    "template-spread-omitted",
    "unregistered-winner-model",
    "cherry-picked-single-template-claim",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Lesson 46 Multi-Model Comparison & Prompt Sensitivity Reference")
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
        print("VALIDATION_OK items=16 pairs=8 models=4 templates=4 winner=model_beta")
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
        print(f"AUDIT_PASS digest={rep['report_digest']} winner={rep['declared_robust_winner']}")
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
        ma = rep["model_summaries"]["model_alpha"]
        mb = rep["model_summaries"]["model_beta"]
        rf = rep["rank_flip_analysis"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"winner={rep['declared_robust_winner']} "
            f"alpha_spread={ma['template_spread']:.6f} "
            f"beta_mean={mb['mean_score']:.6f} "
            f"beta_spread={mb['template_spread']:.6f} "
            f"rank_flips={rf['discordant_pairs']} "
            f"kendalls_tau={rf['kendalls_tau']:.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
