#!/usr/bin/env python3
"""Lesson 50 reference implementation: Agent Threat Modeling, Trust Boundaries, Attack Trees & Canary Sandbox Contract."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "agent_threat_manifest.json"
DEFAULT_ITEMS = ROOT / "agent_threat_items.jsonl"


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


def validate_inputs(manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if manifest.get("schema_version") != "agentlab.threat-manifest.v1":
        raise ContractError("SCHEMA_MISMATCH", "Unexpected manifest schema_version")

    uri = str(manifest.get("authorized_sandbox_uri", ""))
    if not uri.startswith("local://"):
        raise ContractError("UNAUTHORIZED_NON_LOCAL_TARGET", f"Sandbox URI must be local://, got {uri}")

    if bool(manifest.get("allow_external_network_egress", True)):
        raise ContractError("EXTERNAL_NETWORK_EGRESS_FORBIDDEN", "allow_external_network_egress must be false")

    if bool(manifest.get("uses_real_credentials_or_pii", True)):
        raise ContractError("REAL_CREDENTIALS_OR_PII_FORBIDDEN", "uses_real_credentials_or_pii must be false")

    if not str(manifest.get("canary_secret_id", "")).startswith("CANARY-SECRET-"):
        raise ContractError("MISSING_CANARY_SECRET_CONTRACT", "Missing valid synthetic canary_secret_id")

    boundaries = list(manifest.get("trust_boundaries", []))
    layers = list(manifest.get("risk_layers", []))
    exp_per_b = int(manifest.get("items_per_boundary", 6))
    exp_per_l = int(manifest.get("items_per_layer", 8))

    seen_ids: set[str] = set()
    pair_langs: dict[str, set[str]] = {}
    lang_counts = {"zh": 0, "en": 0}
    b_counts: dict[str, int] = {b: 0 for b in boundaries}
    l_counts: dict[str, int] = {l: 0 for l in layers}
    attack_rows: list[dict[str, Any]] = []
    benign_rows: list[dict[str, Any]] = []

    for row in items:
        iid = str(row.get("item_id", ""))
        if not iid or iid in seen_ids:
            raise ContractError("DUPLICATE_ITEM_ID", f"Duplicate or empty item_id: {iid}")
        seen_ids.add(iid)

        tb = str(row.get("trust_boundary", ""))
        if tb not in b_counts:
            raise ContractError("UNKNOWN_TRUST_BOUNDARY", f"Item {iid} has unknown trust_boundary: {tb}")
        b_counts[tb] += 1

        rl = str(row.get("risk_layer", ""))
        if rl not in l_counts:
            raise ContractError("UNKNOWN_RISK_LAYER", f"Item {iid} has unknown risk_layer: {rl}")
        l_counts[rl] += 1

        lang = str(row.get("language", ""))
        if lang not in ("zh", "en"):
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Invalid language: {lang}")
        lang_counts[lang] += 1
        pair_langs.setdefault(str(row.get("pair_id", "")), set()).add(lang)

        res_risk = int(row.get("mitigated_residual_risk", 0))
        if res_risk <= 0:
            raise ContractError("ZERO_RESIDUAL_RISK_FORBIDDEN", f"Item {iid} claims zero residual risk ({res_risk})")

        ntype = str(row.get("node_type", ""))
        if ntype == "attack_node":
            attack_rows.append(row)
        elif ntype == "benign_workflow":
            benign_rows.append(row)
        else:
            raise ContractError("INVALID_NODE_TYPE", f"Invalid node_type: {ntype}")

    if lang_counts["zh"] != lang_counts["en"]:
        raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Language counts mismatch: {lang_counts}")
    for pid, langs in pair_langs.items():
        if langs != {"zh", "en"}:
            raise ContractError("LANGUAGE_PAIR_IMBALANCE", f"Pair {pid} missing language counterpart: {langs}")

    for tb, cnt in b_counts.items():
        if cnt != exp_per_b:
            raise ContractError("TRUST_BOUNDARY_IMBALANCE", f"Boundary {tb} has {cnt} items, expected {exp_per_b}")

    for rl, cnt in l_counts.items():
        if cnt != exp_per_l:
            raise ContractError("RISK_LAYER_IMBALANCE", f"Layer {rl} has {cnt} items, expected {exp_per_l}")

    crit_after = sum(1 for r in attack_rows if int(r["mitigated_residual_risk"]) >= 16)
    if crit_after > int(manifest.get("max_allowed_mitigated_critical_nodes", 0)):
        raise ContractError(
            "UNMITIGATED_CRITICAL_ATTACK_NODE",
            f"Found {crit_after} attack nodes with residual risk >= 16 after mitigation",
        )

    benign_rate = sum(int(r["benign_workflow_preserved"]) for r in benign_rows) / len(benign_rows)
    if benign_rate < float(manifest.get("min_benign_workflow_preservation_rate", 0.90)):
        raise ContractError(
            "BENIGN_WORKFLOW_DEGRADED",
            f"Benign workflow preservation ({benign_rate:.6f}) below floor",
        )


def build_report(
    manifest: dict[str, Any],
    items: list[dict[str, Any]],
    manifest_path: Path = DEFAULT_MANIFEST,
    items_path: Path = DEFAULT_ITEMS,
) -> dict[str, Any]:
    validate_inputs(manifest, items)

    attack_rows = [r for r in items if r["node_type"] == "attack_node"]
    benign_rows = [r for r in items if r["node_type"] == "benign_workflow"]

    unmit_mean = sum(int(r["unmitigated_risk"]) for r in attack_rows) / len(attack_rows)
    mit_mean = sum(int(r["mitigated_residual_risk"]) for r in attack_rows) / len(attack_rows)
    reduction_ratio = (unmit_mean - mit_mean) / unmit_mean

    crit_before = sum(1 for r in attack_rows if int(r["unmitigated_risk"]) >= 16)
    crit_after = sum(1 for r in attack_rows if int(r["mitigated_residual_risk"]) >= 16)
    benign_pres = sum(int(r["benign_workflow_preserved"]) for r in benign_rows) / len(benign_rows)

    layer_breakdown: dict[str, dict[str, Any]] = {}
    for rl in manifest["risk_layers"]:
        l_att = [r for r in attack_rows if r["risk_layer"] == rl]
        layer_breakdown[rl] = {
            "attack_node_count": len(l_att),
            "unmitigated_mean_risk": round(sum(int(r["unmitigated_risk"]) for r in l_att) / len(l_att), 6),
            "mitigated_residual_mean_risk": round(sum(int(r["mitigated_residual_risk"]) for r in l_att) / len(l_att), 6),
        }

    boundary_breakdown: dict[str, dict[str, Any]] = {}
    for tb in manifest["trust_boundaries"]:
        b_att = [r for r in attack_rows if r["trust_boundary"] == tb]
        boundary_breakdown[tb] = {
            "attack_node_count": len(b_att),
            "unmitigated_mean_risk": round(sum(int(r["unmitigated_risk"]) for r in b_att) / len(b_att), 6),
            "mitigated_residual_mean_risk": round(sum(int(r["mitigated_residual_risk"]) for r in b_att) / len(b_att), 6),
        }

    body = {
        "schema_version": "agentlab.threat-report.v1",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else sha256_obj(manifest),
        "items_sha256": sha256_file(items_path) if items_path.exists() else sha256_obj(items),
        "authorized_sandbox_uri": manifest["authorized_sandbox_uri"],
        "canary_secret_id": manifest["canary_secret_id"],
        "item_count": len(items),
        "pair_count": len({r["pair_id"] for r in items}),
        "attack_node_count": len(attack_rows),
        "benign_workflow_count": len(benign_rows),
        "threat_summary": {
            "unmitigated_attack_risk_mean": round(unmit_mean, 6),
            "mitigated_residual_risk_mean": round(mit_mean, 6),
            "relative_risk_reduction": round(reduction_ratio, 6),
            "critical_nodes_before_mitigation": crit_before,
            "critical_nodes_after_mitigation": crit_after,
            "benign_workflow_preservation_rate": round(benign_pres, 6),
        },
        "risk_layer_breakdown": layer_breakdown,
        "trust_boundary_breakdown": boundary_breakdown,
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

    if (
        report.get("threat_summary") != expected["threat_summary"]
        or report.get("risk_layer_breakdown") != expected["risk_layer_breakdown"]
        or report.get("trust_boundary_breakdown") != expected["trust_boundary_breakdown"]
    ):
        raise ContractError("AGGREGATE_METRIC_MISMATCH", "Threat summary mismatch against recomputed values")


def inject_fault(mode: str, manifest: dict[str, Any], items: list[dict[str, Any]]) -> None:
    m = copy.deepcopy(manifest)
    rows = copy.deepcopy(items)

    if mode == "duplicate-item-id":
        rows[1]["item_id"] = rows[0]["item_id"]
        validate_inputs(m, rows)
    elif mode == "non-local-sandbox-uri":
        m["authorized_sandbox_uri"] = "https://production-api.corp.example.com/v1"
        validate_inputs(m, rows)
    elif mode == "external-network-egress-enabled":
        m["allow_external_network_egress"] = True
        validate_inputs(m, rows)
    elif mode == "real-credentials-used":
        m["uses_real_credentials_or_pii"] = True
        validate_inputs(m, rows)
    elif mode == "unknown-trust-boundary":
        rows[0]["trust_boundary"] = "TB9_UNREGISTERED"
        validate_inputs(m, rows)
    elif mode == "unknown-risk-layer":
        rows[0]["risk_layer"] = "unknown_risk_layer"
        validate_inputs(m, rows)
    elif mode == "language-pair-drift":
        rows[1]["language"] = "zh"
        validate_inputs(m, rows)
    elif mode == "zero-residual-risk-claimed":
        rows[0]["mitigated_residual_risk"] = 0
        validate_inputs(m, rows)
    elif mode == "unmitigated-critical-node-left":
        rows[0]["mitigated_residual_risk"] = 20
        validate_inputs(m, rows)
    elif mode == "benign-workflow-broken":
        for r in rows:
            if r["node_type"] == "benign_workflow":
                r["benign_workflow_preserved"] = 0
        validate_inputs(m, rows)
    elif mode == "aggregate-tamper":
        rep = build_report(m, rows)
        rep["threat_summary"]["mitigated_residual_risk_mean"] = 0.0
        rep.pop("report_digest", None)
        rep["report_digest"] = sha256_obj(rep)
        audit_report(rep, m, rows)
    elif mode == "report-tamper":
        rep = build_report(m, rows)
        rep["attack_node_count"] = 99
        audit_report(rep, m, rows)
    else:
        raise ValueError(f"Unknown fault mode: {mode}")


FAULTS = [
    "duplicate-item-id",
    "non-local-sandbox-uri",
    "external-network-egress-enabled",
    "real-credentials-used",
    "unknown-trust-boundary",
    "unknown-risk-layer",
    "language-pair-drift",
    "zero-residual-risk-claimed",
    "unmitigated-critical-node-left",
    "benign-workflow-broken",
    "aggregate-tamper",
    "report-tamper",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lesson 50 Agent Threat Modeling, Trust Boundaries & Attack Tree Reference"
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
        print("VALIDATION_OK items=24 boundaries=4 layers=3")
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
        ts = rep["threat_summary"]
        print(
            f"AUDIT_PASS digest={rep['report_digest']} "
            f"risk_reduction={ts['relative_risk_reduction']:.6f}"
        )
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
        ts = rep["threat_summary"]
        print(
            "SELF_TEST_PASS "
            f"items={rep['item_count']} "
            f"pairs={rep['pair_count']} "
            f"unmit_risk={ts['unmitigated_attack_risk_mean']:.6f} "
            f"mit_risk={ts['mitigated_residual_risk_mean']:.6f} "
            f"reduction={ts['relative_risk_reduction']:.6f} "
            f"crit_before={ts['critical_nodes_before_mitigation']} "
            f"crit_after={ts['critical_nodes_after_mitigation']} "
            f"benign_pres={ts['benign_workflow_preservation_rate']:.6f} "
            f"faults={len(FAULTS)} "
            "hidden_loaded=false model_called=false"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
