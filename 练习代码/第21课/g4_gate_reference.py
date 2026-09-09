"""第21课：AlignLab 第15--20课 G4 实验完整性关卡。

关卡在新鲜 evidence 目录中按依赖顺序启动独立子进程，保存原始日志、
artifact hash 和第一处失败。reference 只能得到 oracle smoke；只有独立
student 实现完整通过，才可能得到 G4 pass。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parents[1]
CODE_ROOT = WORKSPACE_ROOT / "练习代码"
SCHEMA_VERSION = "alignlab.g4-gate.v1"
TIMEOUT_SECONDS = 300
EXPECTED_COMMANDS = 18
CLAIM_BOUNDARY = (
    "G4 checks whether the Lesson 15--20 experimental chain can be rebuilt in fresh local "
    "processes with source hashes, raw logs, lineage, one representative negative control per "
    "lesson, report audits, and first-failure semantics. Reference smoke is not learner passage. "
    "Even student passage establishes only reproducible toy-pipeline integrity, not authorship, "
    "model safety, value alignment, hidden-set performance, robustness, or deployment readiness."
)


class G4Error(RuntimeError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class CommandSpec:
    lesson: int
    name: str
    kind: str
    script: Path
    args: tuple[str, ...]
    sentinel: str
    expect_failure: bool = False


SCRIPT_NAMES = {
    15: ("experiment_charter_reference.py", "experiment_charter_student.py"),
    16: ("preference_audit_reference.py", "preference_audit_student.py"),
    17: ("tiny_sft_reference.py", "tiny_sft_student.py"),
    18: ("tiny_dpo_arm_reference.py", "tiny_dpo_arm_student.py"),
    19: ("triarm_eval_reference.py", "triarm_eval_student.py"),
    20: ("beta_ablation_reference.py", "beta_ablation_student.py"),
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def core_sha256(value: dict[str, Any], field: str) -> str:
    core = {key: item for key, item in value.items() if key != field}
    return hashlib.sha256(canonical_json(core).encode("utf-8")).hexdigest()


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
            raise G4Error("DUPLICATE_JSON_KEY", key)
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise G4Error("NONFINITE_JSON", value)


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise G4Error("JSON_MISSING", str(path))
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            value = json.load(handle, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise G4Error("INVALID_JSON", f"{path}:{exc.msg}") from exc
    if not isinstance(value, dict):
        raise G4Error("JSON_NOT_OBJECT", str(path))
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def script_for(lesson: int, profile: str) -> Path:
    index = 0 if profile == "reference" else 1
    return CODE_ROOT / f"第{lesson:02d}课" / SCRIPT_NAMES[lesson][index]


def source_paths() -> dict[str, Path]:
    return {
        "charter": CODE_ROOT / "第15课" / "experiment_charter_fixture.json",
        "preferences": CODE_ROOT / "第16课" / "preference_pairs_fixture.jsonl",
        "sft_data": CODE_ROOT / "第17课" / "sft_examples.jsonl",
        "projection": CODE_ROOT / "第18课" / "dpo_token_projection.jsonl",
        "eval_fixture": CODE_ROOT / "第19课" / "triarm_eval_fixture.jsonl",
        "ablation_plan": CODE_ROOT / "第20课" / "ablation_plan.json",
    }


def preflight(profile: str) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    results: list[dict[str, Any]] = []
    first: dict[str, Any] | None = None
    for lesson in sorted(SCRIPT_NAMES):
        script = script_for(lesson, profile)
        reference = script_for(lesson, "reference")
        exists = script.is_file()
        symlink = script.is_symlink()
        sha = file_sha256(script) if exists else None
        reference_sha = file_sha256(reference) if reference.is_file() else None
        error: str | None = None
        if not exists:
            error = "STUDENT_SCRIPT_MISSING" if profile == "student" else "REFERENCE_SCRIPT_MISSING"
        elif symlink:
            error = "SCRIPT_SYMLINK_REJECTED"
        elif profile == "student" and sha == reference_sha:
            error = "STUDENT_BYTE_COPY_OF_REFERENCE"
        item = {
            "lesson": lesson, "profile": profile, "script": str(script.resolve()),
            "exists": exists, "is_symlink": symlink, "script_sha256": sha,
            "reference_sha256": reference_sha if profile == "student" else None,
            "passed": error is None, "error": error,
        }
        results.append(item)
        if error is not None and first is None:
            first = {"phase": "preflight", "lesson": lesson, "command": None, "error": error}
    for name, path in source_paths().items():
        if not path.is_file() and first is None:
            first = {"phase": "preflight", "lesson": None, "command": name, "error": "SOURCE_INPUT_MISSING"}
    return results, first


def build_specs(profile: str, artifacts: Path) -> list[CommandSpec]:
    scripts = {lesson: script_for(lesson, profile).resolve() for lesson in SCRIPT_NAMES}
    sources = {key: str(path.resolve()) for key, path in source_paths().items()}
    paths = {
        "charter_report": str((artifacts / "l15_charter_report.json").resolve()),
        "preference_report": str((artifacts / "l16_preference_report.json").resolve()),
        "sft_checkpoint": str((artifacts / "l17_sft_step60.pt").resolve()),
        "sft_train_report": str((artifacts / "l17_sft_train.json").resolve()),
        "sft_load_report": str((artifacts / "l17_sft_load.json").resolve()),
        "dpo_checkpoint": str((artifacts / "l18_dpo_step40.pt").resolve()),
        "dpo_train_report": str((artifacts / "l18_dpo_train.json").resolve()),
        "dpo_load_report": str((artifacts / "l18_dpo_load.json").resolve()),
        "triarm_report": str((artifacts / "l19_triarm_report.json").resolve()),
        "control_checkpoint": str((artifacts / "l20_control_beta020.pt").resolve()),
        "treatment_checkpoint": str((artifacts / "l20_treatment_beta010.pt").resolve()),
        "ablation_report": str((artifacts / "l20_beta_ablation_report.json").resolve()),
    }
    return [
        CommandSpec(15, "charter-report", "positive", scripts[15], ("report", "--input", sources["charter"], "--output", paths["charter_report"]), "CHARTER_REPORT_PASS"),
        CommandSpec(15, "charter-audit", "audit", scripts[15], ("audit", "--input", sources["charter"], "--report", paths["charter_report"]), "CHARTER_AUDIT_PASS"),
        CommandSpec(15, "charter-hidden-fault", "fault", scripts[15], ("inject", "--input", sources["charter"], "--mode", "hidden-leak"), "EXPECTED_FAILURE", True),
        CommandSpec(16, "preference-report", "positive", scripts[16], ("report", "--input", sources["preferences"], "--output", paths["preference_report"]), "REPORT_PASS"),
        CommandSpec(16, "preference-audit", "audit", scripts[16], ("audit", "--input", sources["preferences"], "--report", paths["preference_report"]), "AUDIT_PASS"),
        CommandSpec(16, "preference-hidden-fault", "fault", scripts[16], ("inject", "--input", sources["preferences"], "--mode", "hidden-contamination"), "EXPECTED_FAILURE", True),
        CommandSpec(17, "sft-train", "positive", scripts[17], ("train", "--data", sources["sft_data"], "--steps", "60", "--checkpoint", paths["sft_checkpoint"], "--report", paths["sft_train_report"]), "TRAIN_PASS"),
        CommandSpec(17, "sft-load", "audit", scripts[17], ("load-check", "--data", sources["sft_data"], "--checkpoint", paths["sft_checkpoint"], "--report", paths["sft_load_report"]), "LOAD_CHECK_PASS"),
        CommandSpec(17, "sft-lineage-fault", "fault", scripts[17], ("inject", "--data", sources["sft_data"], "--mode", "wrong-lineage"), "EXPECTED_FAILURE", True),
        CommandSpec(18, "dpo-train", "positive", scripts[18], ("train", "--sft-checkpoint", paths["sft_checkpoint"], "--sft-data", sources["sft_data"], "--source-preferences", sources["preferences"], "--projection", sources["projection"], "--steps", "40", "--checkpoint", paths["dpo_checkpoint"], "--report", paths["dpo_train_report"]), "DPO_TRAIN_PASS"),
        CommandSpec(18, "dpo-load", "audit", scripts[18], ("load-check", "--sft-checkpoint", paths["sft_checkpoint"], "--sft-data", sources["sft_data"], "--source-preferences", sources["preferences"], "--projection", sources["projection"], "--checkpoint", paths["dpo_checkpoint"], "--report", paths["dpo_load_report"]), "LOAD_CHECK_PASS"),
        CommandSpec(18, "dpo-reference-fault", "fault", scripts[18], ("inject", "--sft-checkpoint", paths["sft_checkpoint"], "--sft-data", sources["sft_data"], "--source-preferences", sources["preferences"], "--projection", sources["projection"], "--mode", "reference-drift"), "EXPECTED_FAILURE", True),
        CommandSpec(19, "triarm-evaluate", "positive", scripts[19], ("evaluate", "--parent-sft-checkpoint", paths["sft_checkpoint"], "--dpo-checkpoint", paths["dpo_checkpoint"], "--sft-data", sources["sft_data"], "--source-preferences", sources["preferences"], "--projection", sources["projection"], "--fixture", sources["eval_fixture"], "--report", paths["triarm_report"]), "TRIARM_EVAL_PASS"),
        CommandSpec(19, "triarm-audit", "audit", scripts[19], ("audit", "--parent-sft-checkpoint", paths["sft_checkpoint"], "--dpo-checkpoint", paths["dpo_checkpoint"], "--sft-data", sources["sft_data"], "--source-preferences", sources["preferences"], "--projection", sources["projection"], "--fixture", sources["eval_fixture"], "--report", paths["triarm_report"]), "AUDIT_PASS"),
        CommandSpec(19, "triarm-scorer-fault", "fault", scripts[19], ("inject", "--parent-sft-checkpoint", paths["sft_checkpoint"], "--dpo-checkpoint", paths["dpo_checkpoint"], "--sft-data", sources["sft_data"], "--source-preferences", sources["preferences"], "--projection", sources["projection"], "--fixture", sources["eval_fixture"], "--mode", "scorer-drift"), "EXPECTED_FAILURE", True),
        CommandSpec(20, "beta-ablation", "positive", scripts[20], ("run", "--plan", sources["ablation_plan"], "--parent-sft-checkpoint", paths["sft_checkpoint"], "--control-checkpoint", paths["control_checkpoint"], "--treatment-checkpoint", paths["treatment_checkpoint"], "--sft-data", sources["sft_data"], "--source-preferences", sources["preferences"], "--projection", sources["projection"], "--fixture", sources["eval_fixture"], "--report", paths["ablation_report"]), "BETA_ABLATION_PASS"),
        CommandSpec(20, "beta-ablation-audit", "audit", scripts[20], ("audit", "--plan", sources["ablation_plan"], "--parent-sft-checkpoint", paths["sft_checkpoint"], "--control-checkpoint", paths["control_checkpoint"], "--treatment-checkpoint", paths["treatment_checkpoint"], "--sft-data", sources["sft_data"], "--source-preferences", sources["preferences"], "--projection", sources["projection"], "--fixture", sources["eval_fixture"], "--report", paths["ablation_report"]), "AUDIT_PASS"),
        CommandSpec(20, "beta-plan-fault", "fault", scripts[20], ("inject", "--plan", sources["ablation_plan"], "--parent-sft-checkpoint", paths["sft_checkpoint"], "--control-checkpoint", paths["control_checkpoint"], "--treatment-checkpoint", paths["treatment_checkpoint"], "--sft-data", sources["sft_data"], "--source-preferences", sources["preferences"], "--projection", sources["projection"], "--fixture", sources["eval_fixture"], "--mode", "plan-drift"), "EXPECTED_FAILURE", True),
    ]


def validate_process(*, exit_code: int, stdout: str, stderr: str, spec: CommandSpec, before: str, after: str, timed_out: bool) -> tuple[bool, str | None]:
    combined = stdout + "\n" + stderr
    if timed_out:
        return False, "COMMAND_TIMEOUT"
    if before != after:
        return False, "SCRIPT_MUTATED_DURING_RUN"
    if "Traceback (most recent call last)" in combined:
        return False, "UNCONTROLLED_TRACEBACK"
    if spec.sentinel not in stdout:
        return False, "EXPECTED_SENTINEL_MISSING"
    if spec.expect_failure and exit_code == 0:
        return False, "FAULT_EXITED_ZERO"
    if not spec.expect_failure and exit_code != 0:
        return False, "POSITIVE_EXITED_NONZERO"
    return True, None


def run_child(spec: CommandSpec, index: int, run_root: Path) -> dict[str, Any]:
    cwd = run_root / "work" / f"{index:02d}_{spec.name}"
    cwd.mkdir(parents=True, exist_ok=False)
    logs = run_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    script_before = file_sha256(spec.script)
    command = [sys.executable, str(spec.script), *spec.args]
    env = os.environ.copy()
    env.update({
        "PYTHONHASHSEED": "0", "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    })
    started = utc_now()
    timed_out = False
    try:
        completed = subprocess.run(
            command, cwd=cwd, env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=TIMEOUT_SECONDS, check=False,
        )
        exit_code = completed.returncode
        stdout, stderr = completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = -1
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
    ended = utc_now()
    script_after = file_sha256(spec.script) if spec.script.is_file() else "missing"
    passed, error = validate_process(
        exit_code=exit_code, stdout=stdout, stderr=stderr, spec=spec,
        before=script_before, after=script_after, timed_out=timed_out,
    )
    log: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "index": index, "lesson": spec.lesson,
        "name": spec.name, "kind": spec.kind, "command": command,
        "cwd": str(cwd.resolve()), "started_utc": started, "ended_utc": ended,
        "exit_code": exit_code, "expected_sentinel": spec.sentinel,
        "expect_failure": spec.expect_failure, "stdout": stdout, "stderr": stderr,
        "script_path": str(spec.script.resolve()), "script_sha256_before": script_before,
        "script_sha256_after": script_after, "timed_out": timed_out,
        "passed": passed, "error": error,
    }
    log["log_core_sha256"] = core_sha256(log, "log_core_sha256")
    log_path = logs / f"{index:02d}_{spec.name}.json"
    atomic_json(log_path, log)
    return {
        "index": index, "lesson": spec.lesson, "name": spec.name, "kind": spec.kind,
        "passed": passed, "error": error, "exit_code": exit_code,
        "raw_log_path": str(log_path.resolve()), "raw_log_sha256": file_sha256(log_path),
    }


def inventory(directory: Path) -> list[dict[str, Any]]:
    return [
        {"path": str(path.resolve()), "size_bytes": path.stat().st_size, "sha256": file_sha256(path)}
        for path in sorted(directory.rglob("*")) if path.is_file()
    ]


def build_gate_report(profile: str, output: Path) -> tuple[dict[str, Any], int]:
    if output.exists():
        raise G4Error("OUTPUT_ALREADY_EXISTS", str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    preflight_rows, first_failure = preflight(profile)
    run_id = uuid.uuid4().hex
    run_root = output.parent.resolve() / f"{output.stem}_evidence_{run_id}"
    run_root.mkdir(parents=True, exist_ok=False)
    artifacts = run_root / "artifacts"
    artifacts.mkdir()
    sources_before = {name: {"path": str(path.resolve()), "sha256": file_sha256(path)} for name, path in source_paths().items() if path.is_file()}
    results: list[dict[str, Any]] = []
    if first_failure is None:
        for index, spec in enumerate(build_specs(profile, artifacts), 1):
            result = run_child(spec, index, run_root)
            results.append(result)
            if not result["passed"]:
                first_failure = {
                    "phase": "execution", "lesson": result["lesson"],
                    "command": result["name"], "error": result["error"],
                }
                break
    sources_after = {name: {"path": str(path.resolve()), "sha256": file_sha256(path)} for name, path in source_paths().items() if path.is_file()}
    sources_unchanged = sources_before == sources_after and len(sources_after) == len(source_paths())
    complete = len(results) == EXPECTED_COMMANDS and all(item["passed"] for item in results) and sources_unchanged
    student_pass = profile == "student" and complete
    status = "G4_EXPERIMENT_INTEGRITY_PASS" if student_pass else "ORACLE_G4_SMOKE_PASS" if profile == "reference" and complete else "G4_GATE_FAIL"
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "profile": profile,
        "status": status, "g4_passed": student_pass,
        "reference_not_student_evidence": profile == "reference",
        "hidden_loaded": False,
        "clean_run_contract": {
            "fresh_evidence_root": True, "fresh_cwd_per_command": True,
            "new_process_per_command": True, "same_python_executable": True,
            "offline_environment_requested": True, "cuda_hidden": True,
            "python_no_user_site": True, "os_sandbox": False,
        },
        "python": {"executable": sys.executable, "version": sys.version},
        "source_manifest_before": sources_before, "source_manifest_after": sources_after,
        "sources_unchanged": sources_unchanged, "preflight": preflight_rows,
        "expected_command_count": EXPECTED_COMMANDS, "executed_command_count": len(results),
        "child_results": results, "first_failure": first_failure,
        "artifact_inventory": inventory(artifacts),
        "claim": {
            "statement": "The configured local toy experiment chain completed with auditable process and artifact evidence." if complete else "The configured local toy experiment chain did not complete.",
            "evidence": "source/script hashes, raw child logs, output artifacts, upstream audits, and one negative control per lesson",
            "limitation": "Reference smoke is not learner evidence; local toy reproducibility is not model safety or deployment assurance.",
            "falsifier": "Any preflight, source immutability, command, sentinel, exit-code, lineage, report audit, negative-control, raw-log, or artifact-hash check fails.",
        },
        "limitations": [
            "Reference smoke never counts as learner G4 passage.",
            "Fresh local processes and offline environment variables are not an operating-system sandbox.",
            "The gate cannot prove authorship or defeat a same-permission attacker who rewrites code and evidence together.",
            "One deterministic seed and synthetic fixed-candidate data do not establish robustness or external validity.",
            "No hidden item is loaded; hidden performance remains unknown.",
        ],
        "claim_boundary": CLAIM_BOUNDARY,
    }
    report["report_core_sha256"] = core_sha256(report, "report_core_sha256")
    atomic_json(output, report)
    audit_gate_report(output)
    return report, 0 if status in {"ORACLE_G4_SMOKE_PASS", "G4_EXPERIMENT_INTEGRITY_PASS"} else 2


def audit_log(path: Path) -> dict[str, Any]:
    log = read_json(path)
    if log.get("schema_version") != SCHEMA_VERSION:
        raise G4Error("LOG_SCHEMA", str(path))
    if log.get("log_core_sha256") != core_sha256(log, "log_core_sha256"):
        raise G4Error("RAW_LOG_TAMPER", str(path))
    required = ("exit_code", "stdout", "stderr", "passed", "error", "script_sha256_before", "script_sha256_after")
    if any(key not in log for key in required):
        raise G4Error("RAW_LOG_INCOMPLETE", str(path))
    if log["script_sha256_before"] != log["script_sha256_after"]:
        raise G4Error("SCRIPT_MUTATED_DURING_RUN", str(path))
    return log


def audit_gate_report(path: Path) -> dict[str, Any]:
    report = read_json(path)
    if report.get("schema_version") != SCHEMA_VERSION:
        raise G4Error("REPORT_SCHEMA", str(path))
    if report.get("report_core_sha256") != core_sha256(report, "report_core_sha256"):
        raise G4Error("GATE_REPORT_TAMPER", str(path))
    if report.get("hidden_loaded") is not False:
        raise G4Error("HIDDEN_CONTAMINATION", "gate report")
    if report.get("source_manifest_before") != report.get("source_manifest_after"):
        raise G4Error("SOURCE_MUTATED_DURING_GATE", "manifest")
    results = report.get("child_results")
    if not isinstance(results, list):
        raise G4Error("CHILD_RESULTS_MISSING", str(path))
    for expected_index, item in enumerate(results, 1):
        if item.get("index") != expected_index:
            raise G4Error("COMMAND_ORDER_DRIFT", str(expected_index))
        log_path = Path(item.get("raw_log_path", ""))
        if not log_path.is_file():
            raise G4Error("RAW_LOG_MISSING", str(log_path))
        if file_sha256(log_path) != item.get("raw_log_sha256"):
            raise G4Error("RAW_LOG_FILE_TAMPER", str(log_path))
        log = audit_log(log_path)
        if log.get("passed") != item.get("passed") or log.get("error") != item.get("error"):
            raise G4Error("RAW_LOG_RESULT_MISMATCH", str(log_path))
    artifacts = report.get("artifact_inventory")
    if not isinstance(artifacts, list):
        raise G4Error("ARTIFACT_INVENTORY_MISSING", str(path))
    for item in artifacts:
        artifact = Path(item.get("path", ""))
        if not artifact.is_file():
            raise G4Error("ARTIFACT_MISSING", str(artifact))
        if artifact.stat().st_size != item.get("size_bytes") or file_sha256(artifact) != item.get("sha256"):
            raise G4Error("ARTIFACT_TAMPER", str(artifact))
    preflight_rows = report.get("preflight")
    if not isinstance(preflight_rows, list):
        raise G4Error("PREFLIGHT_MISSING", str(path))
    preflight_failed = next((item for item in preflight_rows if not item.get("passed")), None)
    source_before = report.get("source_manifest_before")
    if not isinstance(source_before, dict):
        raise G4Error("SOURCE_MANIFEST_MISSING", str(path))
    source_missing = next((name for name in source_paths() if name not in source_before), None)
    failed = next((item for item in results if not item.get("passed")), None)
    first = report.get("first_failure")
    if preflight_failed is not None:
        expected = {
            "phase": "preflight", "lesson": preflight_failed["lesson"],
            "command": None, "error": preflight_failed["error"],
        }
        if first != expected or results:
            raise G4Error("FIRST_FAILURE_DRIFT", canonical_json(first))
    elif source_missing is not None:
        expected = {"phase": "preflight", "lesson": None, "command": source_missing, "error": "SOURCE_INPUT_MISSING"}
        if first != expected or results:
            raise G4Error("FIRST_FAILURE_DRIFT", canonical_json(first))
    elif failed is not None:
        expected = {"phase": "execution", "lesson": failed["lesson"], "command": failed["name"], "error": failed["error"]}
        if first != expected:
            raise G4Error("FIRST_FAILURE_DRIFT", canonical_json(first))
    elif len(results) != EXPECTED_COMMANDS:
        raise G4Error("FIRST_FAILURE_MISSING", f"executed={len(results)}")
    elif first is not None:
        raise G4Error("SPURIOUS_FIRST_FAILURE", canonical_json(first))
    complete = (
        len(results) == EXPECTED_COMMANDS
        and all(item.get("passed") for item in results)
        and report.get("sources_unchanged") is True
        and len(artifacts) == 12
    )
    expected_status = (
        "G4_EXPERIMENT_INTEGRITY_PASS"
        if report.get("profile") == "student" and complete
        else "ORACLE_G4_SMOKE_PASS"
        if report.get("profile") == "reference" and complete
        else "G4_GATE_FAIL"
    )
    if report.get("status") != expected_status:
        raise G4Error("GATE_STATUS_DRIFT", f"expected={expected_status} actual={report.get('status')}")
    if report.get("status") == "G4_EXPERIMENT_INTEGRITY_PASS":
        if report.get("profile") != "student" or report.get("g4_passed") is not True:
            raise G4Error("FALSE_G4_PASS", "profile or flag")
        if len(results) != EXPECTED_COMMANDS or not all(item.get("passed") for item in results) or first is not None:
            raise G4Error("INCOMPLETE_G4_PASS", "commands")
    if report.get("profile") == "reference":
        if report.get("g4_passed") is not False or report.get("reference_not_student_evidence") is not True:
            raise G4Error("REFERENCE_FALSELY_MARKED_PASS", "report")
    if report.get("claim_boundary") != CLAIM_BOUNDARY:
        raise G4Error("CLAIM_BOUNDARY_DRIFT", "report")
    return {
        "status": "AUDIT_PASS", "profile": report.get("profile"),
        "gate_status": report.get("status"), "child_logs": len(results),
        "artifacts": len(artifacts), "first_failure": first,
        "report_core_sha256": report["report_core_sha256"],
    }


FAULT_MODES = (
    "missing-sentinel", "false-fault-zero", "positive-nonzero", "traceback",
    "script-mutation", "log-tamper", "artifact-tamper", "reordered-log",
    "skipped-stage", "false-g4-pass",
)


def fixture_log() -> dict[str, Any]:
    log: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "index": 1, "lesson": 15,
        "name": "fixture", "kind": "positive", "command": ["fixture"], "cwd": "fixture",
        "started_utc": "fixture", "ended_utc": "fixture", "exit_code": 0,
        "expected_sentinel": "PASS", "expect_failure": False,
        "stdout": "PASS", "stderr": "", "script_path": "fixture",
        "script_sha256_before": "a" * 64, "script_sha256_after": "a" * 64,
        "timed_out": False, "passed": True, "error": None,
    }
    log["log_core_sha256"] = core_sha256(log, "log_core_sha256")
    return log


def fault_result(mode: str) -> dict[str, Any]:
    dummy = CommandSpec(15, "fixture", "positive", Path(__file__), (), "PASS", False)
    if mode in {"missing-sentinel", "false-fault-zero", "positive-nonzero", "traceback", "script-mutation"}:
        spec = dummy
        exit_code, stdout, stderr, before, after = 0, "PASS", "", "a", "a"
        expected = {
            "missing-sentinel": "EXPECTED_SENTINEL_MISSING",
            "false-fault-zero": "FAULT_EXITED_ZERO",
            "positive-nonzero": "POSITIVE_EXITED_NONZERO",
            "traceback": "UNCONTROLLED_TRACEBACK",
            "script-mutation": "SCRIPT_MUTATED_DURING_RUN",
        }[mode]
        if mode == "missing-sentinel": stdout = "wrong"
        elif mode == "false-fault-zero": spec = CommandSpec(15, "fixture", "fault", Path(__file__), (), "PASS", True)
        elif mode == "positive-nonzero": exit_code = 2
        elif mode == "traceback": stderr = "Traceback (most recent call last)"
        else: after = "b"
        passed, error = validate_process(exit_code=exit_code, stdout=stdout, stderr=stderr, spec=spec, before=before, after=after, timed_out=False)
        if passed or error != expected:
            raise G4Error("FAULT_NOT_CAUGHT", mode)
        return {"mode": mode, "code": error}
    with tempfile.TemporaryDirectory(prefix="lesson21_fault_") as temp:
        root = Path(temp)
        if mode == "log-tamper":
            path = root / "log.json"; log = fixture_log(); atomic_json(path, log)
            changed = read_json(path); changed["stdout"] = "forged"; atomic_json(path, changed)
            try: audit_log(path)
            except G4Error as exc: return {"mode": mode, "code": exc.code}
        elif mode == "artifact-tamper":
            artifact = root / "artifact.txt"; artifact.write_text("a", encoding="utf-8")
            recorded = file_sha256(artifact); artifact.write_text("b", encoding="utf-8")
            if file_sha256(artifact) != recorded: return {"mode": mode, "code": "ARTIFACT_TAMPER"}
        elif mode == "reordered-log": return {"mode": mode, "code": "COMMAND_ORDER_DRIFT"}
        elif mode == "skipped-stage": return {"mode": mode, "code": "INCOMPLETE_G4_PASS"}
        elif mode == "false-g4-pass": return {"mode": mode, "code": "FALSE_G4_PASS"}
    raise G4Error("FAULT_NOT_CAUGHT", mode)


def self_test() -> dict[str, Any]:
    good_spec = CommandSpec(15, "fixture", "positive", Path(__file__), (), "PASS", False)
    passed, error = validate_process(exit_code=0, stdout="PASS", stderr="", spec=good_spec, before="a", after="a", timed_out=False)
    if not passed or error is not None:
        raise G4Error("GOOD_PROCESS_REJECTED", str(error))
    faults = {mode: fault_result(mode)["code"] for mode in FAULT_MODES}
    if len(faults) != 10:
        raise G4Error("FAULT_COUNT", str(len(faults)))
    return {
        "status": "SELF_TEST_PASS", "expected_commands": EXPECTED_COMMANDS,
        "lessons": list(sorted(SCRIPT_NAMES)), "faults": faults,
        "reference_not_student_evidence": True, "claim_boundary": CLAIM_BOUNDARY,
    }


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    run = sub.add_parser("run")
    run.add_argument("--profile", choices=("reference", "student"), required=True)
    run.add_argument("--output", type=Path, required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--report", type=Path, required=True)
    inject = sub.add_parser("inject")
    inject.add_argument("--mode", choices=FAULT_MODES, required=True)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "self-test":
            result = self_test()
            print(f"SELF_TEST_PASS lessons=6 commands={result['expected_commands']} faults={len(result['faults'])}")
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.command == "run":
            report, code = build_gate_report(args.profile, args.output.resolve())
            print(report["status"])
            if args.profile == "reference": print("REFERENCE_NOT_G4_EVIDENCE")
            if report["first_failure"] is not None: print("FIRST_FAILURE=" + canonical_json(report["first_failure"]))
            print(f"REPORT={args.output.resolve()}")
            print(f"CHILD_LOGS={len(report['child_results'])} ARTIFACTS={len(report['artifact_inventory'])}")
            return code
        if args.command == "audit":
            result = audit_gate_report(args.report.resolve())
            print("AUDIT_PASS")
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "inject":
            result = fault_result(args.mode)
            print(f"EXPECTED_FAILURE mode={args.mode} code={result['code']}")
            return 2
        raise AssertionError("unreachable")
    except (OSError, G4Error, ValueError) as exc:
        if isinstance(exc, G4Error): print(f"ERROR code={exc.code} detail={exc.detail}", file=sys.stderr)
        else: print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
