"""Lesson 7 G1 gate: rerun Lessons 2-6 in fresh child processes.

The reference profile is an oracle/environment smoke test only.  A learner may
claim G1 only after the student profile passes with independently written
scripts that implement the documented command and artifact contracts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


SCHEMA_VERSION = "lesson07.g1.v1"
ROOT = Path(__file__).resolve().parents[2]
LESSON_CODE = ROOT / "练习代码"
REFERENCE_SCRIPTS = {
    "lesson02": LESSON_CODE / "第02课" / "train_mlp_reference.py",
    "lesson03": LESSON_CODE / "第03课" / "metrics_reference.py",
    "lesson04": LESSON_CODE / "第04课" / "attention_reference.py",
    "lesson05": LESSON_CODE / "第05课" / "tiny_lm_reference.py",
    "lesson06": LESSON_CODE / "第06课" / "local_baseline_reference.py",
}
STUDENT_SCRIPTS = {
    "lesson02": LESSON_CODE / "第02课" / "train_mlp.py",
    "lesson03": LESSON_CODE / "第03课" / "metrics.py",
    "lesson04": LESSON_CODE / "第04课" / "attention_student.py",
    "lesson05": LESSON_CODE / "第05课" / "tiny_lm_student.py",
    "lesson06": LESSON_CODE / "第06课" / "local_baseline_student.py",
}
EXPECTED_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
EXPECTED_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
EXPECTED_L6_FAULTS = {
    "floating-revision": "FLOATING_REVISION",
    "prompt-drift": "PROMPT_DRIFT",
    "sampling-labeled-greedy": "SAMPLING_LABELED_GREEDY",
    "missing-token-ids": "MISSING_OUTPUT_TOKEN_IDS",
    "same-run-replay": "RUN_ID_NOT_DISTINCT",
}
ACTIVE_COMMANDS: list[dict[str, Any]] = []
ACTIVE_CHECKS: list[dict[str, Any]] = []


class GateFailure(RuntimeError):
    """A falsifiable gate condition was not met."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def strict_json_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=reject_json_constant)


def strict_json_file(path: Path) -> Any:
    if not path.is_file() or path.stat().st_size == 0:
        raise GateFailure(f"FRESH_ARTIFACT_MISSING:{path}")
    try:
        return strict_json_loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise GateFailure(f"ARTIFACT_JSON_INVALID:{path}:{error}") from error


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def need(checks: list[dict[str, Any]], name: str, condition: bool, observed: Any) -> None:
    global ACTIVE_CHECKS
    checks.append({"name": name, "passed": bool(condition), "observed": observed})
    ACTIVE_CHECKS = checks
    if not condition:
        raise GateFailure(f"CHECK_FAILED:{name}:{observed}")


def number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateFailure(f"NUMBER_REQUIRED:{label}:{value!r}")
    converted = float(value)
    if not math.isfinite(converted):
        raise GateFailure(f"NONFINITE_VALUE:{label}:{value!r}")
    return converted


def require_finite_tree(value: Any, label: str = "root") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        number(value, label)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            require_finite_tree(item, f"{label}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            require_finite_tree(item, f"{label}.{key}")
        return
    raise GateFailure(f"UNSUPPORTED_ARTIFACT_TYPE:{label}:{type(value).__name__}")


def clean_environment() -> dict[str, str]:
    environment = dict(os.environ)
    for key in (
        "PYTHONHOME",
        "PYTHONPATH",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        environment.pop(key, None)
    environment.update(
        {
            "PYTHONHASHSEED": "0",
            "PYTHONNOUSERSITE": "1",
            "PYTHONUTF8": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "HF_ENDPOINT": "https://huggingface.co",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return environment


def run_process(
    script: Path,
    arguments: list[str],
    *,
    cwd: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    before_hash = sha256_file(script)
    command = [sys.executable, str(script), *arguments]
    started_utc = utc_now()
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=clean_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        process.kill()
        stdout, stderr = process.communicate()
    duration = time.perf_counter() - started
    after_hash = sha256_file(script)
    return {
        "command": command,
        "cwd": str(cwd),
        "pid": process.pid,
        "parent_pid": os.getpid(),
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "duration_seconds": duration,
        "exit_code": process.returncode,
        "timed_out": timed_out,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_sha256": sha256_bytes(stdout.encode("utf-8")),
        "stderr_sha256": sha256_bytes(stderr.encode("utf-8")),
        "script_sha256_before": before_hash,
        "script_sha256_after": after_hash,
        "script_unchanged": before_hash == after_hash,
    }


def command_integrity(record: dict[str, Any]) -> None:
    if record["timed_out"]:
        raise GateFailure(f"CHILD_TIMEOUT:{record['command']}")
    if record["pid"] == record["parent_pid"]:
        raise GateFailure("NOT_A_FRESH_PROCESS")
    if not record["script_unchanged"]:
        raise GateFailure(f"SCRIPT_CHANGED_DURING_RUN:{record['command'][1]}")


def expected_success(record: dict[str, Any], sentinel: str) -> None:
    command_integrity(record)
    if record["exit_code"] != 0:
        raise GateFailure(
            f"EXPECTED_SUCCESS_EXIT:{record['exit_code']}:{record['command']}"
        )
    if sentinel not in record["stdout"]:
        raise GateFailure(f"SUCCESS_SENTINEL_MISSING:{sentinel}")


def expected_failure(
    record: dict[str, Any], sentinel: str, required_text: str | None = None
) -> None:
    command_integrity(record)
    combined = record["stdout"] + "\n" + record["stderr"]
    if record["exit_code"] == 0:
        raise GateFailure(f"FAULT_EXITED_ZERO:{sentinel}")
    if sentinel not in combined:
        raise GateFailure(f"FAULT_SENTINEL_MISSING:{sentinel}")
    if required_text is not None and required_text not in combined:
        raise GateFailure(f"FAULT_REASON_MISSING:{required_text}")


def result_json(stdout: str) -> dict[str, Any]:
    rows = [line[len("RESULT_JSON=") :] for line in stdout.splitlines() if line.startswith("RESULT_JSON=")]
    if len(rows) != 1:
        raise GateFailure(f"RESULT_JSON_COUNT:{len(rows)}")
    result = strict_json_loads(rows[0])
    if not isinstance(result, dict):
        raise GateFailure("RESULT_JSON_NOT_OBJECT")
    require_finite_tree(result)
    return result


def json_after_marker(stdout: str, marker: str) -> dict[str, Any]:
    position = stdout.find(marker)
    if position < 0:
        raise GateFailure(f"JSON_MARKER_MISSING:{marker}")
    remainder = stdout[position + len(marker) :].strip()
    decoder = json.JSONDecoder(parse_constant=reject_json_constant)
    try:
        value, end = decoder.raw_decode(remainder)
    except (json.JSONDecodeError, ValueError) as error:
        raise GateFailure(f"JSON_AFTER_MARKER_INVALID:{marker}:{error}") from error
    if remainder[end:].strip():
        raise GateFailure(f"TRAILING_OUTPUT_AFTER_JSON:{marker}")
    if not isinstance(value, dict):
        raise GateFailure(f"JSON_AFTER_MARKER_NOT_OBJECT:{marker}")
    require_finite_tree(value)
    return value


def one_line_json_after(stdout: str, marker: str) -> dict[str, Any]:
    lines = stdout.splitlines()
    for index, line in enumerate(lines):
        if marker in line:
            for candidate in lines[index + 1 :]:
                if candidate.strip():
                    value = strict_json_loads(candidate)
                    if not isinstance(value, dict):
                        raise GateFailure(f"FAULT_JSON_NOT_OBJECT:{marker}")
                    require_finite_tree(value)
                    return value
    raise GateFailure(f"FAULT_JSON_MISSING:{marker}")


def execute(
    commands: list[dict[str, Any]],
    script: Path,
    arguments: list[str],
    timeout_seconds: int,
) -> dict[str, Any]:
    global ACTIVE_COMMANDS
    record = run_process(
        script,
        arguments,
        cwd=script.parent,
        timeout_seconds=timeout_seconds,
    )
    commands.append(record)
    ACTIVE_COMMANDS = commands
    return record


def gate_lesson02(script: Path, run_dir: Path, timeout: int) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    step80 = run_dir / "lesson02_step80.pt"
    step120 = run_dir / "lesson02_step120.pt"
    should_not_exist = run_dir / "lesson02_fault_should_not_exist.pt"

    train_cmd = execute(commands, script, ["train", "--steps", "80", "--checkpoint", str(step80)], timeout)
    expected_success(train_cmd, "RESULT_JSON=")
    train = result_json(train_cmd["stdout"])
    need(checks, "l2.train.command", train.get("command") == "train", train.get("command"))
    need(checks, "l2.train.pid", isinstance(train.get("pid"), int) and train.get("pid") != os.getpid(), train.get("pid"))
    initial = number(train.get("initial_validation_loss"), "l2.initial_loss")
    final = number(train.get("final_validation_loss"), "l2.final_loss")
    accuracy = number(train.get("final_validation_accuracy"), "l2.accuracy")
    need(checks, "l2.loss_drop", final <= initial * 0.5, {"initial": initial, "final": final})
    need(checks, "l2.accuracy", accuracy >= 0.90, accuracy)
    need(checks, "l2.optimizer_state", int(train.get("optimizer_state_entries", 0)) > 0, train.get("optimizer_state_entries"))
    need(checks, "l2.parameter_changed", number(train.get("first_parameter_delta"), "l2.parameter_delta") > 0, train.get("first_parameter_delta"))
    need(checks, "l2.eval_repeat", number(train.get("eval_repeat_max_diff"), "l2.eval_repeat") <= 1e-7, train.get("eval_repeat_max_diff"))
    need(checks, "l2.dropout_active", number(train.get("train_repeat_max_diff"), "l2.train_repeat") > 0, train.get("train_repeat_max_diff"))
    need(checks, "l2.step80_created", step80.is_file() and step80.stat().st_size > 0, str(step80))

    verify80_cmd = execute(commands, script, ["verify", "--checkpoint", str(step80)], timeout)
    expected_success(verify80_cmd, "RESULT_JSON=")
    verify80 = result_json(verify80_cmd["stdout"])
    need(checks, "l2.verify80.pid", isinstance(verify80.get("pid"), int) and verify80.get("pid") != os.getpid(), verify80.get("pid"))
    need(checks, "l2.verify80.step", verify80.get("loaded_step") == 80, verify80.get("loaded_step"))
    need(checks, "l2.verify80.probe", number(verify80.get("max_abs_logit_diff"), "l2.verify80.probe") <= 1e-7, verify80.get("max_abs_logit_diff"))
    need(checks, "l2.verify80.strict", verify80.get("strict_load") is True, verify80.get("strict_load"))
    need(checks, "l2.verify80.provenance", verify80.get("saved_by_pid") == train.get("pid"), verify80.get("saved_by_pid"))

    resume_cmd = execute(commands, script, ["resume", "--checkpoint-in", str(step80), "--additional-steps", "40", "--checkpoint-out", str(step120)], timeout)
    expected_success(resume_cmd, "RESULT_JSON=")
    resume = result_json(resume_cmd["stdout"])
    need(checks, "l2.resume.pid", isinstance(resume.get("pid"), int) and resume.get("pid") != os.getpid(), resume.get("pid"))
    need(checks, "l2.resume.steps", resume.get("loaded_step") == 80 and resume.get("saved_step") == 120, {"loaded": resume.get("loaded_step"), "saved": resume.get("saved_step")})
    need(checks, "l2.resume.probe", number(resume.get("max_abs_logit_diff_before_resume"), "l2.resume.probe") <= 1e-7, resume.get("max_abs_logit_diff_before_resume"))
    need(checks, "l2.resume.optimizer", int(resume.get("optimizer_state_entries_before_resume", 0)) > 0, resume.get("optimizer_state_entries_before_resume"))
    need(checks, "l2.step120_created", step120.is_file() and step120.stat().st_size > 0, str(step120))

    verify120_cmd = execute(commands, script, ["verify", "--checkpoint", str(step120)], timeout)
    expected_success(verify120_cmd, "RESULT_JSON=")
    verify120 = result_json(verify120_cmd["stdout"])
    need(checks, "l2.verify120.pid", isinstance(verify120.get("pid"), int) and verify120.get("pid") != os.getpid(), verify120.get("pid"))
    need(checks, "l2.verify120.step", verify120.get("loaded_step") == 120, verify120.get("loaded_step"))
    need(checks, "l2.verify120.provenance", verify120.get("saved_by_pid") == resume.get("pid"), verify120.get("saved_by_pid"))

    audit_cmd = execute(commands, script, ["audit", "--checkpoint", str(step120)], timeout)
    expected_success(audit_cmd, "RESULT_JSON=")
    audit = result_json(audit_cmd["stdout"])
    need(checks, "l2.audit.pid", isinstance(audit.get("pid"), int) and audit.get("pid") != os.getpid(), audit.get("pid"))
    need(checks, "l2.audit.steps", audit.get("audited_steps") == 120, audit.get("audited_steps"))
    need(checks, "l2.audit.parity", audit.get("same_environment_continuation_parity") is True, audit.get("same_environment_continuation_parity"))
    need(checks, "l2.audit.parameter_diff", number(audit.get("max_parameter_abs_diff"), "l2.audit.diff") <= 1e-7, audit.get("max_parameter_abs_diff"))

    fault_cmd = execute(commands, script, ["train", "--steps", "5", "--checkpoint", str(should_not_exist), "--inject-failure", "skip-zero-grad"], timeout)
    expected_failure(fault_cmd, "EXPECTED_FAILURE", "stale gradients")
    need(checks, "l2.fault_fail_closed", not should_not_exist.exists(), str(should_not_exist))
    child_pids = [record["pid"] for record in commands]
    need(checks, "l2.fresh_processes", len(set(child_pids)) == len(child_pids), child_pids)
    reported_pids = [train.get("pid"), verify80.get("pid"), resume.get("pid"), verify120.get("pid"), audit.get("pid")]
    need(checks, "l2.reported_fresh_processes", len(set(reported_pids)) == len(reported_pids) and os.getpid() not in reported_pids, reported_pids)
    return {
        "id": "L2_TRAIN_CHECKPOINT",
        "passed": True,
        "checks": checks,
        "commands": commands,
        "artifacts": {
            "step80": str(step80),
            "step80_sha256": sha256_file(step80),
            "step120": str(step120),
            "step120_sha256": sha256_file(step120),
        },
    }


def gate_lesson03(script: Path, run_dir: Path, timeout: int) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    report_path = run_dir / "lesson03_report.json"
    command = execute(commands, script, ["run", "--output", str(report_path)], timeout)
    expected_success(command, "RUN_STATUS=PASS")
    expected_success(command, "SELF_TEST_STATUS=PASS")
    report = strict_json_file(report_path)
    if not isinstance(report, dict):
        raise GateFailure("L3_REPORT_NOT_OBJECT")
    require_finite_tree(report)
    need(checks, "l3.schema", report.get("schema_version") == 1, report.get("schema_version"))
    differences = report.get("differences_calibrated_minus_baseline", {})
    need(checks, "l3.accuracy_invariant", abs(number(differences.get("accuracy"), "l3.accuracy_diff")) <= 1e-12, differences.get("accuracy"))
    need(checks, "l3.nll_improved", number(differences.get("nll"), "l3.nll_diff") < -0.10, differences.get("nll"))
    need(checks, "l3.brier_improved", number(differences.get("brier"), "l3.brier_diff") < -0.02, differences.get("brier"))
    need(checks, "l3.ece_improved", number(differences.get("top_label_ece"), "l3.ece_diff") < 0, differences.get("top_label_ece"))
    bootstrap = report.get("bootstrap", {})
    need(checks, "l3.paired_ci", number(bootstrap.get("paired_nll_delta", {}).get("high"), "l3.ci_high") < 0, bootstrap.get("paired_nll_delta"))
    need(checks, "l3.bootstrap_repeat", number(bootstrap.get("repeat_max_diff"), "l3.bootstrap_repeat") == 0.0, bootstrap.get("repeat_max_diff"))
    need(checks, "l3.rng_isolated", bootstrap.get("global_rng_unchanged") is True, bootstrap.get("global_rng_unchanged"))
    audit = report.get("fold_audit", {})
    need(checks, "l3.no_fold_leak", audit.get("leak_count") == 0, audit)
    need(checks, "l3.oof_once", audit.get("coverage_min") == 1 and audit.get("coverage_max") == 1, audit)
    baseline = report.get("baseline", {})
    calibrated = report.get("cross_fitted_calibrated", {})
    tables = [
        baseline.get("top_label_reliability"),
        baseline.get("unsafe_event_reliability"),
        calibrated.get("top_label_reliability"),
        calibrated.get("unsafe_event_reliability"),
    ]
    valid_tables = all(isinstance(table, list) and len(table) == 10 for table in tables)
    need(checks, "l3.reliability_tables", valid_tables, [len(table) if isinstance(table, list) else None for table in tables])
    totals = [sum(int(row["count"]) for row in table) for table in tables]
    need(checks, "l3.reliability_coverage", len(set(totals)) == 1 and totals[0] > 0, totals)
    limitations = report.get("limitations", [])
    need(checks, "l3.claim_boundary", isinstance(limitations, list) and any("does not imply" in item for item in limitations), limitations)

    fault_specs = {
        "naive-ce": "non-finite",
        "reverse-kl": "KL(Q||P)",
        "unpaired-bootstrap": "zero-width paired CI",
    }
    for mode, reason in fault_specs.items():
        fault = execute(commands, script, ["inject", "--mode", mode], timeout)
        expected_failure(fault, "EXPECTED_FAILURE", reason)
        need(checks, f"l3.fault.{mode}", True, {"exit_code": fault["exit_code"], "reason": reason})
    return {
        "id": "L3_MEASUREMENT",
        "passed": True,
        "checks": checks,
        "commands": commands,
        "artifacts": {"report": str(report_path), "sha256": sha256_file(report_path)},
    }


def gate_lesson04(script: Path, run_dir: Path, timeout: int) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    report_path = run_dir / "lesson04_causality.json"
    command = execute(commands, script, ["audit", "--trials", "32", "--output", str(report_path)], timeout)
    expected_success(command, "AUDIT_PASS")
    report = strict_json_file(report_path)
    if not isinstance(report, dict):
        raise GateFailure("L4_REPORT_NOT_OBJECT")
    require_finite_tree(report)
    need(checks, "l4.schema", report.get("schema_version") == "lesson04.v1", report.get("schema_version"))
    oracle = report.get("oracle_and_gradcheck", {})
    need(checks, "l4.oracle_forward", number(oracle.get("forward_max_abs_diff"), "l4.forward_diff") <= 1e-10, oracle.get("forward_max_abs_diff"))
    need(checks, "l4.oracle_gradient", number(oracle.get("gradient_max_abs_diff"), "l4.gradient_diff") <= 1e-9, oracle.get("gradient_max_abs_diff"))
    need(checks, "l4.gradcheck", oracle.get("gradcheck") is True, oracle.get("gradcheck"))
    backward = report.get("backward", {})
    need(checks, "l4.gradients_finite", backward.get("all_gradients_finite") is True, backward.get("all_gradients_finite"))
    need(checks, "l4.gradient_flow", number(backward.get("min_core_gradient_norm"), "l4.min_grad") > 1e-10, backward.get("min_core_gradient_norm"))
    need(checks, "l4.parameter_update", number(backward.get("max_parameter_update"), "l4.update") > 0, backward.get("max_parameter_update"))
    causal = report.get("causality", {})
    rows = causal.get("rows", [])
    need(checks, "l4.trial_count", causal.get("trials") == 32 and isinstance(rows, list) and len(rows) == 32, {"trials": causal.get("trials"), "rows": len(rows) if isinstance(rows, list) else None})
    need(checks, "l4.prefix_isolation", number(causal.get("max_prefix_abs_diff"), "l4.prefix") <= 1e-10, causal.get("max_prefix_abs_diff"))
    need(checks, "l4.future_gradient", number(causal.get("max_future_gradient"), "l4.future_grad") <= 1e-12, causal.get("max_future_gradient"))
    need(checks, "l4.past_probe_sensitive", number(causal.get("min_past_gradient_norm"), "l4.past_grad") > 1e-8, causal.get("min_past_gradient_norm"))
    rows_ok = all(
        row.get("trial") == index
        and row.get("suffix_changed") is True
        and int(row.get("suffix_shift", 0)) >= 1
        and number(row.get("prefix_max_abs_diff"), f"l4.rows[{index}].prefix") <= 1e-10
        and number(row.get("future_gradient_max"), f"l4.rows[{index}].future") <= 1e-12
        for index, row in enumerate(rows)
    )
    need(checks, "l4.per_trial_evidence", rows_ok, "32 rows checked")
    need(checks, "l4.cut_coverage", 0 in {int(row["cut"]) for row in rows} and len({int(row["seq_len"]) for row in rows}) >= 7, {"cuts": sorted({int(row["cut"]) for row in rows}), "seq_lens": sorted({int(row["seq_len"]) for row in rows})})

    for mode in ("no-mask", "post-softmax-mask", "wrong-head-merge"):
        marker = f"EXPECTED_FAILURE:{mode}"
        fault = execute(commands, script, ["inject", "--mode", mode], timeout)
        expected_failure(fault, marker)
        evidence = one_line_json_after(fault["stdout"], marker)
        detected = evidence.get("detected") is True and (
            number(evidence.get("max_prefix_abs_diff"), f"l4.{mode}.prefix") > 1e-8
            or number(evidence.get("max_future_gradient"), f"l4.{mode}.future") > 1e-10
        )
        need(checks, f"l4.fault.{mode}", detected, evidence)
    return {
        "id": "L4_CAUSAL_ATTENTION",
        "passed": True,
        "checks": checks,
        "commands": commands,
        "artifacts": {"report": str(report_path), "sha256": sha256_file(report_path)},
    }


def gate_lesson05(script: Path, run_dir: Path, timeout: int) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    train_path = run_dir / "lesson05_training.json"
    resume_path = run_dir / "lesson05_resume.json"
    checkpoint_path = run_dir / "lesson05_resume.pt"
    command = execute(commands, script, ["train", "--steps", "600", "--output", str(train_path)], timeout)
    expected_success(command, "TRAIN_PASS")
    train_report = strict_json_file(train_path)
    if not isinstance(train_report, dict):
        raise GateFailure("L5_TRAIN_REPORT_NOT_OBJECT")
    require_finite_tree(train_report)
    need(checks, "l5.schema", train_report.get("schema_version") == "lesson05.v1", train_report.get("schema_version"))
    training = train_report.get("training", {})
    initial = number(training.get("initial", {}).get("loss"), "l5.initial_loss")
    final = number(training.get("final", {}).get("loss"), "l5.final_loss")
    accuracy = number(training.get("final", {}).get("token_accuracy"), "l5.accuracy")
    gate = training.get("overfit_gate", {})
    need(checks, "l5.steps", training.get("steps") == 600, training.get("steps"))
    need(checks, "l5.overfit", gate.get("passed") is True and final <= 0.05 and accuracy >= 0.99 and final <= initial * 0.02, {"initial": initial, "final": final, "accuracy": accuracy, "gate": gate})
    history = training.get("history", [])
    history_ok = isinstance(history, list) and len(history) >= 3 and history[0].get("step") == 0 and history[-1].get("step") == 600 and all(row.get("all_finite") is True for row in history[1:])
    need(checks, "l5.full_curve", history_ok, {"rows": len(history) if isinstance(history, list) else None, "first": history[0].get("step") if history else None, "last": history[-1].get("step") if history else None})
    need(checks, "l5.claim_boundary", "not validation, generalization, or safety evidence" in str(training.get("claim_boundary", "")), training.get("claim_boundary"))

    resume_command = execute(commands, script, ["resume-test", "--split-step", "100", "--tail-steps", "15", "--checkpoint", str(checkpoint_path), "--output", str(resume_path)], timeout)
    expected_success(resume_command, "RESUME_PASS")
    resume_report = strict_json_file(resume_path)
    if not isinstance(resume_report, dict):
        raise GateFailure("L5_RESUME_REPORT_NOT_OBJECT")
    require_finite_tree(resume_report)
    resume = resume_report.get("resume", {})
    need(checks, "l5.resume_steps", resume.get("split_step") == 100 and resume.get("tail_steps") == 15 and resume.get("restored_step") == 100 and resume.get("final_step") == 115, resume)
    need(checks, "l5.resume_parameter", number(resume.get("parameter_max_abs_diff"), "l5.parameter_diff") <= 1e-7, resume.get("parameter_max_abs_diff"))
    need(checks, "l5.resume_optimizer", number(resume.get("optimizer_state_max_abs_diff"), "l5.optimizer_diff") <= 1e-7, resume.get("optimizer_state_max_abs_diff"))
    need(checks, "l5.resume_loss", number(resume.get("tail_loss_max_abs_diff"), "l5.loss_diff") <= 1e-8, resume.get("tail_loss_max_abs_diff"))
    need(checks, "l5.resume_rng", resume.get("rng_state_equal") is True and resume.get("equivalent") is True, {"rng": resume.get("rng_state_equal"), "equivalent": resume.get("equivalent")})
    need(checks, "l5.checkpoint_created", checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0, str(checkpoint_path))

    expected_codes = {
        "high-lr": "NUMERIC_UNSTABLE",
        "target-leak": "DATA_ALIGNMENT_ERROR",
        "model-only-resume": "RESUME_STATE_INCOMPLETE",
    }
    for mode, error_code in expected_codes.items():
        marker = f"EXPECTED_FAILURE:{mode}"
        fault = execute(commands, script, ["inject", "--mode", mode], timeout)
        expected_failure(fault, marker)
        evidence = one_line_json_after(fault["stdout"], marker)
        condition = evidence.get("detected") is True and evidence.get("error_code") == error_code
        if mode == "target-leak":
            condition = condition and evidence.get("optimizer_steps") == 0
        need(checks, f"l5.fault.{mode}", condition, evidence)
    return {
        "id": "L5_TINYLM_RELIABILITY",
        "passed": True,
        "checks": checks,
        "commands": commands,
        "artifacts": {
            "training_report": str(train_path),
            "training_sha256": sha256_file(train_path),
            "resume_report": str(resume_path),
            "resume_sha256": sha256_file(resume_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
        },
    }


def gate_lesson06(script: Path, run_dir: Path, timeout: int) -> dict[str, Any]:
    del run_dir  # This group intentionally creates no model or generation artifact.
    checks: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    source = script.read_text(encoding="utf-8")
    static_contract = {
        "model_id": EXPECTED_MODEL_ID in source,
        "full_revision": EXPECTED_REVISION in source,
        "offline_flag": "HF_HUB_OFFLINE" in source,
        "remote_code_disabled": bool(re.search(r"(?:['\"]trust_remote_code['\"]\s*:\s*False|trust_remote_code\s*=\s*False)", source)),
        "safetensors_required": bool(re.search(r"(?:['\"]use_safetensors['\"]\s*:\s*True|use_safetensors\s*=\s*True)", source)),
        "greedy_explicit": bool(re.search(r"do_sample\s*=\s*False", source)),
    }
    need(checks, "l6.static_contract", all(static_contract.values()), static_contract)
    command = execute(commands, script, ["self-test"], timeout)
    expected_success(command, "SELF_TEST_PASS")
    report = json_after_marker(command["stdout"], "SELF_TEST_PASS")
    need(checks, "l6.pin", report.get("pin_ok") is True, report.get("pin_ok"))
    need(checks, "l6.generation_config", report.get("config_ok") is True, report.get("config_ok"))
    comparison = report.get("comparison", {})
    need(checks, "l6.fixture_replay", comparison.get("passed") is True and comparison.get("matched") == 3 and comparison.get("expected") == 3 and comparison.get("runs_distinct") is True, comparison)
    io_checks = report.get("io_checks", {})
    need(checks, "l6.atomic_jsonl", io_checks.get("atomic_round_trip") is True, io_checks)
    need(checks, "l6.bad_json_rejected", io_checks.get("truncated_rejected") == "JSONL_INVALID" and io_checks.get("nonfinite_rejected") == "JSONL_INVALID", io_checks)
    selftest_faults = {row.get("mode"): row.get("error_code") for row in report.get("faults", []) if isinstance(row, dict) and row.get("detected") is True}
    need(checks, "l6.selftest_fault_matrix", selftest_faults == EXPECTED_L6_FAULTS, selftest_faults)

    for mode, error_code in EXPECTED_L6_FAULTS.items():
        marker = f"EXPECTED_FAILURE:{mode}:{error_code}"
        fault = execute(commands, script, ["inject", "--mode", mode], timeout)
        expected_failure(fault, marker, error_code)
        evidence = one_line_json_after(fault["stdout"], marker)
        need(checks, f"l6.fault.{mode}", evidence.get("detected") is True and evidence.get("error_code") == error_code, evidence)
    return {
        "id": "L6_AUDIT_CONTRACT_MODEL_FREE",
        "passed": True,
        "checks": checks,
        "commands": commands,
        "artifacts": {},
        "real_model_execution": "NOT_RUN_BY_DESIGN",
        "boundary": (
            "This gate validates pin/config/schema/comparator/fault behavior only. "
            "It does not download weights, run Qwen, or prove the Lesson 6 A/B replay."
        ),
    }


GATE_FUNCTIONS: list[tuple[str, Callable[[Path, Path, int], dict[str, Any]]]] = [
    ("lesson02", gate_lesson02),
    ("lesson03", gate_lesson03),
    ("lesson04", gate_lesson04),
    ("lesson05", gate_lesson05),
    ("lesson06", gate_lesson06),
]


def runtime_metadata() -> dict[str, Any]:
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "torch_distribution_version": torch_version,
        "platform": platform.platform(),
        "gate_pid": os.getpid(),
        "network_policy": "HF_HUB_OFFLINE=1; model download forbidden",
        "cuda_visible_devices": "empty; CPU gate",
    }


def script_preflight(profile: str) -> tuple[dict[str, Path], dict[str, Any]]:
    scripts = REFERENCE_SCRIPTS if profile == "reference" else STUDENT_SCRIPTS
    rows: dict[str, Any] = {}
    passed = True
    for lesson, path in scripts.items():
        exists = path.is_file()
        row: dict[str, Any] = {"path": str(path), "exists": exists}
        if exists:
            row["sha256"] = sha256_file(path)
            row["is_symlink"] = path.is_symlink()
            if profile == "student":
                reference = REFERENCE_SCRIPTS[lesson]
                row["reference_path"] = str(reference)
                row["reference_sha256"] = sha256_file(reference)
                row["byte_distinct_from_reference"] = row["sha256"] != row["reference_sha256"]
                if path.resolve() == reference.resolve() or not row["byte_distinct_from_reference"]:
                    passed = False
            if path.is_symlink():
                passed = False
        else:
            passed = False
        rows[lesson] = row
    return scripts, {"passed": passed, "scripts": rows}


def failed_group(
    group_id: str,
    error: Exception,
    commands: list[dict[str, Any]] | None = None,
    checks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": group_id,
        "passed": False,
        "error_type": type(error).__name__,
        "error": str(error),
        "commands": commands or [],
        "checks": checks or [],
    }


def run_gate(profile: str, output: Path, timeout: int) -> tuple[dict[str, Any], int]:
    global ACTIVE_COMMANDS, ACTIVE_CHECKS
    started = time.perf_counter()
    started_utc = utc_now()
    run_id = str(uuid.uuid4())
    output = output.resolve()
    run_dir = output.parent / "g1_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    scripts, preflight = script_preflight(profile)
    matrix: list[dict[str, Any]] = []
    if preflight["passed"]:
        for lesson, gate_function in GATE_FUNCTIONS:
            ACTIVE_COMMANDS = []
            ACTIVE_CHECKS = []
            try:
                matrix.append(gate_function(scripts[lesson], run_dir, timeout))
            except Exception as error:
                matrix.append(
                    failed_group(
                        lesson.upper(),
                        error,
                        commands=ACTIVE_COMMANDS,
                        checks=ACTIVE_CHECKS,
                    )
                )
    technical_pass = bool(preflight["passed"]) and len(matrix) == len(GATE_FUNCTIONS) and all(row.get("passed") is True for row in matrix)
    g1_pass = profile == "student" and technical_pass
    if profile == "reference" and technical_pass:
        status = "ORACLE_SMOKE_PASS"
    elif profile == "reference":
        status = "ORACLE_SMOKE_FAIL"
    elif g1_pass:
        status = "G1_PASS"
    else:
        status = "G1_FAIL"
    report = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "profile": profile,
        "status": status,
        "technical_matrix_passed": technical_pass,
        "g1_passed": g1_pass,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "duration_seconds": time.perf_counter() - started,
        "runtime": runtime_metadata(),
        "run_directory": str(run_dir),
        "preflight": preflight,
        "matrix": matrix,
        "policy": {
            "reference_profile_counts_as_g1": False,
            "student_profile_required": True,
            "fresh_child_process_per_command": True,
            "stdout_alone_is_evidence": False,
            "negative_controls_must_exit_nonzero": True,
            "lesson06_downloads_weights": False,
        },
        "limitations": [
            "A passing harness cannot prove code authorship; it only rejects exact reference copies and symlinks.",
            "Finite randomized causal tests are not a formal proof.",
            "Synthetic overfit and checkpoint parity do not prove generalization or model safety.",
            "Lesson 6 real-model prepare/run/A-B replay is not executed by this model-free gate.",
            "Same-machine reproducibility does not imply cross-version or cross-device bit equality.",
        ],
    }
    write_json_atomic(output, report)
    return report, 0 if technical_pass else 1


def expect_rejection(name: str, callback: Callable[[], None], results: list[dict[str, Any]]) -> None:
    try:
        callback()
    except GateFailure as error:
        results.append({"name": name, "passed": True, "caught": str(error)})
        return
    raise AssertionError(f"self-test did not reject {name}")


def run_self_test() -> dict[str, Any]:
    tests: list[dict[str, Any]] = []
    fake = {
        "command": [sys.executable, "fixture.py"],
        "pid": os.getpid() + 1,
        "parent_pid": os.getpid(),
        "timed_out": False,
        "exit_code": 0,
        "stdout": "FAKE_PASS\n",
        "stderr": "",
        "script_unchanged": True,
    }
    expect_rejection("exit-zero fault", lambda: expected_failure(fake, "EXPECTED_FAILURE"), tests)
    crashed = dict(fake, exit_code=1, stdout="", stderr="traceback")
    expect_rejection("crash without fault sentinel", lambda: expected_failure(crashed, "EXPECTED_FAILURE"), tests)
    mutated = dict(fake, script_unchanged=False)
    expect_rejection("script mutation", lambda: expected_success(mutated, "FAKE_PASS"), tests)

    def reject_bad_metric_despite_pass() -> None:
        expected_success(fake, "FAKE_PASS")
        fixture_checks: list[dict[str, Any]] = []
        need(
            fixture_checks,
            "fixture.accuracy_at_least_0_90",
            0.51 >= 0.90,
            0.51,
        )

    expect_rejection(
        "PASS text with failed structured threshold",
        reject_bad_metric_despite_pass,
        tests,
    )
    with tempfile.TemporaryDirectory(prefix="lesson07_gate_selftest_") as temporary:
        directory = Path(temporary)
        missing = directory / "missing.json"
        expect_rejection("missing artifact", lambda: strict_json_file(missing), tests)
        nonfinite = directory / "nonfinite.json"
        nonfinite.write_text('{"value": NaN}', encoding="utf-8")
        expect_rejection("non-finite artifact", lambda: strict_json_file(nonfinite), tests)
        fixture = directory / "fixture.py"
        fixture.write_text("import os\nprint('FIXTURE_PASS')\nprint(os.getpid())\n", encoding="utf-8")
        record = run_process(fixture, [], cwd=directory, timeout_seconds=20)
        expected_success(record, "FIXTURE_PASS")
        if record["pid"] == os.getpid():
            raise AssertionError("fixture was not a child process")
        tests.append({"name": "fresh positive child", "passed": True, "pid": record["pid"]})
    return {
        "schema_version": SCHEMA_VERSION,
        "passed": all(row["passed"] for row in tests),
        "tests": tests,
        "boundary": "self-test validates the G1 harness, not Lessons 2-6 or learner competence",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    run = subparsers.add_parser("run")
    run.add_argument("--profile", choices=("reference", "student"), required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--timeout-seconds", type=int, default=300)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "self-test":
        report = run_self_test()
        print("SELF_TEST_PASS")
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.timeout_seconds < 10:
        raise GateFailure("timeout must be at least 10 seconds")
    report, exit_code = run_gate(args.profile, args.output, args.timeout_seconds)
    print(f"{report['status']} profile={args.profile} output={args.output.resolve()}")
    if args.profile == "reference" and report["technical_matrix_passed"]:
        print("REFERENCE_NOT_G1_EVIDENCE: run --profile student for qualification")
    return exit_code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GateFailure, OSError, ValueError) as error:
        print(f"GATE_INTERNAL_ERROR:{error}", file=sys.stderr)
        raise SystemExit(2)
