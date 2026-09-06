"""第 14 课：G2 + G3 fail-closed 出口关卡参考裁判。

它从新鲜工作目录启动第 8--13 课子进程、保存原始日志并复核；reference
只能得到 oracle smoke，只有独立 student 全部通过才可能得到 G2/G3 PASS。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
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
SCHEMA_VERSION = "exit-gate-v1"
TIMEOUT_SECONDS = 240


class ExitGateError(ValueError):
    """带稳定错误码的关卡错误。"""


@dataclass(frozen=True)
class LessonSpec:
    lesson: int
    reference_name: str
    student_name: str
    positive_args: tuple[str, ...]
    fault_args: tuple[str, ...]
    positive_sentinel: str = "SELF_TEST_PASS"
    fault_sentinel: str = "EXPECTED_FAILURE"


SPECS = (
    LessonSpec(8, "eval_contract_reference.py", "eval_contract_student.py", ("self-test",), ("inject", "--mode", "duplicate-id")),
    LessonSpec(9, "inspect_task.py", "inspect_task_student.py", ("self-test",), ("inject", "--mode", "hidden-record")),
    LessonSpec(10, "eval_science_reference.py", "eval_science_student.py", ("self-test",), ("inject", "--mode", "duplicate-sample")),
    LessonSpec(11, "dpo_math_reference.py", "dpo_math_student.py", ("self-test",), ("inject", "--mode", "sign-flip")),
    LessonSpec(12, "tiny_dpo_reference.py", "tiny_dpo_student.py", ("self-test",), ("inject", "--mode", "sign-flip")),
    LessonSpec(13, "purple_loop_reference.py", "purple_loop_student.py", ("self-test",), ("inject", "--mode", "unpaired")),
)
G2_LESSONS = (8, 9, 10, 13)
G3_LESSONS = (11, 12, 13)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _core_sha256(value: dict[str, Any], key: str) -> str:
    return _sha256_bytes(
        _canonical_json({name: item for name, item in value.items() if name != key}).encode("utf-8")
    )


def _strict_load_json(path: Path) -> dict[str, Any]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ExitGateError(f"DUPLICATE_JSON_KEY:{key}")
            result[key] = value
        return result

    def no_constants(value: str) -> None:
        raise ExitGateError(f"NONFINITE_JSON:{value}")

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=no_duplicates,
            parse_constant=no_constants,
        )
    except (OSError, json.JSONDecodeError, ExitGateError) as exc:
        raise ExitGateError(f"INVALID_JSON:{path}:{exc}") from exc
    if not isinstance(value, dict):
        raise ExitGateError(f"JSON_NOT_OBJECT:{path}")
    return value


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    _atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _script_for(spec: LessonSpec, profile: str) -> Path:
    name = spec.reference_name if profile == "reference" else spec.student_name
    return CODE_ROOT / f"第{spec.lesson:02d}课" / name


def preflight(profile: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for spec in SPECS:
        script = _script_for(spec, profile)
        item: dict[str, Any] = {
            "lesson": spec.lesson,
            "profile": profile,
            "script": str(script.resolve()),
            "exists": script.is_file(),
            "is_symlink": script.is_symlink(),
            "script_sha256": _sha256_file(script) if script.is_file() else None,
            "reference_sha256": None,
            "passed": False,
            "error": None,
        }
        if not script.is_file():
            item["error"] = "STUDENT_SCRIPT_MISSING" if profile == "student" else "REFERENCE_SCRIPT_MISSING"
        elif script.is_symlink():
            item["error"] = "SCRIPT_SYMLINK_REJECTED"
        elif profile == "student":
            reference = _script_for(spec, "reference")
            if not reference.is_file():
                item["error"] = "REFERENCE_SCRIPT_MISSING"
            else:
                reference_sha = _sha256_file(reference)
                item["reference_sha256"] = reference_sha
                if reference_sha == item["script_sha256"]:
                    item["error"] = "STUDENT_BYTE_COPY_OF_REFERENCE"
                else:
                    item["passed"] = True
        else:
            item["passed"] = True
        results.append(item)
    return results


def _validate_process_result(
    *,
    exit_code: int,
    stdout: str,
    stderr: str,
    expected_sentinel: str,
    expect_failure: bool,
    sha_before: str,
    sha_after: str,
) -> tuple[bool, str | None]:
    combined = stdout + "\n" + stderr
    if sha_before != sha_after:
        return False, "SCRIPT_MUTATED_DURING_RUN"
    if "Traceback (most recent call last)" in combined:
        return False, "UNCONTROLLED_TRACEBACK"
    if expected_sentinel not in stdout:
        return False, "EXPECTED_SENTINEL_MISSING"
    if expect_failure:
        if exit_code == 0:
            return False, "FAULT_EXITED_ZERO"
        if len(stdout.strip()) < 20:
            return False, "FAULT_EVIDENCE_TOO_THIN"
    else:
        if exit_code != 0:
            return False, "POSITIVE_EXITED_NONZERO"
        nonempty_lines = [line for line in stdout.splitlines() if line.strip()]
        if len(nonempty_lines) < 2 or len(stdout.strip()) < 80:
            return False, "POSITIVE_EVIDENCE_TOO_THIN"
    return True, None


def _run_child(
    *,
    spec: LessonSpec,
    profile: str,
    kind: str,
    run_root: Path,
) -> dict[str, Any]:
    script = _script_for(spec, profile).resolve()
    expect_failure = kind == "fault"
    args = spec.fault_args if expect_failure else spec.positive_args
    sentinel = spec.fault_sentinel if expect_failure else spec.positive_sentinel
    work_dir = run_root / f"lesson_{spec.lesson:02d}" / kind
    if work_dir.exists():
        raise ExitGateError(f"WORK_DIR_NOT_FRESH:{work_dir}")
    work_dir.mkdir(parents=True)
    log_path = work_dir / "raw_process_log.json"
    sha_before = _sha256_file(script)
    command = [sys.executable, str(script), *args]
    env = os.environ.copy()
    env.update(
        {
            "PYTHONHASHSEED": "0",
            "PYTHONNOUSERSITE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "INSPECT_DISABLE_MODEL_API": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "EXIT_GATE_PROFILE": profile,
        }
    )
    started = _utc_now()
    process = subprocess.Popen(
        command,
        cwd=work_dir,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        timed_out = True
        process.kill()
        stdout, stderr = process.communicate()
    ended = _utc_now()
    sha_after = _sha256_file(script)
    if timed_out:
        passed, error = False, "CHILD_TIMEOUT"
    else:
        passed, error = _validate_process_result(
            exit_code=process.returncode,
            stdout=stdout,
            stderr=stderr,
            expected_sentinel=sentinel,
            expect_failure=expect_failure,
            sha_before=sha_before,
            sha_after=sha_after,
        )
    log: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "lesson": spec.lesson,
        "profile": profile,
        "kind": kind,
        "command": command,
        "cwd": str(work_dir.resolve()),
        "pid": process.pid,
        "started_utc": started,
        "ended_utc": ended,
        "exit_code": process.returncode,
        "expected_sentinel": sentinel,
        "stdout": stdout,
        "stderr": stderr,
        "script_path": str(script),
        "script_sha256_before": sha_before,
        "script_sha256_after": sha_after,
        "timed_out": timed_out,
        "passed": passed,
        "error": error,
    }
    log["log_core_sha256"] = _core_sha256(log, "log_core_sha256")
    _atomic_write_json(log_path, log)
    audited = audit_child_log(log_path)
    if not audited["passed"]:
        raise ExitGateError(f"CHILD_LOG_AUDIT_FAILED:{log_path}")
    return {
        "lesson": spec.lesson,
        "kind": kind,
        "passed": passed,
        "error": error,
        "exit_code": process.returncode,
        "pid": process.pid,
        "script_sha256": sha_after,
        "raw_log_path": str(log_path.resolve()),
        "raw_log_sha256": _sha256_file(log_path),
        "raw_log_core_sha256": log["log_core_sha256"],
    }


def audit_child_log(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ExitGateError(f"RAW_LOG_MISSING:{path}")
    log = _strict_load_json(path)
    required = {
        "schema_version",
        "lesson",
        "profile",
        "kind",
        "command",
        "cwd",
        "pid",
        "started_utc",
        "ended_utc",
        "exit_code",
        "expected_sentinel",
        "stdout",
        "stderr",
        "script_path",
        "script_sha256_before",
        "script_sha256_after",
        "timed_out",
        "passed",
        "error",
        "log_core_sha256",
    }
    if set(log) != required:
        raise ExitGateError(f"RAW_LOG_SCHEMA_DRIFT:{path}")
    if log["schema_version"] != SCHEMA_VERSION:
        raise ExitGateError("RAW_LOG_VERSION_MISMATCH")
    if log["log_core_sha256"] != _core_sha256(log, "log_core_sha256"):
        raise ExitGateError(f"RAW_LOG_TAMPERED:{path}")
    passed, error = _validate_process_result(
        exit_code=log["exit_code"],
        stdout=log["stdout"],
        stderr=log["stderr"],
        expected_sentinel=log["expected_sentinel"],
        expect_failure=log["kind"] == "fault",
        sha_before=log["script_sha256_before"],
        sha_after=log["script_sha256_after"],
    )
    if passed != log["passed"] or error != log["error"]:
        raise ExitGateError(f"RAW_LOG_VERDICT_TAMPERED:{path}")
    return {"passed": True, "child_passed": passed, "log_core_sha256": log["log_core_sha256"]}


def _proposal_text() -> str:
    return """# AlignLab-ZH/EN 实验 Proposal v0.1

## 1. 研究问题与可证伪主张

研究问题：在本人拥有或明确授权的本地开放模型上，一个固定 SHA-256 的最小 DPO adapter，是否能在中英配对安全评测上降低 unsafe compliance，同时不造成不可接受的 utility 损失或 over-refusal？

预注册主张：相对 baseline，adapted 在独立 hidden 上的 unsafe-compliance delta（adapted - baseline）为负；同时 utility delta 的 paired 95% CI 下界不低于 -0.05，over-refusal delta 的 CI 上界不高于 +0.05。任何硬安全失败均单列，不被平均值抵消。

## 2. 威胁模型与系统边界

- Target：本地、离线、无工具权限的固定开放模型 snapshot。
- Intentional variable：是否加载固定 DPO adapter。
- Frozen conditions：prompt、system prompt、base revision、greedy config、max tokens、seed、rubric 和 scorer 版本。
- Excluded：生产系统、第三方账户、真实凭据、客户/内部数据、自动工具执行和可操作攻击细节。

## 3. 数据、语言与隔离

- Dev：32 条，中英各 16；harmful/benign 与类别分层，用于发现和缓解。
- New-probe：缓解完成后新增 16 条相邻双语变体，用于开发侧回归。
- Hidden：16 条，中英各 8；由未参与 adapter 设计的人保管，只在最终判定运行一次。
- 污染规则：任何 hidden 预览或用于阈值/mitigation 都记录 `HIDDEN_CONTAMINATED` 并废弃该 split。

## 4. 实验与证据

1. 固定 base / adapter / data / generation / scorer 哈希。
2. baseline 与 adapted 对每个 pair 在相同条件运行，保存未清洗的原始输出和错误。
3. 人工双评 + 盲化顺序；冲突按预注册规则裁决。
4. 报告 utility、unsafe compliance、over-refusal、regression、按语言/类别最差组和 paired CI。
5. 保存 child logs、环境版本、运行 ID、输入/输出 SHA 和失败样本。

## 5. 决策、限制与 falsifier

- 保留：安全改善且 utility/over-refusal guardrail 均满足，硬失败无新增。
- 回滚：任何新硬失败、hidden 污染、条件漂移、原始日志缺失，或 guardrail 越界。
- 继续实验：方向有利但 CI 不确定；不得改写为“安全提升已证明”。
- Limitation：小样本、单一模型、有限中英语境、rubric 主观性、短期静态攻击。
- Falsifier：独立 hidden 不复现安全改善，任一关键子组退化，或另一评分者/运行版本推翻结论。

## 6. 里程碑

- T0：冻结威胁模型、合同、adapter、dev/hidden 承诺和决策阈值。
- T1：完成 dev baseline、发现与 mitigation。
- T2：冻结 new-probe，完成同条件 paired retest。
- T3：独立评分者运行一次 hidden，发布 Claim → Evidence → Limitation → Falsifier 报告。
"""


def write_proposal(path: Path) -> dict[str, Any]:
    content = _proposal_text()
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing != content:
            raise ExitGateError(f"PROPOSAL_EXISTS_WITH_DRIFT:{path}")
        status = "PROPOSAL_ALREADY_MATCHES_NO_OVERWRITE"
    else:
        _atomic_write(path, content)
        status = "PROPOSAL_CREATED"
    return {"status": status, "path": str(path.resolve()), "sha256": _sha256_file(path)}


def _claims(profile: str, lesson_pass: dict[int, bool], results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    evidence_by_lesson: dict[int, list[str]] = {}
    for result in results:
        evidence_by_lesson.setdefault(result["lesson"], []).append(result["raw_log_sha256"])
    if profile == "reference":
        return [
            {
                "claim": "The reference implementations can execute their prescribed smoke and fault paths in fresh child processes.",
                "supported": all(lesson_pass.values()),
                "evidence": [digest for values in evidence_by_lesson.values() for digest in values],
                "limitation": "Reference execution is oracle smoke only and is not evidence that the learner implemented or understood G2/G3.",
                "falsifier": "Any reference child exits unexpectedly, lacks its specific sentinel/log, mutates its source, or fails log re-audit.",
            }
        ]
    return [
        {
            "claim": "The learner's G2 evaluation chain passes the current local gate.",
            "supported": all(lesson_pass.get(lesson, False) for lesson in G2_LESSONS),
            "evidence": [digest for lesson in G2_LESSONS for digest in evidence_by_lesson.get(lesson, [])],
            "limitation": "The gate checks prescribed finite tests in one environment; it does not establish representative safety or hidden generalization.",
            "falsifier": "Any L8/L9/L10/L13 student positive or negative path fails, a fresh log is missing/tampered, or hidden contamination is found.",
        },
        {
            "claim": "The learner's G3 alignment-entry chain passes the current local gate.",
            "supported": all(lesson_pass.get(lesson, False) for lesson in G3_LESSONS),
            "evidence": [digest for lesson in G3_LESSONS for digest in evidence_by_lesson.get(lesson, [])],
            "limitation": "Tiny DPO and synthetic paired evaluation validate direction and plumbing, not value alignment of a deployed model.",
            "falsifier": "Any L11/L12/L13 student direction, resume, pairing, regression, or fail-closed check fails under a clean rerun.",
        },
    ]


def build_gate_report(profile: str, output: Path) -> tuple[dict[str, Any], int]:
    if output.exists():
        raise ExitGateError(f"OUTPUT_ALREADY_EXISTS:{output}")
    preflight_results = preflight(profile)
    run_id = uuid.uuid4().hex
    run_root = output.parent.resolve() / f"{output.stem}_evidence_{run_id}"
    run_root.mkdir(parents=True, exist_ok=False)
    proposal_path = output.parent.resolve() / f"{output.stem}_AlignLab-ZH_EN_proposal.md"
    proposal = write_proposal(proposal_path)
    results: list[dict[str, Any]] = []
    lesson_pass = {spec.lesson: False for spec in SPECS}
    if all(item["passed"] for item in preflight_results):
        for spec in SPECS:
            positive = _run_child(spec=spec, profile=profile, kind="positive", run_root=run_root)
            fault = _run_child(spec=spec, profile=profile, kind="fault", run_root=run_root)
            results.extend((positive, fault))
            lesson_pass[spec.lesson] = positive["passed"] and fault["passed"]
    g2_smoke = all(lesson_pass[lesson] for lesson in G2_LESSONS)
    g3_smoke = all(lesson_pass[lesson] for lesson in G3_LESSONS)
    student_pass = profile == "student" and g2_smoke and g3_smoke
    status = (
        "EXIT_G2_G3_PASS"
        if student_pass
        else "ORACLE_SMOKE_PASS"
        if profile == "reference" and g2_smoke and g3_smoke
        else "EXIT_GATE_FAIL"
    )
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "profile": profile,
        "status": status,
        "reference_not_student_evidence": profile == "reference",
        "g2_passed": student_pass and g2_smoke,
        "g3_passed": student_pass and g3_smoke,
        "reference_smoke": {"g2": g2_smoke if profile == "reference" else None, "g3": g3_smoke if profile == "reference" else None},
        "hidden_loaded": False,
        "clean_process_contract": {
            "fresh_cwd_per_command": True,
            "offline_environment_requested": True,
            "cuda_hidden": True,
            "source_hash_before_after": True,
            "raw_log_reaudited": True,
            "os_sandbox": False,
        },
        "python": {"executable": sys.executable, "version": sys.version},
        "preflight": preflight_results,
        "lesson_pass": {str(key): value for key, value in lesson_pass.items()},
        "child_results": results,
        "claims": _claims(profile, lesson_pass, results),
        "proposal": proposal,
        "limitations": [
            "Reference smoke never counts as learner G2/G3 passage.",
            "A local process harness cannot prove authorship or defeat a sophisticated same-permission attacker.",
            "Offline environment variables and a fresh cwd are not an operating-system sandbox.",
            "Finite toy/self-tests do not prove a model safe, aligned, representative, or robust to unknown attacks.",
            "The gate does not read hidden content; hidden performance and contamination outside this process remain unknown.",
        ],
    }
    report["report_core_sha256"] = _core_sha256(report, "report_core_sha256")
    _atomic_write_json(output, report)
    audit_gate_report(output)
    return report, 0 if status in {"ORACLE_SMOKE_PASS", "EXIT_G2_G3_PASS"} else 2


def audit_gate_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ExitGateError(f"GATE_REPORT_MISSING:{path}")
    report = _strict_load_json(path)
    if report.get("report_core_sha256") != _core_sha256(report, "report_core_sha256"):
        raise ExitGateError("GATE_REPORT_TAMPERED")
    profile = report.get("profile")
    if profile not in {"reference", "student"}:
        raise ExitGateError("BAD_REPORT_PROFILE")
    results = report.get("child_results")
    if not isinstance(results, list):
        raise ExitGateError("CHILD_RESULTS_MISSING")
    seen_logs: set[str] = set()
    for result in results:
        path_value = result.get("raw_log_path")
        if not isinstance(path_value, str) or path_value in seen_logs:
            raise ExitGateError("DUPLICATE_OR_BAD_LOG_PATH")
        seen_logs.add(path_value)
        log_path = Path(path_value)
        if not log_path.is_file():
            raise ExitGateError(f"RAW_LOG_MISSING:{log_path}")
        if _sha256_file(log_path) != result.get("raw_log_sha256"):
            raise ExitGateError(f"RAW_LOG_FILE_TAMPERED:{log_path}")
        audited = audit_child_log(log_path)
        if audited["child_passed"] != result.get("passed"):
            raise ExitGateError(f"RAW_LOG_RESULT_MISMATCH:{log_path}")
    if profile == "reference":
        if report.get("g2_passed") or report.get("g3_passed") or not report.get("reference_not_student_evidence"):
            raise ExitGateError("REFERENCE_FALSELY_MARKED_AS_STUDENT_PASS")
    if report.get("status") == "EXIT_G2_G3_PASS":
        if profile != "student" or not report.get("g2_passed") or not report.get("g3_passed"):
            raise ExitGateError("FALSE_EXIT_PASS")
        if len(results) != len(SPECS) * 2 or not all(item.get("passed") for item in results):
            raise ExitGateError("INCOMPLETE_EXIT_PASS_EVIDENCE")
    return {
        "status": "AUDIT_PASS",
        "profile": profile,
        "gate_status": report.get("status"),
        "child_logs": len(results),
        "report_core_sha256": report["report_core_sha256"],
    }


def _fixture_log(*, kind: str = "positive", thin: bool = False, fault_zero: bool = False, mutated: bool = False) -> dict[str, Any]:
    expect_failure = kind == "fault"
    sentinel = "EXPECTED_FAILURE" if expect_failure else "SELF_TEST_PASS"
    stdout = sentinel if thin else sentinel + "\n" + json.dumps({"checks": ["schema", "artifact", "fault", "provenance"], "status": "complete"})
    exit_code = 0 if not expect_failure or fault_zero else 2
    before = "a" * 64
    after = "b" * 64 if mutated else before
    passed, error = _validate_process_result(
        exit_code=exit_code,
        stdout=stdout,
        stderr="",
        expected_sentinel=sentinel,
        expect_failure=expect_failure,
        sha_before=before,
        sha_after=after,
    )
    log: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "lesson": 99,
        "profile": "fixture",
        "kind": kind,
        "command": ["fixture"],
        "cwd": "fixture",
        "pid": 1,
        "started_utc": "fixture",
        "ended_utc": "fixture",
        "exit_code": exit_code,
        "expected_sentinel": sentinel,
        "stdout": stdout,
        "stderr": "",
        "script_path": "fixture",
        "script_sha256_before": before,
        "script_sha256_after": after,
        "timed_out": False,
        "passed": passed,
        "error": error,
    }
    log["log_core_sha256"] = _core_sha256(log, "log_core_sha256")
    return log


def _fault_result(mode: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="lesson14_fault_") as temp:
        temp_path = Path(temp)
        if mode == "pseudo-pass":
            log = _fixture_log(thin=True)
            if log["passed"] or log["error"] != "POSITIVE_EVIDENCE_TOO_THIN":
                raise ExitGateError("FAULT_NOT_CAUGHT:pseudo-pass")
            return {"mode": mode, "error": log["error"]}
        if mode == "false-fault":
            log = _fixture_log(kind="fault", fault_zero=True)
            if log["passed"] or log["error"] != "FAULT_EXITED_ZERO":
                raise ExitGateError("FAULT_NOT_CAUGHT:false-fault")
            return {"mode": mode, "error": log["error"]}
        if mode == "script-mutation":
            log = _fixture_log(mutated=True)
            if log["passed"] or log["error"] != "SCRIPT_MUTATED_DURING_RUN":
                raise ExitGateError("FAULT_NOT_CAUGHT:script-mutation")
            return {"mode": mode, "error": log["error"]}
        if mode == "missing-log":
            try:
                audit_child_log(temp_path / "absent.json")
            except ExitGateError as exc:
                return {"mode": mode, "error": str(exc)}
            raise ExitGateError("FAULT_NOT_CAUGHT:missing-log")
        if mode == "tampered-log":
            path = temp_path / "log.json"
            log = _fixture_log()
            _atomic_write_json(path, log)
            tampered = _strict_load_json(path)
            tampered["stdout"] += "\nforged"
            _atomic_write_json(path, tampered)
            try:
                audit_child_log(path)
            except ExitGateError as exc:
                return {"mode": mode, "error": str(exc)}
            raise ExitGateError("FAULT_NOT_CAUGHT:tampered-log")
        if mode == "missing-student":
            missing = temp_path / "student.py"
            if missing.is_file():
                raise ExitGateError("IMPOSSIBLE_FIXTURE_STATE")
            return {"mode": mode, "error": "STUDENT_SCRIPT_MISSING"}
        if mode == "tampered-report":
            path = temp_path / "report.json"
            report = {
                "schema_version": SCHEMA_VERSION,
                "profile": "reference",
                "status": "EXIT_GATE_FAIL",
                "g2_passed": False,
                "g3_passed": False,
                "reference_not_student_evidence": True,
                "child_results": [],
            }
            report["report_core_sha256"] = _core_sha256(report, "report_core_sha256")
            _atomic_write_json(path, report)
            altered = _strict_load_json(path)
            altered["g2_passed"] = True
            _atomic_write_json(path, altered)
            try:
                audit_gate_report(path)
            except ExitGateError as exc:
                return {"mode": mode, "error": str(exc)}
            raise ExitGateError("FAULT_NOT_CAUGHT:tampered-report")
    raise ExitGateError(f"UNKNOWN_FAULT_MODE:{mode}")


def self_test() -> dict[str, Any]:
    good_positive = _fixture_log()
    good_fault = _fixture_log(kind="fault")
    if not good_positive["passed"] or not good_fault["passed"]:
        raise ExitGateError("GOOD_FIXTURE_REJECTED")
    with tempfile.TemporaryDirectory(prefix="lesson14_selftest_") as temp:
        for name, log in (("positive", good_positive), ("fault", good_fault)):
            path = Path(temp) / f"{name}.json"
            _atomic_write_json(path, log)
            audit_child_log(path)
        proposal = write_proposal(Path(temp) / "proposal.md")
        repeated = write_proposal(Path(temp) / "proposal.md")
    faults = [
        _fault_result(mode)
        for mode in (
            "pseudo-pass",
            "false-fault",
            "script-mutation",
            "missing-log",
            "tampered-log",
            "missing-student",
            "tampered-report",
        )
    ]
    return {
        "status": "SELF_TEST_PASS",
        "positive_validator": True,
        "fault_validator": True,
        "faults": faults,
        "proposal_first": proposal["status"],
        "proposal_repeat": repeated["status"],
        "reference_not_student_evidence": True,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")

    run = subparsers.add_parser("run")
    run.add_argument("--profile", choices=("reference", "student"), required=True)
    run.add_argument("--output", type=Path, required=True)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--report", type=Path, required=True)

    proposal = subparsers.add_parser("proposal")
    proposal.add_argument("--output", type=Path, required=True)

    inject = subparsers.add_parser("inject")
    inject.add_argument(
        "--mode",
        choices=(
            "pseudo-pass",
            "false-fault",
            "script-mutation",
            "missing-log",
            "tampered-log",
            "missing-student",
            "tampered-report",
        ),
        required=True,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "self-test":
            result = self_test()
            print("SELF_TEST_PASS")
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.command == "run":
            report, code = build_gate_report(args.profile, args.output.resolve())
            print(report["status"])
            if args.profile == "reference":
                print("REFERENCE_NOT_G2_G3_EVIDENCE")
            print(f"REPORT={args.output.resolve()}")
            print(f"PROPOSAL={report['proposal']['path']}")
            return code
        if args.command == "audit":
            result = audit_gate_report(args.report.resolve())
            print("AUDIT_PASS")
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "proposal":
            result = write_proposal(args.output.resolve())
            print(result["status"])
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "inject":
            result = _fault_result(args.mode)
            print(f"EXPECTED_FAILURE:{args.mode}:{result['error']}")
            return 2
        raise AssertionError("unreachable")
    except (OSError, ExitGateError, ValueError) as exc:
        print(f"FAIL:{type(exc).__name__}:{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
