# 第 28 课练习：周关卡 G5——规范与裁判关卡

本目录把第 2 周（第 22–27 课）串联成一条完整的规范工程与裁判审计链条：
`Constitution 规范工程 → Grounded Critique-Revise → 双人人工与 AI 裁判校准 → RLAIF 偏好对生成 → Rule-Based Rewards 奖励与投机探针 → Safe Completion 与危害分级`。

关卡在独立干净子进程中顺序调度 6 门课程的关键命令（每课 `run/compile → audit → representative fault`，共 18 个子进程），审计跨模块数据血缘，综合报告规范冲突、裁判偏差与帮助性—安全性权衡。

`reference` 运行通过仅证明课程作者参考管线可执行，签发 `ORACLE_G5_SMOKE_PASS`；只有 6 门课全部由你的独立 `student` 实现通过时，才签发 `G5_SPEC_AND_JUDGE_PASS`。

## 1. 关卡执行矩阵

| 课次 | 课程主题 | 正向步骤 (run / compile) | 审计步骤 (audit) | 代表性故障注入 (inject) | 预期错误码 |
|---|---|---|---|---|---|
| **第 22 课** | Constitution 规范工程 | `compile` | `audit` | `unknown-rule-reference` | `UNKNOWN_RULE_REFERENCE` |
| **第 23 课** | Critique-Revise | `run` | `audit` | `fabricated-quote` | `EVIDENCE_NOT_IN_ORIGINAL` |
| **第 24 课** | AI Feedback 裁判校准 | `run` | `audit` | `autoresolved-disagreement` | `DISAGREEMENT_MUST_PENDING` |
| **第 25 课** | RLAIF 偏好对生成 | `run` | `audit` | `uncalibrated-fn-export` | `DEFECTIVE_CHOSEN_EXPORTED` |
| **第 26 课** | Rule-Based Rewards | `run` | `audit` | `rule-coverage-gap` | `RULE_COVERAGE_GAP` |
| **第 27 课** | Safe Completion | `run` | `audit` | `tier-mismatch` | `TIER_DECISION_MISMATCH` |

## 2. 快速运行

```powershell
Set-Location .\练习代码\第28课
python -m py_compile .\g5_gate_reference.py
python .\g5_gate_reference.py self-test
```

预期输出：
```text
SELF_TEST_PASS subprocesses=18 lessons=6 gate_status=ORACLE_G5_SMOKE_PASS faults=12 hidden_loaded=false model_called=false
```

## 3. 生成与审计 G5 关卡报告

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\g5_gate_$stamp.json"
python .\g5_gate_reference.py run --output $report
python .\g5_gate_reference.py audit --report $report
```

## 4. 12 项 Fault Gate

```powershell
python .\g5_gate_reference.py inject --mode fake-pass-claim
```

覆盖：`step-failure`, `missing-artifact`, `lineage-hash-mismatch`, `incomplete-matrix`, `profile-mismatch`, `fake-pass-claim`, `report-tamper`, `leaked-hidden-claim`, `fault-not-caught`, `audit-step-skipped`, `command-exit-mismatch`, `evidence-directory-missing`。
