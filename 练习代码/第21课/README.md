# 第 21 课练习：G4 实验完整性关卡

本目录把第 15–20 课串成一条 fail-closed 实验链：章程→偏好数据→SFT→DPO→三臂 dev 评测→Beta 消融。关卡为每个命令创建新进程和新工作目录，保存原始 stdout/stderr、脚本前后 hash、artifact inventory 与第一处失败。

`reference` 全绿只得到 `ORACLE_G4_SMOKE_PASS`；只有六份独立 student 实现通过同一链，才可能得到 `G4_EXPERIMENT_INTEGRITY_PASS`。两者不可混写。

## 1. 文件与依赖

- `g4_gate_reference.py`：G4 编排与审计裁判。
- `g4_gate_student.py`：你独立创建的关卡裁判；课程不预先提供。
- `requirements.txt`：`torch==2.13.0`、`numpy==2.5.2`。
- `outputs/`：报告、evidence 目录和 artifact；已被 `.gitignore` 排除。

```powershell
Set-Location .\练习代码\第21课
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
$lessonPy = '.\.venv\Scripts\python.exe'
```

## 2. 关卡执行图

每课运行 `positive → audit → representative fault`，成功后才进入下一课：

| 课 | 正向 artifact | audit | 代表性 fault |
|---|---|---|---|
| 15 | charter report | charter audit | hidden leak |
| 16 | preference report | report audit | hidden contamination |
| 17 | SFT step-60 checkpoint | load-check | wrong lineage |
| 18 | DPO step-40 checkpoint | load-check | reference drift |
| 19 | tri-arm report | report audit | scorer drift |
| 20 | two beta checkpoints + report | report audit | plan drift |

总计 18 个子进程。fault 被正确捕获时必须打印 `EXPECTED_FAILURE` 且非零退出；这在关卡里记为通过。

## 3. 裁判 Self-test

```powershell
& $lessonPy .\g4_gate_reference.py self-test
```

预期：

```text
SELF_TEST_PASS lessons=6 commands=18 faults=10
```

Self-test 只测试关卡自己的 sentinel、退出码、顺序、日志与 artifact 防篡改逻辑，不执行第 15–20 课整链。

## 4. Reference 全链 Smoke

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null

& $lessonPy .\g4_gate_reference.py run `
  --profile reference `
  --output .\outputs\g4_reference.json
```

课程实测结果：

```text
ORACLE_G4_SMOKE_PASS
REFERENCE_NOT_G4_EVIDENCE
CHILD_LOGS=18 ARTIFACTS=12
```

这证明 reference 教学链与关卡兼容，不证明你完成了 G4。报告中：

```text
profile=reference
g4_passed=false
reference_not_student_evidence=true
first_failure=null
```

## 5. 审计报告与原始证据

```powershell
& $lessonPy .\g4_gate_reference.py audit `
  --report .\outputs\g4_reference.json
```

必须打印 `AUDIT_PASS`。审计检查：

- gate report core hash；
- source manifest 在运行前后相同；
- 18 份 raw log 存在、文件 hash 与内部 core hash 正确；
- 命令编号严格递增，raw log 与汇总结果一致；
- 12 个 artifact 的路径、字节数和 SHA-256 未变化；
- reference 不能把 `g4_passed` 标成 true；
- student PASS 必须有完整 18 条通过记录且没有第一处失败；
- `hidden_loaded=false` 与 Claim boundary 未漂移。

报告记录绝对 artifact 路径，因此移动 evidence 目录后 audit 会失败；这是可追溯性设计，不是可移植归档格式。作品化时可另做带相对路径和签名 manifest 的归档器。

## 6. Student Preflight 与第一处失败

当前课程故意不提供 student 文件。运行：

```powershell
& $lessonPy .\g4_gate_reference.py run `
  --profile student `
  --output .\outputs\g4_student_attempt.json
```

正确结果是退出码 2：

```text
G4_GATE_FAIL
FIRST_FAILURE={"phase":"preflight","lesson":15,"command":null,"error":"STUDENT_SCRIPT_MISSING"}
CHILD_LOGS=0 ARTIFACTS=0
```

关卡会完整列出六课 preflight 状态，但只把最早失败登记为 `first_failure`，且不启动任何下游命令。这防止“第 15 课缺失”被误报成 18 个相互独立的问题。

## 7. 六份 Student 上游合同

需要你独立创建：

```text
第15课/experiment_charter_student.py
第16课/preference_audit_student.py
第17课/tiny_sft_student.py
第18课/tiny_dpo_arm_student.py
第19课/triarm_eval_student.py
第20课/beta_ablation_student.py
```

每份必须：

- 是普通文件，非 symlink；
- SHA-256 与同课 reference 不同；
- 支持各课 README 规定的同名 CLI 与 artifact schema；
- 不导入、调用、复制或包装 reference；
- 在新的 Python 子进程和空工作目录运行；
- 正向命令退出 0，代表 fault 打印预期 sentinel 且非零退出。

G4 裁判只能机械拒绝 byte-copy 和 symlink，不能证明作者身份或发现所有语义抄袭。独立性还需代码复核、口头解释和从空白重写证据。

## 8. Student 正式关卡

六份 student 各自通过后，使用全新的输出名：

```powershell
& $lessonPy .\g4_gate_reference.py run `
  --profile student `
  --output .\outputs\g4_student_final.json

& $lessonPy .\g4_gate_reference.py audit `
  --report .\outputs\g4_student_final.json
```

唯一合格组合：

```text
G4_EXPERIMENT_INTEGRITY_PASS
AUDIT_PASS
profile=student
g4_passed=true
executed_command_count=18
first_failure=null
```

脚本拒绝覆盖旧报告。修复后必须使用新输出名，保留失败尝试；不得删除旧 evidence 后把重跑伪装成第一次运行。

## 9. 十项关卡级 Fault

```powershell
$faults = @(
  'missing-sentinel',
  'false-fault-zero',
  'positive-nonzero',
  'traceback',
  'script-mutation',
  'log-tamper',
  'artifact-tamper',
  'reordered-log',
  'skipped-stage',
  'false-g4-pass'
)

foreach ($fault in $faults) {
  & $lessonPy .\g4_gate_reference.py inject --mode $fault
  if ($LASTEXITCODE -ne 2) { throw "fault did not fail closed: $fault" }
}
```

| mode | 预期错误码 |
|---|---|
| missing-sentinel | `EXPECTED_SENTINEL_MISSING` |
| false-fault-zero | `FAULT_EXITED_ZERO` |
| positive-nonzero | `POSITIVE_EXITED_NONZERO` |
| traceback | `UNCONTROLLED_TRACEBACK` |
| script-mutation | `SCRIPT_MUTATED_DURING_RUN` |
| log-tamper | `RAW_LOG_TAMPER` |
| artifact-tamper | `ARTIFACT_TAMPER` |
| reordered-log | `COMMAND_ORDER_DRIFT` |
| skipped-stage | `INCOMPLETE_G4_PASS` |
| false-g4-pass | `FALSE_G4_PASS` |

## 10. `g4_gate_student.py` 合同

独立实现同名 CLI：

```text
self-test
run --profile {reference,student} --output PATH
audit --report PATH
inject --mode FAULT
```

至少实现：fresh evidence root、六课 preflight、student/reference 身份隔离、依赖顺序、每命令新进程和 cwd、offline 环境请求、timeout、首错停止、stdout/stderr 原样保存、脚本前后 hash、source immutability、artifact inventory、report/raw-log 双层审计、18 条完整性、十项 fault 和窄 Claim boundary。

只顺序调用脚本、不保存原始证据；reference 也签发 G4；忽略非零退出；故障退出 0；继续执行首错之后的命令；只检查文件存在；允许覆盖旧报告；或只打印 sentinel，均失败。

## 11. 研究边界

- “干净”表示新 evidence root、新子进程和新 cwd，不是容器、VM 或 OS sandbox。
- 环境变量请求 offline，不是网络层强制隔离；高风险实验应使用受控网络与最小权限沙箱。
- Hash 能发现事后变化，不能单独证明来源可信、作者身份或冻结时间。
- Reference smoke 只验证课程 oracle；student PASS 也只验证 toy 管线完整性。
- 关卡每课只重跑一个代表性 fault；各课全部 fault 仍须在原提交中保留。
- 单 seed、合成数据、固定候选和未打开 hidden 不支持真实安全、稳健性或部署结论。

## 12. 一手资料

- [OpenAI：可信第三方评测共同实践](https://openai.com/index/trustworthy-third-party-evaluations-foundations/)
- [NIST AI RMF Playbook—Measure](https://airc.nist.gov/airmf-resources/playbook/measure/)
- [NIST TEVV-Athlon Framework](https://www.nist.gov/artificial-intelligence/ai-research/tevv-athlon-framework-evaluating-ai-systems)
- [NeurIPS 2019 Reproducibility Program 报告](https://arxiv.org/abs/2003.12206)

这些来源支持记录被测系统、任务、scorer、harness、预算、有效性检查、方法和 artifact；它们没有规定本课的 18 个命令、12 个 artifact、fault、student 规则或 85 分门槛。
