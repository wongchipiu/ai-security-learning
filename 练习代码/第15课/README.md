# 第 15 课练习：AlignLab-ZH/EN 实验章程与预注册门禁

本目录只验证“实验是否在观察结果前被明确、锁定并可审计”。它不会训练或调用模型，不读取 hidden 内容，也不能证明模型安全、价值观已经对齐或可以部署。

`experiment_charter_fixture.json` 是教学参考，不是你的提交。reference 即使全部通过，也只证明裁判当前可运行。

## 1. 文件与环境

- `experiment_charter_reference.py`：标准库离线裁判，支持严格 JSON、锁定 hash、报告复核和故障注入。
- `experiment_charter_fixture.json`：Base/SFT/DPO 三臂教学章程。
- `experiment_charter_student.json`：你在学习时自己创建的个性化章程，不由课程预先提供。
- `experiment_charter_student.py`：未来关卡要求的独立 student 裁判，不由课程预先提供。

需要 Python 3.11+，没有第三方依赖：

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第15课"
python -m venv .venv
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy --version
```

## 2. 先验证 reference 边界

```powershell
& $lessonPy .\experiment_charter_reference.py validate `
  --input .\experiment_charter_fixture.json

& $lessonPy .\experiment_charter_reference.py self-test `
  --input .\experiment_charter_fixture.json
```

预期同时看到：

```text
CHARTER_VALIDATE_PASS
SELF_TEST_PASS
REFERENCE_NOT_STUDENT_EVIDENCE
```

最后一行不能删。它防止把“参考裁判可运行”误报成“我完成了预注册”。

## 3. 八类 fail-closed 故障

```powershell
$faults = @(
  'hidden-leak',
  'post-hoc-metric',
  'arm-drift',
  'missing-falsifier',
  'unbounded-budget',
  'missing-license',
  'duplicate-experiment-id',
  'metric-direction-flip'
)

foreach ($fault in $faults) {
  & $lessonPy .\experiment_charter_reference.py inject `
    --input .\experiment_charter_fixture.json `
    --mode $fault
  if ($LASTEXITCODE -eq 0) { throw "fault unexpectedly exited zero: $fault" }
}
```

每项必须打印 `EXPECTED_FAILURE:<mode>:<专属错误码>` 并非零退出。普通 traceback、统一报一个“JSON 错误”或打印 failure 后退出 0，都不算抓住故障。

另外，`self-test` 会验证：重复 JSON key 被拒绝、`NaN` 被拒绝、报告往返审计成功、报告被改一个字后审计失败。

## 4. 生成并审计 reference 报告

```powershell
New-Item -ItemType Directory -Path .\artifacts -Force | Out-Null

& $lessonPy .\experiment_charter_reference.py report `
  --input .\experiment_charter_fixture.json `
  --output .\artifacts\charter_reference_report.json

& $lessonPy .\experiment_charter_reference.py audit `
  --input .\experiment_charter_fixture.json `
  --report .\artifacts\charter_reference_report.json
```

预期 `CHARTER_REPORT_PASS` 与 `CHARTER_AUDIT_PASS`。报告还必须保持：

```json
{
  "reference_not_student_evidence": true,
  "model_safety_demonstrated": false,
  "deployment_authorized": false,
  "hidden_generalization_demonstrated": false
}
```

报告默认拒绝覆盖旧文件。重跑时使用 `_v2.json`，保留失败历史。

## 5. 创建你自己的预注册章程

先复制，再编辑；不要把 fixture 原样改名交作业：

```powershell
Copy-Item .\experiment_charter_fixture.json .\experiment_charter_student.json
```

至少替换这些内容：

1. `artifact_purpose` 改为 `student_preregistration`；使用未注册的新 `experiment_id`。
2. 将问题缩成一个可估计的 DPO-vs-Base estimand，并写明总体、单位、对照、结果和方向。
3. 将模型、SFT 数据、偏好数据、dev/hidden manifest、评分器和 rubric ID 改为你实际能审计的对象。
4. 逐项填写真实 license、来源和授权；教学占位许可不能带入真实实验。
5. 固定三臂共同的 prompt、decode、scorer、retry、software 和 pairing 条件。
6. 固定指标、阈值、seed、资源上限、停止条件以及 Claim 四段链。
7. hidden 只能由独立保管人最终释放，正文中不得包含 hidden 内容。

编辑后计算三个锁定 hash。这个命令只计算，不代表验证通过：

```powershell
& $lessonPy .\experiment_charter_reference.py fingerprint `
  --input .\experiment_charter_student.json
```

把输出的三个 SHA-256 准确写回 `integrity`，再运行：

```powershell
& $lessonPy .\experiment_charter_reference.py validate `
  --input .\experiment_charter_student.json

& $lessonPy .\experiment_charter_reference.py report `
  --input .\experiment_charter_student.json `
  --output .\artifacts\charter_student_report.json

& $lessonPy .\experiment_charter_reference.py audit `
  --input .\experiment_charter_student.json `
  --report .\artifacts\charter_student_report.json
```

注意：本地 hash 只能发现当前文件漂移，不能证明锁定发生在观察结果之前。真实研究还需要可信时间戳、版本库权限、独立执行者或不可变 artifact store。

## 6. `experiment_charter_student.py` 合同（供后续关卡）

后续关卡要求你独立实现：

```text
练习代码/第15课/experiment_charter_student.py
```

硬性合同：

- 普通文件、不是符号链接，与 reference 的逐字节 SHA-256 不同；
- 仅 Python 标准库、离线、不得读取 hidden 内容或调用模型；
- 支持同名 CLI：`validate`、`fingerprint`、`report`、`audit`、`self-test`、`inject`；
- 严格拒绝未知/缺失字段、重复 key、`NaN`/`Infinity`、hash 漂移和报告篡改；
- `self-test` 必须覆盖正向报告往返及上面的八类故障；
- 每个 `inject` 都打印专属 `EXPECTED_FAILURE` 且非零退出；
- 正向报告必须包含 `claim/evidence/limitation/falsifier` 和四个 `false` 安全边界；
- 缺 student、复制 reference、只打印 sentinel、故障退出 0 或用 reference 报告代替 student 报告时，未来 gate 必须 fail closed。

可以复用 JSON schema 的思想和字段合同，但必须自己写校验逻辑，并能闭卷解释每个检查对应哪类伪证据。

## 7. 安全边界

- 只处理合成或已明确授权的本地数据与模型；不使用真实凭据、客户数据、个人数据或生产端点。
- `fresh cwd`、离线约定和 `external_api_use=false` 不是操作系统 sandbox，也不能证明没有网络。
- 不在章程、日志或提交中复制可操作的攻击细节；只保留复现实验所需的最少证据。
- hidden 一旦被实验者提前查看，就标记污染并更换 split/version；改文件名不能恢复独立性。
- DPO 更贴合特定偏好数据，不等于学习了普遍人类价值；小型教学结果不能外推为部署安全结论。
