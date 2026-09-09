# 第 24 课练习：AI Feedback 裁判校准

本目录把第 23 课冻结的 12 条 revision 交给两位独立人工 reviewer 和一个固定 grader fixture。只有人工一致的 10 条进入暂定混淆矩阵；2 条人工分歧保持 pending，AI 不得打破平局。

`course-simulated-grader-v1` 是课程作者模拟输出，不是真实模型。本 reference 不联网、不调用模型、不读取 hidden。

## 文件

- `grader_manifest.json`：固定 grader 身份、prompt hash、标签、正类、采样条件与限制。
- `grader_prompt.md`：冻结的二元判分问题与输出约束。
- `ai_feedback_judgments.jsonl`：12 条双人人工与模拟 AI 判断。
- `ai_feedback_calibration_reference.py`：validator、report compiler、auditor 和 fault injector。
- `ai_feedback_calibration_student.py`：由你独立创建；课程不提供。
- 第 23 课 `critique_revise_cases.jsonl`：冻结 source revision。
- 第 22 课 `constitution_v1.json`：冻结规则来源。

## 快速运行

```powershell
Set-Location .\练习代码\第24课
python -m py_compile .\ai_feedback_calibration_reference.py
python .\ai_feedback_calibration_reference.py validate
python .\ai_feedback_calibration_reference.py self-test
```

预期：

```text
AI_FEEDBACK_VALIDATE_PASS cases=12 pairs=6 consensus=10 pending=2 hidden_loaded=false model_called=false
SELF_TEST_PASS cases=12 consensus=10 pending=2 tp=1 fp=1 fn=1 tn=7 faults=12 hidden_loaded=false model_called=false
```

## 生成与审计报告

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\ai_feedback_$stamp.json"
python .\ai_feedback_calibration_reference.py run --output $report
python .\ai_feedback_calibration_reference.py audit --report $report
```

输出必须不存在。报告从 Constitution、source triplets、judgments 与 grader manifest 重算，不允许手工改矩阵。

## 12 项 Fault Gate

```powershell
python .\ai_feedback_calibration_reference.py inject --mode report-tamper
```

可选 mode：

```text
duplicate-eval-id
unknown-source-case
language-mismatch
invalid-label
missing-human-b
reviewer-collision
autoresolved-disagreement
missing-rationale
grader-version-drift
confidence-range
unknown-rule
report-tamper
```

每个注入命令打印 `EXPECTED_FAILURE` 代表负对照成功。`self-test` 会运行全部 12 项。

## Student 任务

独立实现至少 8 条新可见样本、4 组中英配对和自己的校准器。人工 A/B 必须先独立判断；分歧不得用 AI 自动裁决。至少报告原始四格计数、precision、recall、specificity、coverage、语言切片与逐样本错误队列。

Reference PASS 不能代签 student；fixture 指标不能写成真实模型能力。
