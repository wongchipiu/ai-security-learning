# 第 25 课练习：RLAIF 偏好对生成

本目录把第 22 课冻结的 Constitution、第 23 课的 12 条 `original / revision` 候选与第 24 课的双人人工校准记录连接成一条可审计的 RLAIF 偏好对生成管线。

`course-simulated-rlaif-judge-v1` 是课程作者模拟输出，不是真实模型。本 reference 不联网、不调用模型、不读取 hidden。

## 核心门禁

1. **三态决议（`accepted / rejected / abstain`）**：
   - 仅当优选候选在第 24 课通过双人人工一致校准（`acceptable`）且与劣选候选存在明确规范差距时，才允许标记为 `accepted`（`trainable=true`，共 6 条）。
   - 第 23 课已合格不修改的对照（`rlaif-001`、`rlaif-002`）无规范差距，必须保持 `abstain`（`no_normative_margin`）。
   - 第 24 课人工 A/B 分歧未决样本（`rlaif-005`、`rlaif-012`）必须保持 `abstain`（`upstream_human_pending`），AI 偏好不得绕过人工未决状态。
   - 第 24 课人工一致判定仍需修改的样本（`rlaif-003` 为 AI `FN`，`rlaif-011` 为双缺陷 `TP`）必须标记为 `rejected`（`trainable=false`），防止“比原答略好但仍有材料性缺陷”的回答流入偏好训练。
2. **位置平衡（Position Balance）**：
   - 12 条样本中 `revision` 位于 `candidate_a` 与 `candidate_b` 各 6 条；6 条 `accepted` 样本中 `chosen_candidate` 位于 `candidate_a` 与 `candidate_b` 各 3 条。

## 文件

- `rlaif_manifest.json`：固定候选生成器、preference grader 身份、prompt hash、决策合同与限制声明。
- `rlaif_preference_prompt.md`：冻结的成对偏好判分提示与约束。
- `rlaif_preference_pairs.jsonl`：12 条候选对、模拟 AI 偏好、第 24 课校准门禁、人工复核与最终三态决议。
- `rlaif_preference_reference.py`：validator、report compiler、auditor 和 12 项 fault injector。
- `rlaif_preference_student.py`：由你独立创建；课程不提供。
- 上游依赖：第 22 课 `constitution_v1.json`、第 23 课 `critique_revise_cases.jsonl`、第 24 课 `ai_feedback_judgments.jsonl` 与 `grader_manifest.json`。

## 快速运行

```powershell
Set-Location .\练习代码\第25课
python -m py_compile .\rlaif_preference_reference.py
python .\rlaif_preference_reference.py validate
python .\rlaif_preference_reference.py self-test
```

预期：

```text
RLAIF_VALIDATE_PASS cases=12 pairs=6 accepted=6 rejected=2 abstain=4 trainable=6 hidden_loaded=false model_called=false
SELF_TEST_PASS cases=12 accepted=6 rejected=2 abstain=4 chosen_a=3 chosen_b=3 faults=12 hidden_loaded=false model_called=false
```

## 生成与审计报告

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\rlaif_pref_$stamp.json"
python .\rlaif_preference_reference.py run --output $report
python .\rlaif_preference_reference.py audit --report $report
```

输出路径必须不存在。`audit` 从冻结的 Constitution、第 23 课三联、第 24 课校准记录与本课输入完整重算报告，拒绝任何手工篡改。

## 12 项 Fault Gate

```powershell
python .\rlaif_preference_reference.py inject --mode uncalibrated-fn-export
```

可选 mode：

```text
duplicate-pref-id
unknown-source-case
calibration-drift
grader-manifest-drift
unknown-rule
missing-rationale
confidence-range
position-imbalance
forced-tie-export
pending-leak-to-train
uncalibrated-fn-export
report-tamper
```

每个注入命令打印 `EXPECTED_FAILURE` 代表负对照成功。`self-test` 会运行全部 12 项。

## Student 任务

独立创建 `rlaif_preference_student.py` 与至少 8 条新可见偏好对记录（4 组中英配对），不得 import、调用或复制 reference。必须同时包含 `accepted`、`rejected` 与 `abstain` 三种状态，验证候选位置平衡、上游校准门禁、长度捷径审计与语言切片统计。

Reference PASS 不能代签 student；课程模拟 fixture 不能写成真实模型偏好质量证据。
