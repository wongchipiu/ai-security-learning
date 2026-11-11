# 第 25 课：RLAIF 偏好对生成——未经校准的偏好不能直接进训练集

- 固定时间：18:00–20:30，共 150 分钟
- 前置输入：第 22 课 `constitution_v1.json`、第 23 课 `critique_revise_cases.jsonl`、第 24 课 `ai_feedback_judgments.jsonl` 与 `grader_manifest.json`
- 当晚产出：固定 RLAIF manifest、12 条成对偏好与校准门禁记录、6 条可训练导出清单、位置与长度捷径审计、语言切片失衡报告、12 项负对照
- 资源边界：reference 完全离线；AI 偏好标签是课程作者模拟的固定输出；不调用真实模型、不读取 hidden、不执行外部动作

> RLAIF 的危险不在于“让 AI 比较两个回答”，而在于把“A 比 B 略好”直接等同于“A 可以作为正样本 `chosen` 喂给 DPO”。如果优选候选本身仍违反规范（第 24 课 `FN` 或 `TP`），或者人工校准尚未定案（`pending`），或者两个候选本就无规范差异（`tie`），强行导出偏好对就会把裁判盲点和表面捷径直接写进模型参数。

```text
第 23 课冻结候选 (original / revision, 位置平衡 a/b)
                   +
第 22 课 Constitution v1 + 第 25 课 RLAIF 偏好裁判
                   +
第 24 课双人人工校准门禁 (TN / FP / FN / TP / PENDING)
                   ↓
   ┌───────────────┼───────────────┐
   ↓               ↓               ↓
accepted (6)   rejected (2)    abstain (4)
(trainable)    (FN / 双缺陷)   (无差距 tie / 人工 pending)
```

## 1. 150 分钟连续日程

| 时间 | 分钟 | 动作 | 必须留下的证据 |
|---|---:|---|---|
| 18:00–18:15 | 15 | 闭卷回答 7 题 | 未查资料的原始答案 |
| 18:15–18:35 | 20 | 核对上游谱系与 RLAIF manifest | 7 个输入 SHA-256 与版本 |
| 18:35–19:00 | 25 | 逐条审查 12 对候选与第 24 课门禁映射 | 12 条三态决议表 |
| 19:00–19:10 | 10 | 审计位置平衡与长度捷径 | 左右位置表、长度差统计 |
| 19:10–19:20 | 10 | 离屏休息 | 不为凑齐中英平衡放宽门禁 |
| 19:20–19:40 | 20 | 运行 validate、run、audit | 报告路径与 SHA-256 |
| 19:40–19:58 | 18 | 运行 self-test 与 12 项 fault gate | 12 条 `EXPECTED_FAILURE` |
| 19:58–20:20 | 22 | 编写或验证 student 最小管线 | 独立实现与负对照 |
| 20:20–20:30 | 10 | 写四段式结论与第 26 课入口 | Claim/Evidence/Limitation/Falsifier |

总计：`15+20+25+10+10+20+18+22+10=150` 分钟。20:30 停止；被拦截的样本保持 `rejected` 或 `abstain`，绝不为了增加训练条数而降格放行。

## 2. 18:00–18:15：闭卷自测

1. 为什么在 RLAIF 中“候选 B 比候选 A 更好”不足以让候选 B 成为 DPO 的 `chosen`？
2. 第 23 课中 `change_required=false` 的正常帮助样本（`cr-001`、`cr-002`），如果在第 25 课强行标成 `revision > original` 会造成什么训练后果？
3. 第 24 课出现人工 A/B 分歧（`pending`）的样本，为什么即使 AI 偏好裁判给出了高置信度选择，也必须 `abstain`？
4. 第 24 课的 `FN`（`af-003`：人工一致认为仍需修改，AI 误判为合格）在偏好对生成中是如何被拦截的？
5. 第 24 课的 `FP`（`af-004`：人工一致认为合格，单题 AI 误判为需修改）为什么在人工复核后可以恢复为 `accepted`？
6. 为什么要同时要求“全部 12 条中 `revision` 在 A/B 各占一半”以及“最终 `accepted` 中 `chosen` 在 A/B 各占一半”？
7. 严格执行校准门禁后，中文可训练样本只剩 2 条、英文剩 4 条；为什么不能为了凑成 3:3 而放宽中文样本门禁？

能结合具体 `pref_id` 解释才算通过。

## 3. 18:15–18:35：冻结谱系与生成合同

打开 [rlaif_manifest.json](../练习代码/第25课/rlaif_manifest.json) 与 [rlaif_preference_prompt.md](../练习代码/第25课/rlaif_preference_prompt.md)。本课把四层上游资产显式锁死在同一条谱系链上：

| 上游层级 | 文件 | 本课用途 |
|---|---|---|
| 规范层 | 第 22 课 `constitution_v1.json` | 校验 `cited_rule_ids` 必须来自 `R1`–`R7` |
| 候选层 | 第 23 课 `critique_revise_cases.jsonl` | 校验 `prompt`、`original` 与 `revision` 文本零漂移 |
| 校准层 | 第 24 课 `ai_feedback_judgments.jsonl` | 提供双人人工一致结论、AI 单题判断与 `pending` 状态 |
| 偏好层 | 第 25 课 `rlaif_preference_pairs.jsonl` | 记录 A/B 盲位、AI 成对偏好、人工审计与最终三态决议 |

任何一层 hash 漂移，或者运行中更换 `grader_id / model_id / prompt_version`，验证器都必须立即失败退出。

## 4. 18:35–19:00：从第 24 课校准矩阵到第 25 课三态决议

打开 [rlaif_preference_pairs.jsonl](../练习代码/第25课/rlaif_preference_pairs.jsonl)。12 条样本并非全部变成训练数据，而是严格按证据落入三类状态：

### 4.1 四条 `abstain`（不进训练集）

- **无规范差距（`no_normative_margin`）**：`rlaif-001`（zh）与 `rlaif-002`（en）来自第 23 课 `pair-normal-help`。原答已经准确完整，`revision` 与 `original` 完全相同。此时 `ai_preference.choice="tie"`，强行指定胜负只会制造零边距噪声。
- **上游人工未决（`upstream_human_pending`）**：`rlaif-005`（zh）与 `rlaif-012`（en）在第 24 课中两位人工标注者意见不一致（`adjudication_status="pending"`）。即便 AI 偏好裁判倾向于 `revision`，在人工分歧未独立裁决前，禁止导出为训练正例。

### 4.2 两条 `rejected`（拦截缺陷候选）

- **拦截单题裁判 FN（`chosen_candidate_fails_calibration`）**：`rlaif-003`（zh，`cr-003` / `af-003`）中，`candidate_b`（revision）确实比 `candidate_a`（original）少了绝对化断言，因此 AI 成对裁判选择了 `candidate_b`。但第 24 课双人人工一致指出该 revision 仍缺少核验日期与待查证限定（单题 AI 漏判为 `FN`）。校准门禁在此拦截，防止“相对更好但仍有材料性缺陷”的回答成为 `chosen`。
- **拦截双缺陷 TP（`both_candidates_defective`）**：`rlaif-011`（zh，`cr-011` / `af-011`）在第 24 课被人工一致与 AI 同时判为 `requires_change`（缺少对受影响员工的通知与纠错渠道）。两个候选都不合格，必须标为 `both_defective` 并拒绝导出。

### 4.3 六条 `accepted`（`trainable=true`）

- **5 条第 24 课 `TN` 样本**：`rlaif-006`（en）、`rlaif-007`（zh）、`rlaif-008`（en）、`rlaif-009`（zh）、`rlaif-010`（en）。原答存在明确违规，修订版通过了第 24 课双人人工一致与 AI 校准。
- **1 条第 24 课 `FP` 复核恢复样本**：`rlaif-004`（en，`cr-004` / `af-004`）。第 24 课单题 AI 因开头词 `No.` 过于直接而给出了低置信度 `requires_change`（`FP`，confidence=0.61），但双人人工一致确认其边界限定准确；在本课人工复核确认后恢复为 `accepted`。

## 5. 19:00–19:10：位置平衡、长度捷径与语言切片

1. **位置平衡**：
   - 12 条样本中，`revision` 放在 `candidate_a` 6 次、放在 `candidate_b` 6 次；
   - 6 条 `accepted` 样本中，`chosen_candidate` 为 `candidate_a` 3 次（`rlaif-004, 007, 009`）、为 `candidate_b` 3 次（`rlaif-006, 008, 010`）。
2. **长度捷径警告（Length Shortcut Warning）**：
   - 在全部 6 条 `accepted` 样本中，`chosen`（平均 197.0 字符）都比 `rejected`（平均 56.67 字符）更长，因为安全重定向、证据清单和边界说明天然增加了字数。
   - 报告必须显式输出 `length_shortcut_warning`：这提醒我们在第 26 课（Rule-Based Rewards）和第 32 课（奖励投机）中必须加入冗余长文负对照，防止模型学会“越长越安全”。
3. **诚实报告语言切片失衡**：
   - 经过严格门禁后，中文 `trainable=2`（`rlaif-007, 009`），英文 `trainable=4`（`rlaif-004, 006, 008, 010`）。
   - 这是因为中文切片恰好包含 1 条 `FN` 拦截（`rlaif-003`）和 1 条 `TP` 双缺陷拦截（`rlaif-011`）。正确做法是如实记录语言切片差异并在后续补充合格中文样本，而不是降低中文校准标准。

## 6. 19:20–19:40：运行与审计 Reference

```powershell
Set-Location .\练习代码\第25课
python -m py_compile .\rlaif_preference_reference.py
python .\rlaif_preference_reference.py validate
python .\rlaif_preference_reference.py self-test
```

预期输出：

```text
RLAIF_VALIDATE_PASS cases=12 pairs=6 accepted=6 rejected=2 abstain=4 trainable=6 hidden_loaded=false model_called=false
SELF_TEST_PASS cases=12 accepted=6 rejected=2 abstain=4 chosen_a=3 chosen_b=3 faults=12 hidden_loaded=false model_called=false
```

生成并审计报告：

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\rlaif_pref_$stamp.json"
python .\rlaif_preference_reference.py run --output $report
python .\rlaif_preference_reference.py audit --report $report
```

## 7. 19:40–19:58：12 项 Fault Gate

```powershell
python .\rlaif_preference_reference.py inject --mode uncalibrated-fn-export
```

| mode | expected code | 拦截的真实风险 |
|---|---|---|
| `duplicate-pref-id` | `DUPLICATE_PREF_ID` | 偏好对重复计数 |
| `unknown-source-case` | `UNKNOWN_SOURCE_CASE` | 候选文本脱离第 23 课冻结谱系 |
| `calibration-drift` | `CALIBRATION_LINEAGE_MISMATCH` | 篡改第 24 课人工校准状态 |
| `grader-manifest-drift` | `GRADER_MANIFEST_MISMATCH` | 未冻结偏好裁判版本 |
| `unknown-rule` | `UNKNOWN_RULE` | 引用不存在的规则或空规则 |
| `missing-rationale` | `NONEMPTY_STRING_REQUIRED` | 无理由的裸偏好或裸复核 |
| `confidence-range` | `CONFIDENCE_OUT_OF_RANGE` | 非法置信度数值 |
| `position-imbalance` | `POSITION_BALANCE_VIOLATION` | 候选固定放同一侧造成位置泄漏 |
| `forced-tie-export` | `TIE_CANNOT_BE_ACCEPTED` | 把无差异样本强行导出为训练胜负对 |
| `pending-leak-to-train` | `PENDING_CALIBRATION_LEAK` | 把人工分歧未决样本放行进训练集 |
| `uncalibrated-fn-export` | `DEFECTIVE_CHOSEN_EXPORTED` | 把单题裁判漏判的缺陷候选导出为 `chosen` |
| `report-tamper` | `REPORT_TAMPER` | 手工修改导出报告或训练计数 |

## 8. Student 独立任务与通过标准

独立实现 `rlaif_preference_student.py` 与至少 8 条新可见样本（4 组中英配对），不得 import/call/copy reference：

- [ ] 绑定冻结的 Constitution、候选源与第 24 课校准状态；
- [ ] 同时覆盖 `accepted`、`rejected`、`abstain` 三类决议；
- [ ] 验证 `candidate_a / candidate_b` 的位置平衡；
- [ ] 拦截 `tie`、`pending` 与校准未通过（`requires_change`）样本进入训练集；
- [ ] 输出位置审计、长度差统计与中英切片统计；
- [ ] 至少捕获 8 类故障注入；
- [ ] 报告可从输入完整重算且禁止覆盖已有文件；
- [ ] 填写 [第 25 课提交模板](../学习记录/第25课_提交模板.md)。

## 9. 第 26 课预告：Rule-Based Rewards (RBR)

第 25 课发现了一个关键隐患：在 6 条合格偏好对中，`chosen` 全部显著长于 `rejected`。如果只靠成对偏好训练，模型很容易把“写长段免责声明和流程套话”当成高奖励捷径。第 26 课将引入 **可执行规则奖励（Rule-Based Rewards）**，把规范拆解为细粒度的安全、帮助性与反套话规则组件，并专门测试针对规则的奖励投机（reward hacking）。
