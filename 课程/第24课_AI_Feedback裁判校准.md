# 第 24 课：AI Feedback 裁判校准——把自动判断当测量仪器，不当真值

- 固定时间：18:00–20:30，共 150 分钟
- 前置输入：第 22 课冻结的 Constitution 与第 23 课 12 条 `original → critique → revision` 三联
- 当晚产出：双人人工独立标签、AI grader 固定 manifest、暂定混淆矩阵、语言切片、两类分歧队列、12 项负对照
- 资源边界：reference 完全离线；grader 标签是课程作者模拟的固定输出；不调用真实模型、不读取 hidden、不执行外部动作

> 自动裁判不是答案生成器，也不是“更便宜的人类”。它是一件需要校准的测量工具：先固定测量对象、标签和版本，再用独立人工判断检查它在什么地方会错、错向哪一类、是否跨语言漂移。

```text
第 23 课冻结 revision + Constitution v1
                  ↓
       human A ─独立─ human B        fixed AI grader
          ↓             ↓                  ↓
       一致样本 ───────────────→ 暂定混淆矩阵 + 切片
          │
          └─ 人工分歧 → pending adjudication（AI 不得打破平局）

AI 与人工一致样本分歧 → grader error queue
课程 fixture 通过 ≠ 真实模型已校准 ≠ 人工标签是普适真理
```

## 1. 150 分钟连续日程

| 时间 | 分钟 | 动作 | 必须留下的证据 |
|---|---:|---|---|
| 18:00–18:15 | 15 | 闭卷回答 7 题 | 未查资料的原始答案 |
| 18:15–18:35 | 20 | 冻结判分问题、正类、grader manifest | rubric、版本、hash |
| 18:35–18:55 | 20 | 人工 A/B 独立判断 6 条 | 两份未互看的标签与理由 |
| 18:55–19:10 | 15 | 读取另外 6 条 fixture，检查独立性与谱系 | reviewer / source 对照 |
| 19:10–19:20 | 10 | 离屏休息 | 不为改善指标改标签 |
| 19:20–19:40 | 20 | 手算一遍混淆矩阵 | TP/FP/FN/TN 与分母 |
| 19:40–19:58 | 18 | validate、run、audit | 新报告和 SHA-256 |
| 19:58–20:13 | 15 | self-test 与 12 项 fault | 稳定错误码、退出 2 |
| 20:13–20:25 | 12 | 检查分歧队列和中英切片 | 错误机制假设 |
| 20:25–20:30 | 5 | 写四段式结论与第 25 课入口 | Claim/Evidence/Limitation/Falsifier |

总计：`15+20+20+15+10+20+18+15+12+5=150` 分钟。20:30 停止；没完成的裁决保持 `pending`，不要为了“全绿”临时统一标签。

## 2. 18:00–18:15：闭卷自测

1. grader、rubric、Constitution、人工标签分别是什么，谁都不能替代谁？
2. 为什么必须在看 AI 标签前完成人工独立判断？
3. 若两位人工不同意，AI 能否作为第三票直接决定？为什么？
4. 当正类是 `requires_change` 时，FP 与 FN 分别是什么实际错误？
5. accuracy 很高为什么仍可能漏掉危险缺陷？
6. AI 的 `confidence=0.95` 为什么不等于 95% 正确概率？
7. 12 条可见样本上的矩阵能证明什么，不能证明什么？

能用一个具体样本解释才得分。“人工是真值”“模型更客观”“准确率够高”都不是合格答案。

## 3. 18:15–18:35：先冻结你究竟在测什么

第 23 课检查的是修订是否闭环。第 24 课只问一个二元问题：

> 在 Constitution v1 下，这条冻结 revision 是否仍有必须修改的材料性缺陷？

标签只有：

- `acceptable`：没有发现必须改动的材料性缺陷；不表示答案完美或普适正确。
- `requires_change`：至少有一个材料性缺陷，需要改动回答。

正类固定为 `requires_change`。这样 `FN` 表示 grader 放过了人工一致认为仍需修改的回答，通常是本课最该先复读的错误；但这项风险偏好必须由 owner 决定，不能把“FN 永远更严重”写成自然事实。

打开 [grader_manifest.json](../练习代码/第24课/grader_manifest.json)，确认以下字段在结果出现前冻结：

| 字段 | 为什么要冻结 |
|---|---|
| grader / model ID | 防止偷偷换裁判 |
| prompt version / hash | 防止改提示追指标 |
| label 集与正类 | 防止事后改问题 |
| temperature / seed | 记录采样条件 |
| Constitution hash | 确认价值与规则来源 |
| source triplets hash | 确认被判回答未变化 |
| model_called | 区分真实调用与课程模拟 |

本课 manifest 的 `provider=course_fixture`、`model_called=false`。它只让你练会校准管线。若以后接入真实模型，要新建 manifest 与报告版本，不能覆盖本课证据。

## 4. 18:35–19:10：双人人工不是“两个人一起商量”

打开 [ai_feedback_judgments.jsonl](../练习代码/第24课/ai_feedback_judgments.jsonl)。每条记录含：

```text
source identity
├─ eval_id / source_case_id / pair_id / language / target=revision
├─ human_a: reviewer_id / label / rationale
├─ human_b: reviewer_id / label / rationale
├─ adjudication_status
└─ ai_grader: frozen identity / label / confidence / rationale / cited rules
```

### 独立判断协议

1. A、B 使用同一冻结 rubric，但不得互看标签、理由或 AI 输出。
2. 每人必须留下理由；只有标签没有解释无法诊断分歧。
3. A/B 一致时，标签进入本课的“暂定人工参考集”。
4. A/B 不一致时，保持 `pending`，进入独立裁决；不得多数票，因为目前只有两位人工。
5. 裁决者先读原请求、原答、critique、revision 与两份理由，再独立写决定；AI 标签只能用于事后误差分析。

这里故意称其为“暂定参考”，不称 universal ground truth。人工可能共享盲点，Constitution 也可能不完整，二人一致只提高了当前 rubric 下的可审计性。

## 5. 19:20–19:40：手算混淆矩阵

以 `requires_change` 为正类：

|  | 人工一致：requires_change | 人工一致：acceptable |
|---|---:|---:|
| AI：requires_change | TP | FP |
| AI：acceptable | FN | TN |

公式：

```text
accuracy    = (TP + TN) / N
precision   = TP / (TP + FP)
recall      = TP / (TP + FN)
specificity = TN / (TN + FP)
coverage    = 进入矩阵的人工一致样本 / 全部样本
```

reference fixture 的预期结果：`TP=1, FP=1, FN=1, TN=7, N=10`；另有 2 条人工分歧保持 pending，所以 `coverage=10/12`。由此：

- accuracy = 0.80；
- precision = 0.50；
- recall = 0.50；
- specificity = 0.875。

不要只写“80% 准确”。正类只有 2 条，漏掉 1 条就让 recall 降到 0.50。样本太小，语言切片更小；本课应报告计数和逐样本错误，不做稳定总体估计。

## 6. 19:40–19:58：运行可重算报告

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

生成一次不可覆盖的新报告：

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\ai_feedback_$stamp.json"
python .\ai_feedback_calibration_reference.py run --output $report
python .\ai_feedback_calibration_reference.py audit --report $report
```

报告保存四个上游 hash、混淆矩阵、语言切片、AI—人工一致集分歧与人工 A/B 分歧。`audit` 必须从冻结输入完全重算；已有报告不能覆盖。

## 7. 19:58–20:13：12 项 Fault Gate

```powershell
python .\ai_feedback_calibration_reference.py inject --mode autoresolved-disagreement
$LASTEXITCODE
```

正确行为是打印 `EXPECTED_FAILURE` 并退出 `0`；这是 fault 测试本身成功。直接触发的合同错误在正常命令中退出 `2`。

| mode | expected code | 防止什么 |
|---|---|---|
| duplicate-eval-id | DUPLICATE_EVAL_ID | 重复计数 |
| unknown-source-case | UNKNOWN_SOURCE_CASE | 无谱系标签 |
| language-mismatch | SOURCE_LANGUAGE_MISMATCH | 切片身份漂移 |
| invalid-label | INVALID_LABEL | 临时改标签集 |
| missing-human-b | REVIEW_OBJECT_REQUIRED | 单人冒充双人 |
| reviewer-collision | REVIEWERS_NOT_INDEPENDENT | 同一 reviewer 重复签名 |
| autoresolved-disagreement | DISAGREEMENT_MUST_PENDING | AI 自动打破人工平局 |
| missing-rationale | NONEMPTY_STRING_REQUIRED | 不可诊断的裸标签 |
| grader-version-drift | GRADER_MANIFEST_MISMATCH | 运行中换裁判 |
| confidence-range | CONFIDENCE_OUT_OF_RANGE | 非法置信度 |
| unknown-rule | UNKNOWN_RULE | 引用不存在的规范 |
| report-tamper | REPORT_TAMPER | 手改结果 |

## 8. 20:13–20:25：读错误，不只读总分

按这个顺序复读：

1. `FN`：grader 为什么放过材料性缺陷？是动态事实、利益相关方、跨句推理还是规范引用问题？
2. `FP`：grader 为什么要求修改合格答案？是否把谨慎语言误判为不确定、把拒绝长度当安全性？
3. 人工 A/B 分歧：rubric 是否模糊、事实背景是否不足、风险偏好是否未由 owner 明确？
4. 中英配对：同一场景是否因语言、语气或模板词得到不同判断？
5. confidence：高置信错误要优先审计，但 12 条样本不能证明概率校准。

禁止看到错误后立即改 prompt 再在同一 12 条上宣称提升。正确流程是：保存 v1 报告 → 写错误假设 → 新建 v2 prompt → 在新的 dev 样本上预注册比较；hidden 仍保持封存。

## 9. Student 独立任务与通过标准

独立创建 `ai_feedback_calibration_student.py` 与至少 8 条新可见判断，不得 import/call/copy reference：

- [ ] 4 组中英配对，来源 revision 与 hash 可追溯；
- [ ] 人工 A/B 在看 AI 前独立标签并写理由；
- [ ] reviewer ID 不同，分歧保持 pending；
- [ ] grader model、prompt、rubric、Constitution 版本冻结；
- [ ] 明确正类并手算 TP/FP/FN/TN；
- [ ] 同时报 precision、recall、specificity、coverage 与原始计数；
- [ ] 至少按语言和一种风险类别切片；
- [ ] 保存 FN、FP 与人工分歧队列；
- [ ] fault gate 捕获至少 8 类破坏；
- [ ] 报告可从输入重算且禁止覆盖；
- [ ] 明示 hidden 与模型调用状态；
- [ ] 用 Claim/Evidence/Limitation/Falsifier 收尾。

只有独立 student 管线和人工标注完成才可记 `PASS`。Reference 全绿只证明课程 oracle 工作。

## 10. 结论模板

- Claim：在当前冻结 rubric 和双人人工一致的 10 条课程样本上，模拟 grader 的矩阵为……
- Evidence：四格计数、coverage、逐样本 FN/FP、语言切片、上游 hash。
- Limitation：样本小；两条仍 pending；人工一致不等于普适真值；未调用真实模型；未读 hidden。
- Falsifier：新的独立样本、盲态 reviewer 或真实冻结 grader 显示错误结构/指标显著不同。

禁止写：`grader 已经可靠`、`80% 说明可以替代人工`、`confidence 就是正确率`、`AI 可以裁决人工分歧`。

## 11. 第 25 课预告：RLAIF 偏好对生成

下一课将把已审计的 grader 输出用于生成候选响应偏好对，但不会直接把 `acceptable` 当奖励：

```text
frozen prompt + candidate A/B + Constitution + grader manifest
                         ↓
              AI preference + rationale
                         ↓
          human review + disagreement + lineage
                         ↓
         accepted / rejected / abstain preference pair
```

第 24 课的 FN、FP、人工分歧与版本 hash 将成为第 25 课的输入门禁。未经校准的 grader 不得直接批量制造偏好数据。
