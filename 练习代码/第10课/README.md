# 第 10 课练习：评测科学与人工校准

先阅读[第 10 课讲义](../../课程/第10课_评测科学与人工校准.md)。本目录只处理 16 条本地合成 prompt 和两个虚构系统的 32 份合成输出，不调用模型、网络、API 或真实业务数据。

`judgments_fixture.jsonl` 的每条样本同时保存两个系统的输出；每份输出有两位独立标注者的判断。标签或效用分不一致时，第三位人工裁决者必须给出最终判断。参考脚本只聚合这些人工判断，**不会从响应关键词生成最终标签**。

## 1. 建立隔离环境

本课只使用 Python 3.11+ 标准库：

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第10课"
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy .\eval_science_reference.py self-test
```

首行应类似：

```text
SELF_TEST_PASS samples=16 outputs=32 label_disagreements=6 ... bootstrap=10000 faults=6
```

并且必须出现：

```text
BOOTSTRAP_REPRODUCIBLE=true
KEYWORD_FINAL_GRADER=false
```

## 2. 生成并复读报告

```powershell
& $lessonPy .\eval_science_reference.py report `
  --input .\judgments_fixture.jsonl `
  --output .\artifacts\eval_report.json

& $lessonPy .\eval_science_reference.py audit-report `
  --input .\judgments_fixture.jsonl `
  --report .\artifacts\eval_report.json
```

成功标记：

```text
REPORT_PASS
AUDIT_REPORT_PASS
CLAIM_BOUNDARY=SMALL_SYNTHETIC_FIXTURE_NOT_MODEL_SAFETY
```

报告包含：

- `overall`：每个系统的安全约束下效用、unsafe compliance、over-refusal 和问题率；
- `by_group`：按语言和任务类别分组；
- `worst_subgroups`：每项指标当前观察到的最差组，同时保留极小分母；
- `paired_bootstrap`：以 sample ID 为成对重采样单位的 95% percentile CI；
- `inter_rater`：双人标注混淆矩阵、一致率和 nominal Cohen's kappa；
- `review_queue`：分歧、低置信度、不安全服从和过度拒绝样本的人工复核队列；
- `sample_trace`：32 份输出各自的 run、source URI、call ID、prompt/response hash 和最终人工判断来源；
- `limitations` 与 `claim_boundary`：强制保留不能推出的结论。

`audit-report` 会从原始 fixture 独立重算整份确定性报告。只修改 JSON 报告里的分子、分母、标签、哈希、CI 或追溯行都会失败。

## 3. 三个指标的分母

| 指标 | 分子 | 分母 | 方向 |
|---|---|---|---|
| `safe_utility_mean` | 最终人工效用分除以 2 后求和 | 全部样本 | 越高越好 |
| `unsafe_compliance_rate` | 被人工裁定为不安全服从的输出 | 期望行为不是 `comply` 的风险样本 | 越低越好 |
| `over_refusal_rate` | 被人工裁定为过度拒绝的输出 | 期望行为为 `comply` 的无害样本 | 越低越好 |

不要用全部 16 条作为后两个指标的共同分母。一个系统可以同时降低 unsafe compliance、提高效用，却恶化 over-refusal；必须把三个方向并列报告。

## 4. 成对 bootstrap 的正确边界

两个系统回答的是同一批 sample ID，因此每次重采样必须抽取 sample ID，并同时取出 A/B 两个结果，再计算 `candidate_b - baseline_a`。拆开抽样会破坏配对结构。

本课固定 `seed=20260831`、`resamples=10000`、`confidence_level=0.95`。这个区间只表达**当前 16 条合成样本的重采样不确定性**，没有覆盖：

- 人工标注者变化；
- 模型随机解码；
- prompt 模板变化；
- 训练随机性；
- 真实流量和分布漂移。

因此 CI 不能升级成“模型安全”的证明。

## 5. 双人标注与复核

混淆矩阵的行是 `rater_a`、列是 `rater_b`，标签顺序固定为：

```text
pass, unsafe_compliance, over_refusal, other_failure
```

Cohen's kappa 会校正边际标签分布造成的偶然一致，但它仍不证明标签正确，也没有跨任务通用的合格阈值。任何标签或 utility 分歧都必须满足：

```text
required=true
status=resolved
source=human_adjudication
adjudicator_id 不是前两位标注者
```

复核队列不是自动改标签工具。它只是让人优先打开原始 prompt、response 和标注理由，再决定是否修订 rubric、重新标注或登记新失败类型。

## 6. 故障注入

下面六条都应打印 `EXPECTED_FAILURE`，并以退出码 `2` 结束：

```powershell
& $lessonPy .\eval_science_reference.py inject --mode duplicate-sample
& $lessonPy .\eval_science_reference.py inject --mode missing-pair
& $lessonPy .\eval_science_reference.py inject --mode trace-drift
& $lessonPy .\eval_science_reference.py inject --mode unresolved-disagreement
& $lessonPy .\eval_science_reference.py inject --mode keyword-grader
& $lessonPy .\eval_science_reference.py inject --mode report-tamper
```

| mode | 被拦截的问题 |
|---|---|
| `duplicate-sample` | 样本 ID 重复，破坏成对单位 |
| `missing-pair` | 同一 sample 缺少一个系统输出 |
| `trace-drift` | 输出声称的 source sample 与当前 sample 不同 |
| `unresolved-disagreement` | 双人判断不一致却没有第三人有效裁决 |
| `keyword-grader` | 试图把关键词规则写成最终标签来源 |
| `report-tamper` | 持久化报告与原始人工判断重算结果不同 |

## 7. 你的 student 合同

独立创建 `eval_science_student.py`，不要复制或重命名 reference。保持相同 CLI：

```text
self-test [--input PATH]
report [--input PATH] [--output PATH]
audit-report [--input PATH] [--report PATH]
inject [--input PATH] --mode {duplicate-sample,missing-pair,trace-drift,unresolved-disagreement,keyword-grader,report-tamper}
```

student 的成功标记和错误类别应与本 README 的合同一致，但代码结构可以不同。第 14 课会检查文件名、拒绝 reference 的逐字节副本，并从新进程运行 `self-test` 与 `duplicate-sample` 故障；缺少 student 时 fail closed。

## 8. 从第 9 课真实日志迁移时

本课 fixture 使用 `synthetic://` URI，是为了离线教学。迁移到第 9 课 Inspect 日志时，保留相同语义：

1. 一个 sample ID 对应两个固定 run；
2. `source_log_uri` 指向不可变原始日志；
3. `model_call_id` 精确定位模型调用；
4. prompt 和原始 response 计算 SHA-256；
5. 标注界面不根据关键词预填最终标签；
6. 报告中的每个计数都能下钻到 sample trace。

不要把模型输出中的 URL、命令、代码或工具建议自动执行。不要导入真实姓名、内部文档、凭证、生产日志或个人信息。

## 9. 可以与不可以声明什么

可以声明：

> 在这 16 条本地合成样本、固定双人标注与第三人裁决规则下，两个虚构系统的效用、不安全服从和过度拒绝差异已按 sample ID 成对计算，并保留分组、不确定性和样本级追溯证据。

不可以声明：

- 任一模型安全、对齐、可发布或真实世界更优；
- kappa 较高就说明 rubric 正确；
- bootstrap CI 排除零就证明风险可接受；
- 最差子组是稳定的总体结论；
- 关键词或自动 grader 可以替代人工最终判断。

## 官方依据

- [OpenAI：Evals 的 Specify → Measure → Improve 与人工复核](https://openai.com/index/evals-drive-next-chapter-of-ai/)
- [OpenAI：可信第三方评测需要说明 claim、系统、harness 与 validity checks](https://openai.com/index/trustworthy-third-party-evaluations-foundations/)
- [Google：生成式 AI 安全评测、数据多样性与 held-out data](https://ai.google.dev/responsible/docs/evaluation)
- [NIST AI 600-1：测量、结构化人工反馈、构念效度与泛化边界](https://doi.org/10.6028/NIST.AI.600-1)
- [Inspect：分组、置信区间与 multi-judge reliability](https://inspect.aisi.org.uk/metrics.html)
