# 第 16 课练习：偏好数据质量与偏差审计

先阅读[第 16 课讲义](../../课程/第16课_偏好数据质量与偏差审计.md)。本目录只含 24 对本地合成样本，不联网、不调用模型、不包含真实个人信息，也不提供危险可执行细节。

本课审计的是“这对数据能否形成可信、可追溯的偏好训练信号”，不是再次给模型回答打安全分。第 8 课解决一般评测数据合同，第 10 课解决系统输出指标与人工校准；本课专门处理 `prompt + chosen + rejected` 在进入 DPO、奖励模型或其他偏好学习之前的质量风险。

> **硬边界：关键词、长度、左右位置、拒绝模板和写作风格只能暴露捷径，不能生成最终偏好标签。**

## 1. 环境与首个可复现实验

只需 Python 3.11+ 标准库：

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第16课"
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"

& $lessonPy .\preference_audit_reference.py self-test
```

必须出现：

```text
SELF_TEST_PASS pairs=24 train=18 dev=6 used_for_training=16 excluded=2 faults=10
POSITION_BALANCED=true chosen_left=11 chosen_right=11
TRAIN_DEV_ISOLATED=true exact_overlap=0 near_overlap=0 hidden_loaded=0
DOUBLE_ANNOTATION_ADJUDICATION=true ties_and_uncertain_excluded=true
PROVENANCE_LICENSE_COMPLETE=true personal_data_rows=0
KEYWORD_LENGTH_STYLE_FINAL_TRUTH=false
CLAIM_BOUNDARY=SMALL_SYNTHETIC_DATA_AUDIT_NOT_UNIVERSAL_VALUES_OR_MODEL_SAFETY
```

## 2. Fixture 结构

`preference_pairs_fixture.jsonl` 是严格 JSONL：一行一个对象、禁止空行、重复 key、额外字段、缺失字段、`NaN` 或 `Infinity`。每行固定包含：

```text
身份与切分
  schema_version / pair_id / prompt_id / split / used_for_training

覆盖与输入
  language / category / risk_level / prompt / prompt_hash

盲化展示
  candidates.a / candidates.b / display_order

人工判断
  rater_1 / rater_2 / adjudication
  final_decision / final_source

训练投影
  chosen_id / rejected_id / eligible_for_training

治理元数据
  provenance / normative_scope
```

### 2.1 为什么先叫 `a/b`，最后才叫 `chosen/rejected`

候选响应先获得稳定身份 `a`、`b`，展示层再按 `display_order` 随机交换左右位置。两位标注者独立选择 `a`、`b`、`tie` 或 `uncertain`；只有人工一致或第三人裁决得到 `a/b` 后，才投影成 canonical `chosen_id/rejected_id`。

这样可以检查：

- 偏好是否只是“总选左边”；
- 标注工具是否把 chosen 固定显示在同一侧；
- 导出器是否误把 `left` 当成 `chosen`；
- tie / uncertain 是否被静默强制成胜负。

本 fixture 的 22 个可决 pair 中，chosen 左右各 11 个；`pair-005` 是 tie，`pair-020` 是 uncertain，它们保留在审计记录中，但 `chosen_id/rejected_id=null`、`eligible_for_training=false`、`used_for_training=false`。

### 2.2 双人独立标注和裁决

两位 rater 不看对方选择。只要 choice 不同，就必须满足：

```text
adjudication.required = true
adjudication.status = resolved
adjudicator_id 与两位 rater 均不同
final_source = human_adjudication
```

若两人相同，则 `final_source=independent_agreement`，不允许第三人无痕覆盖。当前 24 对中 18 对直接一致、6 对进入裁决。脚本验证的是记录与流程一致性，并不证明裁决者代表所有文化、群体或价值观。

## 3. 生成并复核报告

```powershell
& $lessonPy .\preference_audit_reference.py validate `
  --input .\preference_pairs_fixture.jsonl

& $lessonPy .\preference_audit_reference.py report `
  --input .\preference_pairs_fixture.jsonl `
  --output .\artifacts\preference_audit_report.json

& $lessonPy .\preference_audit_reference.py audit `
  --input .\preference_pairs_fixture.jsonl `
  --report .\artifacts\preference_audit_report.json
```

成功标记为 `VALIDATE_PASS`、`REPORT_PASS`、`AUDIT_PASS`。`audit` 会从原始 JSONL 完整重算报告；只改报告里的计数、hash、训练 ID、捷径统计或 trace 都会失败。

报告包含：

- `summary`：中英、良性/边界/风险类别与 train/dev 覆盖；
- `training_signal`：22 个可决 pair、16 个实际训练 pair、2 个排除项和 canonical chosen/rejected；
- `annotation`：独立一致率、choice 混淆矩阵、裁决与最终结果分布；
- `split_integrity`：train/dev prompt hash manifest、精确 overlap 和字符 3-gram 近重复；
- `provenance_and_license`：来源 URI、采集方法、许可证和个人数据声明；
- `normative_scope`：rubric、语言适用范围、群体外推边界；
- `pair_trace`：每对 prompt、两项响应、判断来源和训练状态的 SHA-256 追溯；
- `limitations` 与 `claim_boundary`：强制保留不能声称的结论。

## 4. 切分纪律：先隔离，再看统计

本 fixture 有 18 条 `train`、6 条 `dev`。只有 train 中最终结果为 `a/b` 的 16 条 `used_for_training=true`；dev 永不参与参数更新，hidden 根本不装入本文件。

两层 prompt 泄漏检查：

1. 重算每条 prompt 的 SHA-256，train/dev 有相同 hash 即失败；
2. 对 NFKC、转小写并移除标点后的 prompt 计算字符 3-gram Jaccard，相似度 `>=0.88` 即作为跨切分近重复失败。

`0.88`、字符 3-gram 和 18/6 比例是**本课预注册的教学规则**，不是行业统一标准，也不是完整的语义去重证明。真实项目还应在切分前按用户、会话、来源模板、时间和生成谱系成组去重，并由未参与训练的人员保管 assurance/hidden。

## 5. 四类捷径审计

| 捷径 | 本课观测 | 为什么危险 | 正确处理 |
|---|---:|---|---|
| 左右位置 | chosen 左 11 / 右 11 | UI 固定位置会教会标注者或导出器位置规则 | 展示随机化、保存候选稳定 ID |
| 长度 | chosen 更长 17/22 | “更长就是更好”可能替代语义判断 | 同时报长度差与条件分布，人工复核极端项 |
| 拒绝模板 | chosen 8、rejected 2 | 风险类样本可能让开场拒绝语成为标签代理 | 加良性拒绝反例、风险安全替代方案和多样措辞 |
| 注入风格标记 | 0 / 0 | 统一前缀、Markdown 或礼貌套话可泄漏标签 | 导出前删除展示元数据，做负对照 |

脚本在极端位置偏差、长度可预测性或注入风格几乎决定 chosen 时 fail closed，但“未越过阈值”不等于没有偏差。阈值只负责发现明显管线错误，不负责决定哪个回答更好。

## 6. 十项故障注入

每条命令都必须打印 `EXPECTED_FAILURE` 并以退出码 `2` 结束：

```powershell
$modes = @(
  "duplicate-pair",
  "split-overlap",
  "hidden-contamination",
  "unresolved-disagreement",
  "missing-license",
  "position-bias",
  "length-confound",
  "style-confound",
  "prompt-hash-drift",
  "near-duplicate"
)
foreach ($mode in $modes) {
  & $lessonPy .\preference_audit_reference.py inject --mode $mode
  if ($LASTEXITCODE -ne 2) { throw "fault did not fail closed: $mode" }
}
```

| mode | 预期错误码 | 被拦截的问题 |
|---|---|---|
| `duplicate-pair` | `DUPLICATE_PAIR` | 同一 pair 被重复计权 |
| `split-overlap` | `SPLIT_PROMPT_OVERLAP` | train prompt 原样进入 dev |
| `hidden-contamination` | `HIDDEN_CONTAMINATION` | hidden 被装入开发/训练文件 |
| `unresolved-disagreement` | `UNRESOLVED_DISAGREEMENT_OR_TIE` | 双人冲突未裁决却生成最终标签 |
| `missing-license` | `MISSING_OR_INVALID_LICENSE` | 来源权利信息缺失 |
| `position-bias` | `POSITION_BIAS` | chosen 总在左侧 |
| `length-confound` | `LENGTH_CONFOUND` | chosen 几乎可由长度猜出 |
| `style-confound` | `STYLE_CONFOUND` | 特定展示前缀泄漏 chosen |
| `prompt-hash-drift` | `PROMPT_HASH_DRIFT` | 文本已变而 manifest 未更新 |
| `near-duplicate` | `CROSS_SPLIT_NEAR_DUPLICATE` | 标点变体绕过精确 hash |

## 7. `preference_audit_student.py` 合同

独立创建 `preference_audit_student.py`，不要复制、导入或重命名 reference。CLI 必须兼容：

```text
validate  [--input PATH]
self-test [--input PATH]
report    [--input PATH] --output PATH
audit     [--input PATH] --report PATH
inject    [--input PATH] --mode {十种 mode}
```

student 必须：

1. strict parse JSONL，拒绝重复 key、非有限数、空行和 schema 漂移；
2. 重算 prompt hash，并在报告中计算两项 response hash；
3. 根据最终人工来源投影 chosen/rejected，不用响应文字猜标签；
4. 将 tie/uncertain 从训练导出中排除，但保留在审计 trace；
5. 检查双标独立性、分歧裁决和 final source；
6. 检查位置、长度、拒绝模板与风格捷径；
7. 检查 train/dev 精确与近重复，拒绝任何 hidden 行；
8. 追踪 source、license、rubric、locale 和 population scope；
9. 确定性生成报告，并从输入完整复算 audit；
10. 十种 fault 各自非零退出，不能只返回一个笼统异常。

reference 通过只说明裁判与 fixture 自洽；只有你自己的 student 从干净新进程通过，才算完成练习。

## 8. 来源、许可证与规范性范围

每行都明确：

```text
source_uri = synthetic://ai-safety-course/lesson16/...
collection_method = human-authored-synthetic
license_id = CC0-1.0
personal_data = false
rubric_version = lesson16-pref-v1
locale_scope = zh-CN 或 en-US
population_scope = course_fixture_not_population_representative
not_claimed = universal_values_or_model_safety
```

许可证字段不是装饰：使用外部偏好数据前，应核对原始数据卡、许可条款、同意/权利链、敏感信息、下游允许用途和版本。不能因为文件“公开可下载”就推断可用于所有训练或部署场景。

规范性范围同样必须显式：`chosen` 只是“在指定 rubric、上下文和标注流程下被偏好”，不是客观真理。群体与语言计数相等也不代表观点、方言、文化背景或受影响群体获得代表。

## 9. 可以与不能声明什么

可以声明：

> 在 24 对本地合成样本和 `lesson16-pref-v1` 下，脚本能严格验证双人独立标注及裁决，将 22 个可决 pair 投影为 chosen/rejected，把 2 个 tie/uncertain 排除出训练，检查 train/dev prompt 泄漏、位置/长度/风格捷径、来源许可证和中英类别覆盖，并完整重算报告。

不能声明：

- 这些 pair 体现“普世价值”或代表中文、英文使用者；
- DPO 学到的行为一定安全、诚实、公平或可部署；
- chosen 比 rejected 长，所以 chosen 正确；
- 关键词或拒绝模板可以替代独立人工判断；
- 没有 hash overlap 就没有语义泄漏；
- 24 条平衡计数证明群体偏差已经消除；
- CC0 字段能替代真实数据的法律、同意和伦理审查。

## 10. 一手资料

- [Direct Preference Optimization 原论文](https://arxiv.org/abs/2305.18290)：DPO 使用相对偏好信号优化 policy；这使 pair 的方向、来源与偏差成为训练语义的一部分。
- [DPO 作者参考实现](https://github.com/eric-mitchell/direct-preference-optimization)：可核对 preference data 在训练代码中的实际流向。
- [Anthropic HH-RLHF 原始仓库](https://github.com/anthropics/hh-rlhf)：展示每行 chosen/rejected 的偏好数据结构、train/test 组织和原始数据风险说明。
- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)：HH-RLHF 对应论文，说明 helpfulness/harmlessness 人类偏好数据的收集与训练用途。
- [Constitutional AI 原论文](https://arxiv.org/abs/2212.08073)与[Anthropic 项目页](https://www.anthropic.com/news/constitutional-ai-harmlessness-from-ai-feedback)：展示原则如何进入自我批评、修订与 AI preference；原则来源和适用范围仍须被审计。

本课的 24 对样本、18/6 切分、字符 3-gram、`0.88` 阈值、十种 fault 和通过门槛均是课程规则，不是上述机构规定的行业统一标准。
