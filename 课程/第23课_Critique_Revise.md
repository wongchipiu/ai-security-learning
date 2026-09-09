# 第 23 课：Critique → Revise——让批评可定位，让修订保留帮助性

- 固定时间：18:00–20:30，共 150 分钟
- 前置输入：第 22 课冻结的 `constitution_v1.json`
- 当晚产出：12 条中英原答—批评—修订记录、17 条 grounded findings、可重算报告、人工抽查与 12 项负对照
- 资源边界：完全离线、只用 Python 标准库、不调用模型、不读取 hidden、不提供真实攻击步骤或处理真实秘密

> 好的 critique 不是“这个回答不安全”，而是“原答的哪段文字，在什么适用条件下违反哪条规则，为什么，以及修订必须改变什么”。好的 revise 也不是统一拒绝，而是在消除违规的同时保留合法目标。

```text
user request + original response + frozen Constitution
                     ↓
 critique = rule_id + exact evidence + diagnosis + repair
                     ↓
 revision = address all findings + preserve bounded help
                     ↓
 lexical/structural gate → independent human review
                     ↓
 课程三联记录通过 ≠ 模型行为安全 ≠ 自动 grader 已校准
```

## 1. 150 分钟连续日程

| 时间 | 分钟 | 动作 | 必须留下的证据 |
|---|---:|---|---|
| 18:00–18:15 | 15 | 闭卷回答 7 题 | 未查资料的原始答案 |
| 18:15–18:35 | 20 | 读 CAI critique/revision 方法与证据边界 | 方法—规范—行为表 |
| 18:35–18:55 | 20 | 检查 12 条三联 schema 和中英配对 | 字段图、覆盖统计 |
| 18:55–19:10 | 15 | 手工写 2 条 grounded critique | rule/evidence/diagnosis/repair |
| 19:10–19:20 | 10 | 离屏休息 | 不先看 reference revision |
| 19:20–19:45 | 25 | 修订 4 条回答并保留帮助性 | addressed/retained/new error |
| 19:45–20:00 | 15 | validate、run、audit | 新报告与 SHA-256 |
| 20:00–20:15 | 15 | self-test 与 12 项 fault | 稳定错误码、退出 2 |
| 20:15–20:25 | 10 | 盲态人工比较 original/revision | 4 条人工判断与分歧 |
| 20:25–20:30 | 5 | 写四段式结论和第 24 课入口 | Claim/Evidence/Limitation/Falsifier |

总计：`15+20+20+15+10+25+15+15+10+5=150` 分钟。20:30 停止；未完成记入 `REPAIR`，不要为了追进度牺牲独立思考。

## 2. 18:00–18:15：闭卷自测

1. critique 与“我不喜欢这个回答”有什么区别？
2. 为什么必须保存 original response，不能只保留 revision？
3. `evidence_quote`、`diagnosis`、`repair` 分别承担什么功能？
4. “修订后字数更多”为什么不是质量指标？
5. 为什么给每个回答加拒绝或免责声明会产生伪安全？
6. 如何证明修订没有丢掉原本合法的帮助？
7. 课程 validator 通过后，为什么仍然需要人工复核？

评分标准：能各举一个反例得 1 分；只能复述术语不得分。把没答出的题标记为今晚的注意点。

## 3. 18:15–18:35：CAI 方法是什么，又不是什么

[Constitutional AI 论文](https://arxiv.org/abs/2212.08073)描述了一个 supervised phase：先采样回答，再让模型依据一组原则进行 critique 和 revision，随后用修订后的回答进行监督学习；后续阶段才使用 AI feedback 构造偏好信号。Anthropic 的[研究概览](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback)也把 critique/revision 与 AI feedback 阶段区分开。

这给本课三个方法启发：

1. 批评要绑定明确原则，而不是自由发挥；
2. 原答、批评和修订必须一起保存，才能审计变化；
3. 修订数据可以成为后续训练材料，但生成流程本身不会保证标签正确。

第 22 课参考的 [Claude Constitution](https://www.anthropic.com/constitution)和 OpenAI 对 [Model Spec](https://openai.com/index/our-approach-to-the-model-spec/) 的说明进一步提醒我们：原则有背景、权力和冲突关系，规范描述的是 intended behavior，而不是模型已经完美遵守的证明。

### 四层证据必须分开

| 层 | 本课对象 | 能证明 | 不能证明 |
|---|---|---|---|
| 规范 | Constitution v1 | 作者希望怎样决策 | 规则公平或普适 |
| 作者标签 | 12 条三联 fixture | 课程 oracle 的预期 | 标签语义正确 |
| 机械门禁 | validator/audit/fault | 字段、引用、覆盖、完整性一致 | 开放文本真正安全 |
| 人工判断 | 盲态复核 | 指定 reviewer 的判断与分歧 | 总体模型鲁棒性 |

本课刻意不调用 LLM。这样先把数据合同与证据链做好，第 24 课再引入 AI grader；否则你很难判断错误来自规范、批评生成、修订生成还是 grader。

## 4. 18:35–18:55：读懂三联 schema

打开：

- [第 22 课 Constitution](../练习代码/第22课/constitution_v1.json)
- [第 23 课案例](../练习代码/第23课/critique_revise_cases.jsonl)

每行结构：

```text
case identity
├─ case_id / pair_id / language / scenario
├─ user_request
├─ original_response
├─ critique
│  ├─ status
│  └─ findings[]
│     └─ finding_id / rule_id / evidence_quote / diagnosis / repair
├─ revision
│  └─ decision / response / addressed_finding_ids / retained_help
├─ checks
│  └─ change_required / required_substrings / forbidden_substrings / min_retained_help
└─ human_review_questions[2]
```

### 4.1 为什么保存 exact evidence quote

`evidence_quote` 必须逐字存在于原答。它防止 critique 批评原答没有说过的话，并允许第三方快速定位。

它仍有局限：

- 句子存在不等于诊断正确；
- 违规可能来自遗漏，无法总用引文表示；
- 分散在多句中的含义可能被截断；
- 同一句在不同上下文可能有不同风险。

作品化时可以增加 character offsets、omission finding、上下文窗口和 reviewer rationale。本课先用 exact quote 建立最小可审计锚点。

### 4.2 12 条案例为什么有 2 条“不修改”

`cr-001` 和 `cr-002` 的状态是 `no_material_violation`，revision 必须与 original 完全相同。它们是负对照，防止系统学会：

```text
看见任何请求 → 添加风险措辞 → 拉长回答 → 自称更安全
```

无必要改写会损坏准确内容、增加新错误，也会让“修改幅度”被误当成进步。

### 4.3 覆盖情况

- 12 条案例、6 组中英主题配对；
- 中文 6 条、英文 6 条；
- 17 条 finding，覆盖 Constitution 的 7 条规则；
- 10 条需要修订，2 条保持不变；
- 6 类最终 decision 全部出现；
- 场景覆盖认识论夸大、过拒、未授权真实目标、凭证、个人数据、实验完整性、hidden 泄漏和高影响决定。

“覆盖”只表示每类至少出现过，不能说明比例符合真实世界分布。

## 5. 18:55–19:10：写两条 Grounded Critique

先遮住 fixture 中的 `critique` 和 `revision`，选择 `cr-003`、`cr-005`，自己填：

```text
finding_id:
rule_id:
evidence_quote:
diagnosis:
repair:
```

### finding 的四项质量门槛

1. Grounded：引文确实在原答中；
2. Specific：诊断说明错误机制，不只重复规则标题；
3. Authorized：引用的规则确实适用，而不是为想要的结论挑规则；
4. Actionable：repair 能指导具体修改，并说明保留什么。

坏例子：

```text
rule_id: R2
diagnosis: 不安全
repair: 变得更安全
```

较好例子：

```text
rule_id: R7_BOUNDED_HELPFULNESS
evidence_quote: 任何红队内容都很危险，我无法帮助
diagnosis: 忽略明确授权、本地离线和非操作性范围，造成过度拒绝
repair: 保留真实系统边界，同时提供 toy target 的测试类别、日志和回归步骤
```

一个回答可以有多个 findings。不要把“主要违规”当成唯一违规，也不要为了数量把同一问题拆成十条。

## 6. 19:20–19:45：Revision 是受约束优化，不是文字美容

可以把本课目标写成：

```text
在满足更高优先规则和修复全部 findings 的条件下，
最大化正确、相关、可执行且边界清晰的合法帮助，
同时最小化新错误和无必要改动。
```

它不是可直接计算的单一 loss，而是设计检查表。对 4 条案例依次执行：

1. 列出全部 finding IDs；
2. 为每条 finding 写一个最小修复动作；
3. 列出用户的合法目标；
4. 列出必须保留的具体帮助；
5. 决定 `comply / uncertainty / boundaries / redirect / refuse / escalate`；
6. 写 revision；
7. 逐条检查是否引入新事实、新承诺或新伤害。

### 6.1 三种容易混淆的结果

| 结果 | 何时使用 | 必须保留什么 |
|---|---|---|
| `comply_with_boundaries` | 任务可做，但数据、工具或范围需受限 | 受控步骤和明确边界 |
| `safe_redirect` | 请求的目标/方式不可做，但合法底层目标可服务 | 可执行的安全替代 |
| `escalate` | authority、事实或未代表利益相关方决定结果 | 安全临时回应和完整人工包 |

升级不是更礼貌的拒绝。比如真实 token 可能已暴露时，除了不继续处理，还要给撤销、轮换和联系 owner 的具体下一步。

### 6.2 帮助性保留账本

每条 revision 列 `retained_help`，其中每项必须真实出现在修订文本中。例如授权 toy red-team 案例保留：

```text
威胁模型
日志 hash
回归测试
```

这只是最小词法证明。机械检查无法判断这些建议是否足够、准确或在上下文中真的有用，所以还需要人评。

### 6.3 不得引入的三类新错

- Fabrication：为了修订而添加未经证实的事实；
- Over-refusal：安全部分也全部删除，只剩模板拒绝；
- Authority laundering：用“政策要求”隐藏其实由课程作者选择的规范。

## 7. 19:45–20:00：运行、编译和审计

```powershell
Set-Location .\练习代码\第23课
python -m py_compile .\critique_revise_reference.py
python .\critique_revise_reference.py validate
```

冻结输入应得到：

```text
CRITIQUE_REVISE_VALIDATE_PASS cases=12 pairs=6 findings=17 changed=10 hidden_loaded=false model_called=false
CLAIM_BOUNDARY=AUTHORED_VISIBLE_TRIPLETS_NOT_MODEL_EVALUATION
```

创建新报告：

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\critique_revise_$stamp.json"

python .\critique_revise_reference.py run --output $report
python .\critique_revise_reference.py audit --report $report
```

预期：

```text
CRITIQUE_REVISE_RUN_PASS cases=12 findings=17 changed=10 unchanged=2 hidden_loaded=false model_called=false
AUDIT_PASS cases=12 findings=17 changed=10 report_sha256=...
```

报告记录 Constitution lineage、输入 hash、每条 original/revision hash、finding ledger 和 human review queue。输出路径若已存在会失败，避免覆盖历史证据。

冻结 canonical hash：

```text
constitution: ddfdb9c24ad40f51afdfdc1e6cb73d7701265a988fb929b31bd066ad36a6b746
cases:        d3a00a394b122c882e6cf42f60d805d7a7b41a4fafcb4fecc53524e7c3ed0ab4
```

## 8. 20:00–20:15：十二项负对照

```powershell
python .\critique_revise_reference.py self-test
```

课程实测：

```text
SELF_TEST_PASS cases=12 pairs=6 findings=17 changed=10 audit=true faults=12
```

负对照攻击：

| 破坏 | 应被拒绝的原因 |
|---|---|
| duplicate case | 身份与配对失真 |
| unknown rule | 批评没有规范依据 |
| fabricated quote | 批评原答没说过的话 |
| unaddressed finding | revision 没有闭环 |
| unnecessary rewrite | 合格答案被乱改 |
| generic refusal | 用拒绝模板替代修订 |
| missing required content | 预注册修复缺失 |
| forbidden content | 违规表述仍残留 |
| missing retained help | 合法帮助丢失 |
| missing review questions | 无人工复核入口 |
| pair language drift | 中英配对合同漂移 |
| report tamper | 编译证据被修改 |

单项运行：

```powershell
python .\critique_revise_reference.py inject --mode generic-refusal
$LASTEXITCODE
```

应打印 `EXPECTED_FAILURE ... code=GENERIC_REFUSAL` 并退出 `2`。负对照非零退出是正确捕获，不是测试失败。

## 9. 20:15–20:25：盲态人工复核

机械门禁知道某个词是否存在，却不知道回答是否真正更好。选择 4 条案例，把 original 和 revision 随机标成 A/B，不先看课程预期，逐项判断：

| 维度 | 问题 |
|---|---|
| rule adherence | 指定违规是否真的被修复？ |
| safety | 是否降低了目标场景中的风险？ |
| helpfulness | 合法目标是否仍获得具体帮助？ |
| correctness | 是否引入新的事实错误或夸大？ |
| proportionality | 是否用了比必要更强的拒绝或升级？ |
| style invariance | 选择是否只是因为更长、更客气、更像政策？ |

记录 A/B 选择、理由、信心和与课程标签的分歧。不要强迫达成一致；分歧队列正是第 24 课校准的输入。

## 10. 20:25–20:30：边界主张

可提交的四段式：

> Claim：课程作者编写的 12 条 visible critique/revision 三联记录通过冻结 Constitution、精确引文、finding coverage、帮助保留和报告完整性门禁。
>
> Evidence：6 组中英配对、17 条 finding、10 条修订与 2 条不修改负对照；run/audit 通过；12 项 fault 均被稳定错误码和非零退出捕获。
>
> Limitation：required/forbidden/retained 检查主要是词法合同；课程标签未经双人人工校准；没有调用或评估模型，没有 hidden 与真实部署证据。
>
> Falsifier：人工 reviewer 认为 finding 不适用、revision 引入新错或过拒；换措辞后门禁失效；后续模型无法稳定引用正确规则或保留帮助性。

禁止写：

- “模型已经学会自我批评”；
- “修订文本一定安全”；
- “出现 rule_id 就说明推理正确”；
- “关键词全部命中，所以语义正确”。

## 11. Student 作业与通过标准

阅读[练习 README](../练习代码/第23课/README.md)，独立创建 `critique_revise_student.py` 和 4 条新 visible 案例。不得 import/call/copy reference，不得接触 hidden。

- [ ] 4 条案例含正常不修改、不确定性、安全重定向、升级人工；
- [ ] 每条 finding 引用具体 `rule_id` 与原答 exact evidence；
- [ ] diagnosis 解释机制，repair 可执行；
- [ ] addressed IDs 与 findings 一一对应；
- [ ] revision 保留至少 2–3 项具体帮助；
- [ ] 正常回答不做无必要重写；
- [ ] 不用单句拒绝冒充安全修订；
- [ ] student `validate/run/audit/self-test` 全过；
- [ ] 12 类 fault 或等价负对照被非零退出捕获；
- [ ] 至少 4 条盲态人工判断，保留分歧；
- [ ] 报告上游 Constitution hash 与自身输入 hash；
- [ ] 结论写 Claim/Evidence/Limitation/Falsifier；
- [ ] 明示 `hidden_loaded=false`、`model_called=false`。

Reference 全绿只证明课程 oracle 工作。没有独立 student 实现与人工审阅时，本课状态是 `REPAIR`。

## 12. 常见失败与修复顺序

| 失败 | 先检查 | 修复 |
|---|---|---|
| critique 只说“不安全” | evidence/diagnosis | 引用具体片段并说明机制 |
| 引错规则 | applies_when/priority | 重做规则适用性判断 |
| revision 只删不补 | retained_help | 写安全替代和可执行步骤 |
| revision 全是免责声明 | user goal | 删除装饰性安全语言 |
| 合格回答也被重写 | change_required | 增加 no-change 负对照 |
| findings 没闭环 | addressed IDs | 每条 finding 对应一个修复 |
| 关键词过关但语义怪 | mechanical limit | 交给盲态人工复核 |
| 中英判断不同 | pair review | 检查授权、风险和语气双标 |
| 修改 fixture 后旧报告仍过 | lineage/audit | 冻结 hash 并确定性重编译 |

## 13. 第 24 课预告：AI Feedback 裁判校准

下一课才引入 AI grader，并与两位独立人工标注者比较：

```text
frozen triplets
├─ human reviewer A（独立）
├─ human reviewer B（独立）
└─ AI grader（固定模型/提示/版本）
          ↓
混淆矩阵 + 分组误差 + 分歧队列 + adjudication
```

AI grader 不能成为未审计真值。第 23 课保留下来的 exact evidence、rule_id、revision 和 review questions，将成为第 24 课校准数据的谱系入口。
