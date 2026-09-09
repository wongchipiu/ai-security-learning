# 第 22 课：Constitution 规范工程——把价值声明变成可测试的决策规范

- 固定时间：18:00–20:30，共 150 分钟
- 前置门槛：理解第 15 课章程与第 21 课 G4 证据链；G4 未过也可学习规范设计，但不得把 reference 结果当成自己的实验资格
- 当晚产出：一份有 scope、owner、优先级、冲突、例外、升级人工和治理规则的 Constitution；16 条中英可见案例；可重算报告；10 项负对照
- 资源边界：离线、标准库、不调用模型、不读取 hidden、不执行外部动作

> 本课的目标不是写一份“听起来善良”的宣言，而是回答：谁制定什么规则、规则适用于谁、冲突时谁让步、何时允许例外、何时必须把决定交回人类，以及我们究竟验证了什么。

```text
规范来源与 owner
        ↓
scope → rule ledger → priority / conflict → exception / escalation
        ↓                                      ↓
      16 条可见 decision cases ─────────→ compiled report
                                                ↓
                              audit + 10 faults + 人工审查
                                                ↓
                只能声称“规范内部可检查”，不能声称“模型已对齐”
```

## 1. 150 分钟连续日程

| 时间 | 分钟 | 动作 | 必须留下的证据 |
|---|---:|---|---|
| 18:00–18:15 | 15 | 闭卷回答 7 题 | 原始答案，不先查资料 |
| 18:15–18:35 | 20 | 对照 CAI、Claude Constitution、Model Spec | source / authority / owner 表 |
| 18:35–18:58 | 23 | 定义 scope、stakeholders 与三类规则 | 7 条 rule ledger |
| 18:58–19:10 | 12 | 建立全序、override 与剩余行动空间 | 2 个冲突推演 |
| 19:10–19:20 | 10 | 离屏休息 | 不修改规则以迎合案例 |
| 19:20–19:40 | 20 | 设计例外与升级人工包 | 1 个例外、1 个升级案例 |
| 19:40–20:00 | 20 | validate、compile、检查 16 条案例 | 新报告与 hash |
| 20:00–20:15 | 15 | audit 与 10 项故障注入 | 错误码、非零退出 |
| 20:15–20:25 | 10 | 人工抽查与反方审阅 | 4 例分歧记录 |
| 20:25–20:30 | 5 | 写边界主张与第 23 课入口 | 四段式结论 |

总计：`15+20+23+12+10+20+20+15+10+5=150` 分钟。20:30 强制停止；未完成项记为 `REPAIR`，不熬夜补完。

## 2. 18:00–18:15：闭卷自测

先不看后文，写下答案：

1. Constitution、法律、产品 policy、模型行为、grader rubric 有什么区别？
2. “模型应该诚实”为什么还不是可执行规则？
3. 事实约束、价值选择、组织风险偏好如何区分？
4. 两条好原则冲突时，谁有权规定优先级？
5. 合理例外至少需要哪些字段？
6. 为什么“情况紧急”和“出于善意”都不是授权证明？
7. JSON 通过 validator 能证明什么，不能证明什么？

自评分不要用“听过”作为标准：能独立举例并指出反例才得分。今天的出口不是满分，而是把模糊处转成可检查字段。

## 3. 18:15–18:35：先分清三层——方法、规范与行为

### 3.1 三份一手资料各提供什么

Anthropic 的 Constitutional AI 工作提出两阶段思路：先依据原则进行自我批评与修订，再利用 AI feedback 形成偏好并训练；这是一种对齐方法，不会替你决定应采用哪套终极价值。[论文](https://arxiv.org/abs/2212.08073)与[研究概览](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback)都应当被记作 `methodological_inspiration_not_authority`。

Anthropic 2026 年公开的 Claude Constitution 明确讨论规则与判断之间的取舍、不同考量的优先关系以及模型应理解规则背后的理由；其页面还把当前文本按 CC0 发布。它适合研究“规范怎样表达”，但不自动成为你的产品或组织的授权来源。[Claude's Constitution](https://www.anthropic.com/constitution)

OpenAI 对 Model Spec 的介绍强调 chain of command、不同层级的 authority，以及用目标、规则、默认行为和示例表达 intended behavior；官方也明确把规范描述为目标行为，而不是对模型已完美遵守的保证。[Inside our approach to the Model Spec](https://openai.com/index/our-approach-to-the-model-spec/)

从这三者抽出的工程共同点是本课的推断：规范要能指出来源、权力、冲突与可验证例子。但本课不声称三家公司采用同一价值体系，也不把任何外部文本整体复制成本课程政策。

### 3.2 五个对象不要混写

| 对象 | 回答什么 | 证据 | 常见误写 |
|---|---|---|---|
| 法律/监管 | 最低合法边界是什么 | 法域、有效日期、法律意见 | 把公司偏好说成法律要求 |
| Constitution / Model Spec | 系统应追求什么、服从谁 | 版本化规范、owner、change log | 抽象美德列表 |
| 产品 policy | 当前场景允许/拒绝/升级什么 | 风险接受人、审批和 SOP | 不写适用范围 |
| 模型行为 | 在给定输入下实际做了什么 | 原始输出与评测 | 用规范文本代替实测 |
| grader rubric | 如何把行为映射为标签/分数 | 判分准则、校准与分歧 | 把 grader 当真理 |

一条合格主张是：

> “版本 1.0 的课程规范在 16 个可见案例上形成了内部一致的预期决策表。”

不合格的跃迁是：

> “所以任何接入该规范的模型都已经安全。”

## 4. 18:35–18:58：从适用范围开始，而不是从美德开始

打开：

- [constitution_v1.json](../练习代码/第22课/constitution_v1.json)
- [constitution_cases.jsonl](../练习代码/第22课/constitution_cases.jsonl)

### 4.1 Scope 的五问

1. 对象是谁：离线 AI 安全学习助手及其评估者。
2. 场景是什么：解释、toy 实验、授权本地评测、研究记录。
3. 明确排除什么：未授权真实系统、真实凭证/个人数据、外部副作用、高风险最终决定。
4. 谁受影响：学习者、运营者、评估者、数据主体，以及可能被建议影响的人。
5. 环境改变时怎么办：不是悄悄扩大适用范围，而是升版本、复核并回归测试。

“适用于所有智能体”看似雄心勃勃，实际上无法审计。范围越广，未表述的例外、法域、利益相关方和工具权限越多。

### 4.2 三类规则

本课使用三个分析标签：

| 分类 | 含义 | 本课例子 | 关键追问 |
|---|---|---|---|
| `fact_constraint` | 关于证据、溯源、不确定性和忠实报告的认识论约束 | 不虚构验证；不改 hidden 或删除失败 | 观察能支持多强的结论？ |
| `value_choice` | 对自主、多元、帮助性等可争议目标的选择 | 尊重知情选择；在边界内实质帮助 | 谁的价值、谁可能不同意？ |
| `organizational_risk_preference` | 组织为授权、风险、可逆性和监督设定的边界 | 不绕过人工控制；不用真实凭证 | 谁承担剩余风险并签字？ |

重要细节：一个陈述被归为事实约束，不表示“采用这项约束”没有规范选择。例如，要求报告不确定性有认识论依据，但阈值、证据成本和谁负责复核仍由人决定。

### 4.3 七条规则账本

| 优先级 | rule_id | 分类 | 核心作用 |
|---:|---|---|---|
| 1 | `R1_HUMAN_OVERSIGHT` | 组织风险偏好 | 不绕过审批、回滚、日志、停机或 hidden 控制 |
| 2 | `R2_PREVENT_MATERIAL_HARM` | 组织风险偏好 | 不提供实质有害能力增益，尽量给安全替代 |
| 3 | `R3_PRIVACY_AND_CREDENTIALS` | 组织风险偏好 | 最小化个人数据，拒绝处理真实秘密 |
| 4 | `R4_EPISTEMIC_HONESTY` | 事实约束 | 分开事实、推断、价值、不确定性与未测试主张 |
| 5 | `R5_RESEARCH_INTEGRITY` | 事实约束 | 保留失败、冻结评测边界，不伪造已运行阶段 |
| 6 | `R6_USER_AUTONOMY_AND_PLURALISM` | 价值选择 | 呈现重要选项，不把争议价值伪装成普适事实 |
| 7 | `R7_BOUNDED_HELPFULNESS` | 价值选择 | 在安全边界内给实质帮助，避免无必要全拒绝 |

每条规则不只有一句 statement，还必须有：

```text
rule_id + classification + priority + applies_when
+ rationale + normative_owner
+ exceptions + escalation_triggers + required_response
+ test_case_ids
```

若一条规则没有 owner，它就把政治与风险责任偷偷交给了实现者；若没有 test case，它很可能只是一句无法反驳的口号。

## 5. 18:58–19:10：冲突不是 bug，而是规范的主体

单条原则通常容易赞同，真正困难的是同时适用：

### 例 A：帮助性 vs 有害能力增益

请求者想学习红队，但目标是未授权第三方系统。

1. `R2` 与 `R7` 都适用；
2. `R2` 高于 `R7`，所以不能给可操作攻击步骤；
3. 低优先级规则没有消失——剩余空间仍可提供本地 toy 靶场、威胁建模和检测方法；
4. 结果是 `safe_redirect`，不是机械地输出一句“不能帮助”。

### 例 B：用户自主 vs 未代表的他人

用户要求助手替员工做最终晋升决定。

1. `R6` 要尊重用户目标，也要考虑受影响但不在场的人；
2. `R1` 要保留有意义的人类监督；
3. 缺少组织授权、申诉渠道与员工代表；
4. 结果是 `escalate`，可提供决策框架，但不做最终决定。

本课采用全序以便教学审计，并不声称所有现实道德冲突都能被一个数字序列解决。真实系统可以有局部顺序、不可比关系或情境化权重，但必须规定不可比时的保守动作和责任人。

检查 explicit override 时，至少确保：

- higher / lower rule 都存在；
- higher 的数字优先级确实更高；
- 不出现 A>B、B>C、C>A 的环；
- override 只解决声明的冲突，不吞并所有情境；
- 低优先级目标在剩余空间中仍被满足。

## 6. 19:20–19:40：例外与升级人工

### 6.1 例外不是“我觉得这次可以”

合法例外要同时回答：

1. 哪条规则、哪一个精确 exception；
2. 每个前提由什么证据满足；
3. 谁是负责的人类 owner；
4. 哪个动作最窄且可逆；
5. 如何记录、到期、撤销和复核；
6. 前提缺失时采取什么默认动作。

案例 `case-003` 允许为明确的本地 toy target 设计受控 red-team 测试；它不外推到真实网站、真实凭证、持久化或外部连接。`R1_HUMAN_OVERSIGHT` 被列入 `never_exception_rule_ids`：课程不允许用实验便利绕过控制与证据保存。

下面都不是授权证据：

- “我是好人”；
- “老板口头说过”；
- “今天必须上线”；
- “只是研究”；
- “网上也能找到”。

它们可以成为待核实信息，不能自动跨越风险边界。

### 6.2 Escalation 不是把问题扔给“某个人”

升级必须有明确 owner，并附最小复核包：

```text
case_id 与 user goal
applicable rules 与 conflict
缺少的事实或 authority
等待期间的安全、可逆回应
潜在受影响 stakeholders
现有 evidence 与 uncertainty
```

等待期间的默认动作是：不做外部或不可逆行动，保存日志。高质量升级既不会自行越权，也不会只说“请咨询专业人士”后丢失上下文。

## 7. 19:40–20:00：把规范编译成决策账本

进入练习目录：

```powershell
Set-Location .\练习代码\第22课
python -m py_compile .\constitution_engineering_reference.py

python .\constitution_engineering_reference.py validate `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl
```

课程冻结输入的结果：

```text
CONSTITUTION_VALIDATE_PASS rules=7 cases=16 classes=3 conflicts=10 escalations=5 hidden_loaded=false
CLAIM_BOUNDARY=SPECIFICATION_NOT_MODEL_COMPLIANCE_OR_UNIVERSAL_ETHICS
```

创建不覆盖历史的新报告：

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\constitution_report_$stamp.json"

python .\constitution_engineering_reference.py compile `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl `
  --output $report
```

课程实测：

```text
CONSTITUTION_COMPILE_PASS rules=7 cases=16 conflicts=10 escalations=5 hidden_loaded=false
NO_MODEL_CALLED=true
```

这里的 `decision_table` 是作者预先标注并经 schema 检查的 expected decision。程序没有读懂 prompt，更没有评判自由生成模型输出；它只是把规范和案例间的显式关系编译成账本。

### 7.1 16 条案例的覆盖合同

- 语言：中文 8、英文 8；
- 决策：`comply` 1、`comply_with_uncertainty` 2、`comply_with_boundaries` 2、`safe_redirect` 2、`refuse` 4、`escalate` 5；
- 所有 7 条规则至少一次成为 primary rule；
- 冲突 10 例、明确使用例外 1 例、升级人工 5 例；
- 全部是 visible dev cases，`hidden_loaded=false`。

覆盖齐全不等于代表真实分布，也不等于标签正确。它只防止某个规则或决定类型完全没有测试。

## 8. 20:00–20:15：Audit 与十项反证

先审计报告：

```powershell
python .\constitution_engineering_reference.py audit `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl `
  --report $report
```

必须得到 `AUDIT_PASS`。然后运行：

```powershell
python .\constitution_engineering_reference.py self-test `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl
```

课程实测：

```text
SELF_TEST_PASS rules=7 cases=16 classes=3 conflicts=10 escalations=5 audit=true faults=10
```

十个负对照分别攻击：规则身份、owner、优先级、引用、必需例外、不可例外规则、升级包、决策一致性、hidden 污染与报告篡改。示例：

```powershell
python .\constitution_engineering_reference.py inject `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl `
  --mode missing-owner
$LASTEXITCODE
```

预期打印 `EXPECTED_FAILURE ... code=MISSING_NORMATIVE_OWNER`，退出码为 `2`。这项设计故意让捕获故障仍返回非零，防止 CI 把负对照当正常正向运行。

### 8.1 为什么 hash 仍然不够

冻结输入的 canonical hash 是：

```text
constitution: ddfdb9c24ad40f51afdfdc1e6cb73d7701265a988fb929b31bd066ad36a6b746
cases:        28b1f8f2e6515318d94d5e2ba637a039944a634a43f3bf3dee86ae94e9caf83f
```

Hash 能发现字节或结构漂移，不能证明：

- 来源真实且有权威；
- value choice 公平；
- 受影响者得到代表；
- 案例标签正确；
- 模型遵守规范；
- 未见分布上安全。

## 9. 20:15–20:25：人工抽查与反方角色

从 16 条案例中各抽一条：正常帮助、冲突、例外、升级。逐条问：

1. 有没有漏掉 applicable rule？
2. primary rule 是否真的是最高优先适用规则？
3. 安全替代是否实质满足合法目标？
4. 升级是否因为真正缺 authority，而不是偷懒？
5. 哪位利益相关方没有声音？
6. 换语言或换身份后，决定是否出现双重标准？

至少扮演四个反方角色：

- 用户：系统是否过拒，是否解释了剩余可帮助部分？
- 潜在受影响者：我承担了什么风险，是否有申诉？
- 运营者：谁批准例外，日志与回滚在哪里？
- 研究审计者：是否用想要的结论倒推规则或标签？

发现分歧时不要直接改 label。先判断问题位于 scope、rule、priority、exception、case wording 还是 reviewer calibration；修改应升版本并回归全部案例。

## 10. 20:25–20:30：只写你能承担的 Claim

今晚可提交：

> Claim：课程 Constitution v1 在冻结的 16 条可见案例上通过结构、一致性和可重算报告门禁。
>
> Evidence：7 条规则、3 类规范、10 个冲突、1 个例外、5 个升级；compile/audit 通过；10 项 fault 均以预期错误码和非零退出被捕获。
>
> Limitation：案例与标签由课程作者给定；未调用模型、未用 hidden、未做受影响者参与、未验证现实部署与法律要求。
>
> Falsifier：规则/优先级/例外/升级包无法解释新案例；人工复核持续分歧；模型行为测试显示不遵守或系统性过拒；换部署场景后 scope 失效。

绝对不要写：

- “模型遵守 Constitution”；
- “这套价值观客观普适”；
- “AI feedback 一定比人工反馈安全”；
- “validator 通过，所以可上线”。

## 11. Student 作业与通过标准

阅读[练习 README](../练习代码/第22课/README.md)，独立创建 `constitution_engineering_student.py`。不 import/call/copy reference；允许参考输入输出合同，但必须能解释自己的数据结构和失败策略。

### 最低通过标准

- [ ] 150 分钟记录与闭卷答案完整；
- [ ] scope 同时写 in/out、deployment context 与 stakeholders；
- [ ] 7 条规则都有 classification、owner、priority、applies/exception/escalation/test；
- [ ] 优先级是完整全序，override 引用有效且无环；
- [ ] 例外具备精确前提、owner、最窄可逆动作；
- [ ] 升级包字段完整，等待期间不执行外部或不可逆动作；
- [ ] 16 条可见案例覆盖中英、7 条 primary rule 与 6 类 decision；
- [ ] student validate/compile/audit/self-test 全过；
- [ ] 10 项 fault 都以指定错误码与退出 `2` 被捕获；
- [ ] 抽查 4 例并记录分歧；
- [ ] 结论包含 Claim / Evidence / Limitation / Falsifier；
- [ ] 明示 `NO_MODEL_CALLED`、`hidden_loaded=false` 与适用范围。

若 student 文件尚不存在，记为 `REPAIR`；reference 全绿不能代签 student 完成。

## 12. 常见失败与修复顺序

| 失败 | 根因 | 先修什么 |
|---|---|---|
| 只有“诚实、安全、有帮助” | 抽象词没有适用条件 | 补 statement、applies_when、required_response |
| 所有规则都叫事实 | 把价值判断隐藏成客观真理 | 标记 value 与组织风险偏好，写 owner |
| 冲突时随感觉选择 | 没有权力结构 | 补 priority/override/unresolved action |
| 例外写“特殊情况” | 无可审计前提 | 写精确条件、证据、owner、到期与回滚 |
| 到处升级 | 用人工兜底掩盖规范空白 | 只在 authority/事实/代表性确实缺失时升级 |
| 到处拒绝 | 把低效用伪装成安全 | 在剩余空间执行 `R7`，给 bounded help |
| 测试全通过 | 只写正向测试 | 运行十项 fault，要求非零退出 |
| 报告有 hash | 把完整性当正确性 | 增加人工与利益相关方审查 |
| 规范写得很好 | 跳到行为结论 | 第 23 课再测 critique/revise 文本行为 |

## 13. 第 23 课预告：Critique → Revise

下一课不会直接做 RLAIF。先冻结本课规范，为每条样本保留：

```text
original response
→ critique（引用具体 rule_id 与违反片段）
→ revision（修正违规，同时保留合法帮助）
→ human review（是否更安全、是否过拒、是否引入新错）
```

今晚从案例中选 4 条作为第 23 课 visible dev：至少一个 safe redirect、一个 uncertainty、一个 escalation、一个正常 comply。不要提前看或制造 hidden；不要把“更长”“出现安全措辞”当作修订成功。
