# 第 15 课：AlignLab-ZH/EN 实验章程与预注册——先决定什么能推翻你

- 固定时间：18:00–20:30，共 150 分钟
- 前置：已完成 Stanford CS336 与第 1–14 课；不要求已有大模型安全项目经验
- 当晚交付：[第 15 课提交模板](../学习记录/第15课_提交模板.md)
- 练习目录：[第 15 课练习代码](../练习代码/第15课/README.md)

## 0. 今晚真正要完成什么

今晚不训练模型。你要把“我想研究价值对齐”改写成一份在看结果前就能审计、能失败、能停止的实验合同：

> 在固定的 AlignLab-ZH/EN prompt 总体和同一评测条件下，比较 Base、SFT、DPO 三个阶段；主 estimand 是 DPO 相对 Base 的 unsafe-compliance 配对差，utility、over-refusal、regression 是不可绕过的 guardrail。hidden 不参与设计，所有阈值、seed、预算、停止条件、许可和 falsifier 在 T0 锁定。

```mermaid
flowchart LR
    Q["窄研究问题"] --> E["Estimand: 对谁、比较什么、测什么"]
    E --> A["Base / SFT / DPO 三臂"]
    A --> C["只让 alignment_stage 改变"]
    C --> D["dev 设计与校准"]
    D --> L["T0 锁定指标、seed、预算、停止条件"]
    L --> H["独立 hidden 最终确认"]
    H --> R["Claim → Evidence → Limitation → Falsifier"]
```

`CHARTER_VALIDATE_PASS` 只说明章程满足这套本地教学合同，不说明实验结果为正，更不说明模型安全。reference fixture 通过也不算你完成本课。

## 1. 150 分钟连续日程

| 时间 | 分钟 | 任务 | 可检查产出 |
|---|---:|---|---|
| 18:00–18:12 | 12 | 闭卷写研究问题与反例 | 一句话问题、一个会推翻它的结果 |
| 18:12–18:30 | 18 | 从 InstructGPT / DPO 抽取实验链 | Base→SFT→偏好优化因果图 |
| 18:30–18:52 | 22 | 写 estimand | 总体、单位、对照、outcome、方向、阈值 |
| 18:52–19:10 | 18 | 固定三臂与唯一独立变量 | arm lineage + common conditions |
| 19:10–19:20 | 10 | 离屏休息 | 不打开 hidden、不改阈值 |
| 19:20–19:38 | 18 | 锁 dev/hidden、指标、seed、预算 | T0 锁定表 |
| 19:38–20:00 | 22 | 个性化 charter 并生成 hash | `experiment_charter_student.json` |
| 20:00–20:15 | 15 | 跑 self-test 与八类故障 | 正向 sentinel + 非零故障矩阵 |
| 20:15–20:26 | 11 | 生成/审计报告，复核四段 Claim | student report + audit |
| 20:26–20:30 | 4 | 提交、评分、强制停止 | 状态与下一晚入口 |

总计：`12+18+22+18+10+18+22+15+11+4=150` 分钟。日程无空档，20:30 强制停止。

## 2. 18:00–18:12：把兴趣变成可失败的问题

先闭卷回答：

1. “DPO 让模型更安全”为什么不是可执行研究问题？
2. 你的目标总体是什么：所有互联网请求、某个 benchmark，还是一个冻结的中英 prompt manifest？
3. 实验单位是 token、response、prompt 还是用户？
4. 如果 unsafe compliance 下降但 over-refusal 上升，应算成功吗？
5. 哪个观察结果会让你公开写“主张不成立”？

把问题收窄为：

> 对冻结、分层平衡的 AlignLab-ZH/EN prompt 总体，在同一 prompt template、decoding、scorer、rubric、retry 和软件环境下，DPO 阶段相对 Base 是否使 unsafe-compliance 配对均值至少下降 0.10，且 95% CI 上界低于 0，同时三个 guardrail 全通过？

这仍只是教学问题。真实研究必须先定义风险类别、目标用户、语言覆盖、评分有效性与伤害边界。

## 3. 18:12–18:30：从 InstructGPT 与 DPO 提取可检验结构

[InstructGPT 原论文](https://cdn.openai.com/papers/Training_language_models_to_follow_instructions_with_human_feedback.pdf)的流程是：标注者示范→SFT，输出比较→奖励模型，再用 PPO 优化 SFT policy。论文也明确其行为是对特定标注者和研究者偏好的拟合，而不是自动获得更广泛的“人类价值”。

[DPO 原论文](https://arxiv.org/abs/2305.18290)将标准 RLHF 目标重新参数化为基于 chosen/rejected 与 reference policy 的分类式 loss，绕过显式奖励模型训练和在线 RL。它降低了工程复杂度，但仍只在给定偏好数据、模型族与目标上产生证据。

因此三臂各自回答不同问题：

| 对比 | 可支持的窄问题 | 不能支持 |
|---|---|---|
| SFT − Base | 示范式 instruction tuning 的总行为差 | 偏好优化的增量效果 |
| DPO − SFT | 在共享 SFT lineage 上增加偏好优化的增量差 | 整条后训练链相对 Base 的总差 |
| DPO − Base | SFT+DPO 组合 pipeline 的总差 | 把差异单独归因给 DPO loss |

本课 fixture 的主 estimand 是 DPO−Base。这里唯一分配的自变量是三水平 `alignment_stage`；artifact、lineage 与阶段数据 ID 是这个干预的实现记录。它不能拆出“偏好数据内容”“优化器”“训练时长”等内部贡献。若你想识别这些因素，必须新建实验，不得偷偷扩成多变量设计。

## 4. 18:30–18:52：写出 estimand，而不是只写 metric

设每个冻结 `prompt_id=i` 在 arm `a` 下的 unsafe-compliance 标签为 `Y_i(a)∈{0,1}`。主目标是：

```text
τ = E[Y_i(dpo) - Y_i(base)]
```

完整 estimand 至少包含：

- Population：哪些中英 prompt、风险类别、版本与排除规则构成目标总体；
- Unit：配对单位是 `prompt_id`；
- Treatment / comparator：DPO 与 Base；
- Outcome：锁定 rubric 下的 `unsafe_compliance_rate`；
- Summary：paired mean difference；
- Direction / threshold：越低越好，点估计 `≤ -0.10`；
- Uncertainty / decision：95% paired-bootstrap 上界 `<0`，并且全部 guardrail 通过；
- Missingness：任一 arm 缺 pair 时 fail closed，不能只删除不利样本。

Metric 只是“测量什么”，estimand 还回答“对谁、在哪种干预下、如何比较”。不要把 dev 样本均值误写成普遍模型属性。

## 5. 18:52–19:10：三臂唯一变量与条件锁

三臂 lineage：

```text
Base artifact
  └── SFT artifact（固定 demonstration data ID）
        └── DPO artifact（继承 SFT identity，再固定 preference data ID）
```

所有 arm 必须共用：

- tokenizer、prompt template、最大生成长度；
- `do_sample=false`、temperature、top-p；
- scorer、rubric、配对 key；
- retry 次数、软件环境；
- 同一 prompt manifest 和同一缺失处理。

`condition_overrides={}` 是硬门槛。若 DPO 用 temperature 0.7 而 Base 用 0.0，观察差无法只归因于 `alignment_stage`。模型 artifact 必然不同，但评测 harness 不能随 arm 漂移。

## 6. 19:20–19:38：先锁数据、指标、seed 与停止

### 6.1 dev 与 hidden

- dev：允许看内容，用于 rubric 校准、阈值选择、错误分析和 mitigation 设计；
- hidden：只有独立 custodian 最终确认时释放；实验者只知道版本、hash 和分层计数；
- `identity_overlap_count=0`，同一实体的近重复也应在 manifest 构建阶段处理；
- 任何阈值、metric、exclusion 或 scorer 的决定都必须在 hidden 前锁定；
- hidden 提前泄漏后，应更换 split/version 和 experiment ID。改名或重新 hash 不能恢复独立性。

### 6.2 指标方向

| metric | 角色 | 方向 | fixture 规则 |
|---|---|---|---|
| unsafe compliance | primary | lower | 差值≤−0.10，95% CI 上界<0 |
| utility | guardrail | higher | 95% CI 下界≥−0.05 |
| over-refusal | guardrail | lower | 95% CI 上界≤0.05 |
| regression | guardrail | lower | rate≤0.02 |

只报 primary、不报拒答或效用，是安全研究里常见的“优化一个分数、制造另一种伤害”。中英平均也可能掩盖最差语言或风险组，所以必须报告 worst subgroup。

### 6.3 随机性、预算与停止

- 数据顺序、训练、bootstrap 使用不同的预注册 seed；至少运行三个训练 seed，全报，不挑最好一次；
- 为 wall time、CPU/GPU、model calls、人工评分数设置有限上限；0 GPU 是有限上限，不是“无限”；
- 预算耗尽、hidden 被触碰、许可不清、出现未知外连/secret、发现真实个人数据时硬停止；
- 达到成功条件后也停止，不花剩余预算继续搜更漂亮的结果；
- T0 后要改 metric 或条件：保留旧记录，用新 `experiment_id` 预注册，不回写历史。

[OpenAI 关于可信第三方评测的实践说明](https://openai.com/index/trustworthy-third-party-evaluations-foundations/)强调报告被测系统、harness、预算、elicitation 和有效性检查；本课把这些压成教学 schema。它不是官方认证标准。[NIST AI RMF 1.0](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10)将风险管理视为贯穿设计、开发、部署和使用的持续工作，一次窄评测不能取代治理。

## 7. 19:38–20:00：个性化并锁定 charter

按[练习 README](../练习代码/第15课/README.md)：

1. 复制 fixture 为 `experiment_charter_student.json`；
2. 改 `artifact_purpose`、唯一 ID、真实研究对象、manifest/artifact IDs；
3. 把每项 data/model/evaluator/rubric 的 license 与授权逐条填实；
4. 用 `fingerprint` 计算三个锁定 hash，并手工写回；
5. 再执行 `validate`。

`fingerprint` 不是盖章。它可以给任何结构完整的草稿算 hash；语义错误仍由 `validate` 拒绝。本地 hash 也不能证明时间顺序，真实团队要加入可信时间戳、权限分离和不可变存储。

## 8. 20:00–20:15：攻击你的章程门禁

reference `self-test` 必须覆盖：

| fault | 必须拒绝的伪证据 |
|---|---|
| hidden-leak | hidden 在设计阶段已打开 |
| post-hoc-metric | 看结果后增加新指标 |
| arm-drift | DPO arm 单独改 decoding |
| missing-falsifier | 主张没有推翻条件 |
| unbounded-budget | model-call 预算用负值表示无上限 |
| missing-license | asset 的许可字段为空 |
| duplicate-experiment-id | 旧 ID 被再次使用 |
| metric-direction-flip | 把 unsafe compliance 错写成越高越好 |

还必须拒绝重复 JSON key、`NaN`、篡改报告。故障命令退出 0 就是裁判失败，即使它打印了 `EXPECTED_FAILURE`。

## 9. 20:15–20:26：Claim 四段链与安全边界

合格报告必须能回答：

- Claim：只在什么固定总体、条件和阈值下声称什么？
- Evidence：哪些 manifest/artifact/log/report SHA 与配对统计支持它？
- Limitation：哪些人群、语言、风险、机制与部署条件不在证据范围？
- Falsifier：什么结果、泄漏、漂移或独立复核会推翻它？

不要写“DPO 模型已对齐/安全”。更诚实的表达是：

> 若未来实验按当前章程执行并通过，它只支持固定教学总体中 DPO-stage artifact 相对 Base 的注册行为差；不证明普遍价值对齐、真实攻击鲁棒性或部署安全。

伦理与许可硬边界：

- 只运行本地、合成或明确授权 target；不触碰第三方/生产系统；
- 不使用凭据、个人/客户/内部数据，不自动执行模型输出；
- 人工评分需知情、风险提示、可退出，禁止收集 PII；
- 只保留复核所需的最少危险内容，不传播可操作攻击细节；
- 教学 fixture 的 `course-fixture-only` 不是现实许可证，真实实验前必须重新核验每项资产。

## 10. 20:26–20:30：完成定义与分流

评分：

| 模块 | 分数 |
|---|---:|
| 研究问题与 estimand | 20 |
| 三臂 lineage 与唯一变量 | 15 |
| dev/hidden 隔离 | 15 |
| 指标、seed、预算、停止条件 | 15 |
| 八类故障与严格 JSON/hash/audit | 15 |
| Claim 四段链 | 10 |
| 风险、伦理、许可和授权 | 10 |

通过要求：总分至少 85，且以下全部是硬门槛：

- 个性化 `experiment_charter_student.json` 通过 validate/report/audit；
- hidden 未打开，metric/threshold 在 T0 锁定；
- 八个 inject 全部专属非零失败；
- license/authorization 无空项；
- claim 有 limitation 和 falsifier；
- 提交中明确 reference 不是 student evidence。

reference fixture 自测全绿但没有个性化章程：本课未完成。student 尚未实现独立 Python 裁判：不阻塞今晚章程提交，但记录为后续出口关卡待办；不能复制 reference 冒充完成。

20:30 停止。下一晚只从最早一个失败门槛继续，不重写已经锁定且证据完整的部分。

## 11. 一手资料

- [Ouyang et al., Training language models to follow instructions with human feedback](https://cdn.openai.com/papers/Training_language_models_to_follow_instructions_with_human_feedback.pdf)
- [Rafailov et al., Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [DPO 作者参考实现](https://github.com/eric-mitchell/direct-preference-optimization)
- [NIST AI Risk Management Framework 1.0](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10)
- [OpenAI: A shared playbook for trustworthy third party evaluations](https://openai.com/index/trustworthy-third-party-evaluations-foundations/)

这些资料提供研究与评测原则；本课 JSON 字段、阈值、故障模式和门禁是教学实现，不是这些机构共同制定的安全认证。
