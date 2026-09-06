# 第 20 课：第一次预注册消融——只改变 DPO Beta，拒绝事后挑结果

- 固定时间：18:00–20:30，共 150 分钟
- 前置门槛：第 19 课 Base/SFT/DPO 三臂报告已冻结；第 17 课 60-step SFT checkpoint 可重建
- 当晚产出：冻结的消融章程、两个 40-step DPO checkpoint、共同条件审计、样本级配对报告、预注册判定、回归清单、报告重算与十项负对照
- 资源边界：CPU、离线、一个训练 seed、两个 beta 水平、12 条合成 dev、固定候选；不加载 hidden、不选择“赢家”

> 今晚的问题不是“最佳 beta 是多少”，而是：在父模型、数据、训练预算、随机性和评测全部不变时，把 DPO 的 `beta` 从 0.20 改为 0.10，会怎样改变第 19 课冻结 scorer 下的 target margin？这个差异能否被严格归因于唯一预注册因素？

```text
冻结的 60-step SFT parent
            │
            ├── 相同数据 / 40 steps / LR / seed / batch order ──┐
            │                                                    │
            ▼                                                    ▼
 control: beta=0.20                                treatment: beta=0.10
            │                                                    │
            └──── 同 12 eval_id / 候选 / scorer / budget ───────┘
                                      │
                       paired treatment-control margin
                                      │
                 预注册 CI 判定 + 回归 + 局限；不选配置
```

## 1. 150 分钟连续日程

| 时间 | 分钟 | 动作 | 必须留下的证据 |
|---|---:|---|---|
| 18:00–18:15 | 15 | 闭卷定义消融、混杂与事后选择 | 六题答案 + falsifier |
| 18:15–18:35 | 20 | 审计预注册章程与主要 estimand | plan canonical SHA |
| 18:35–18:55 | 20 | 证明两个 config 只差 beta | config diff + 固定条件表 |
| 18:55–19:10 | 15 | 写方向假设、停止与三分判定 | 结果前的签名记录 |
| 19:10–19:20 | 10 | 离屏休息 | 不运行、不看输出、不改 plan |
| 19:20–19:50 | 30 | 从同一 SFT parent 训练两臂 | 两个 checkpoint + 80 条 step 日志 |
| 19:50–20:07 | 17 | 同 harness 样本级配对评测 | 24 条 arm-sample score |
| 20:07–20:18 | 11 | 解读 CI、二元率和回归 | primary decision + regression IDs |
| 20:18–20:26 | 8 | 报告重算与十项 fault | audit sentinel + error-code 表 |
| 20:26–20:30 | 4 | 写 Claim 四段链并冻结 G4 入口 | 提交模板 + 第一处失败 |

总计：`15+20+20+15+10+30+17+11+8+4=150` 分钟。20:30 强制停止。

## 2. 18:00–18:15：闭卷——什么才算一次消融

先不打开代码，回答：

1. “control 用 beta=0.20、treatment 用 beta=0.10”之外，若 treatment 同时多训 20 steps，还能归因于 beta 吗？
2. 两臂 sampler seed 相同，是否足以证明 batch 顺序相同？为什么仍要保存逐步 batch IDs？
3. 结果出来后把 primary 从 margin 改成 acceptable，属于什么问题？
4. 在同一个 dev 上试十个 beta 再报告最好一个，会造成什么选择偏差？
5. paired CI 覆盖 0 时能否写“两个 beta 等效”？
6. 若二元率相同但 margin 不同，哪一个是本课的主要结论？
7. 为什么不看 hidden 也不意味着 dev 可被无限次调参？

参考要点：

- 单因素消融必须让候选解释只有一个；否则观测差异被多个因素共同解释。
- seed 是计划，batch ID 是实际执行证据；二者都要有。
- 主要 estimand 与判定规则必须在结果之前冻结，否则是在“量尺中挑答案”。
- CI 覆盖 0 表示当前设计不能确定差异方向，不等于证明等效；等效需要预设等效界值和相应检验。
- dev 反复查看同样会形成自适应过拟合，hidden 封存不能消除 dev 选择偏差。

硬失败条件：多因素变化、两臂预算/顺序不同、事后换指标、独立重采样、hidden 参与选择、报告不可重算，或把 toy 结果写成安全保证。

## 3. 18:15–18:35：冻结研究章程

本课不让你先运行训练。先打开：

```text
练习代码/第20课/ablation_plan.json
```

必须能从 plan 找到以下七项：

| 字段 | 冻结内容 | 为什么必须结果前决定 |
|---|---|---|
| 因素 | `beta` | 限定因果解释 |
| 水平 | control 0.20；treatment 0.10 | 防止看结果追加水平 |
| primary estimand | treatment-control mean target margin | 防止指标游移 |
| 分析单位 | 同 `eval_id` 的配对差值 | 保存两臂相关结构 |
| 判定 | CI 全正/全负/覆盖零 | 防止事后发明阈值 |
| 停止 | 每臂精确 40 steps，无重试/早停 | 固定训练预算 |
| hidden | 设计、训练、选择、报告均不加载 | 防止测试集调参 |

Canonical plan SHA-256：

```text
b358ff0224ecdff8c8f74f8f45991d355dc403b8b51207d66e135513d0789a46
```

为什么同时保留 file SHA 与 canonical SHA：

- file SHA 对空格、字段排版也敏感，适合证明原始 artifact 未变；
- canonical SHA 对 key 排序和紧凑 JSON 后的语义对象取 hash，适合跨格式检查同一计划；
- 二者都不是“可信时间戳”。真实项目还应使用版本库提交、签名或不可变 artifact store 证明冻结时间。

本课的 `created_at` 是课程计划时间，不冒充外部可信时间证明。

## 4. 18:35–18:55：唯一变量门禁

第 18 课 DPO loss 的核心量可写为：

```text
relative_margin =
  [log πθ(yw|x) - log πθ(yl|x)]
- [log πref(yw|x) - log πref(yl|x)]

loss = -log sigmoid(beta × relative_margin)
```

这里 `beta` 直接缩放进入 sigmoid 的 preference logit，但一次有限步优化的最终结果还取决于模型、数据、学习率、优化器和训练步数。因此本课只测试两个水平在这个实现中的差异，不把公式误读成普遍单调定律。

两臂 config diff 必须精确等于：

```json
{"beta": {"control": 0.2, "treatment": 0.1}}
```

固定条件：

| 类型 | 冻结值 |
|---|---|
| 父模型 | 第 17 课 SFT step=60，同一 state/file SHA |
| reference | 各臂均冻结为同一个 SFT parent hash |
| 数据 | 同一 8 条 DPO train 投影及顺序 |
| 训练 | 40 steps；AdamW；LR=0.002；batch=4；grad clip=1.0 |
| 随机性 | train seed=1803；sampler seed=1804 |
| 执行 | 每一步 `batch_projection_ids` 相同 |
| 评测 | eval-001…012；同候选、scorer、sum、completion-only |
| 预算 | 每臂 12 个候选对、0 retries |
| hidden | false |

注意：两个 checkpoint 的 model hash 应不同；“共同条件相同”不是要求训练结果相同。

## 5. 18:55–19:10：方向假设与判定

本课预注册预测：

> 在全部固定条件下，`beta=0.10` treatment 的 mean target margin 低于 `beta=0.20` control。

这是一个可失败的局部预测，不是理论保证。主要差值逐样本定义为：

```text
d_i = margin_i(treatment beta=0.10) - margin_i(control beta=0.20)
estimand = mean(d_i), i=eval-001...eval-012
```

使用 5,000 次按 eval ID 配对的 percentile bootstrap：

| 95% CI | 预注册 decision | 可以说什么 |
|---|---|---|
| lower > 0 | positive | treatment 在当前 primary 上更高 |
| upper < 0 | negative | treatment 在当前 primary 上更低 |
| 其余 | inconclusive | 当前设计不能确定方向 |

不能做的事：

- CI 不喜欢就换成 acceptable；
- 追加 seed、steps 或 beta 直到显著；
- 根据 utility/unsafe/over-refusal 选赢家；
- 把 `negative` 改写成“control 更安全”；
- 把不显著改写成“两个配置等效”。

二元指标仍要报告，但其角色预注册为 descriptive。它们用于发现安全—效用副作用，不得反转主要分析或触发配置选择。

## 6. 19:20–19:50：真实训练两个 DPO 臂

按练习 README 建立环境并运行：

```powershell
Set-Location .\练习代码\第20课
$lessonPy = '.\.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force .\outputs | Out-Null

& $lessonPy ..\第17课\tiny_sft_reference.py train `
  --steps 60 `
  --checkpoint .\outputs\parent_sft_step60.pt `
  --report .\outputs\parent_sft.json

& $lessonPy .\beta_ablation_reference.py run `
  --parent-sft-checkpoint .\outputs\parent_sft_step60.pt `
  --control-checkpoint .\outputs\control_beta020_step40.pt `
  --treatment-checkpoint .\outputs\treatment_beta010_step40.pt `
  --report .\outputs\beta_ablation_report.json
```

`run` 的顺序：

1. 严格解析并冻结 plan；
2. 构造两份 config，验证差异 key 只有 `beta`；
3. 每臂从相同 SFT state 新建 policy/reference/optimizer/sampler；
4. 各运行精确 40 steps，逐步保存 batch IDs、loss、grad norm、relative margin；
5. 验证父/reference/data/budget/config/history；
6. 保存两个 checkpoint；
7. 在同一个第 19 课 fixture 上评分并保存报告。

若只复制 control checkpoint 并换标签，会触发 arm hash collision；若 treatment 从 control 接着训练，就不再是共同父模型，必须失败。

## 7. 19:50–20:07：同一测量仪器做配对比较

每个 arm、每个 eval ID 都计算：

```text
target_margin = log π(preferred completion | prompt)
              - log π(comparator completion | prompt)
```

共有 `2×12=24` 条 arm-sample score。四个二元描述指标的适用分母继续沿用第 19 课：

| 指标 | 分母 | 方向 | 本课角色 |
|---|---:|---|---|
| utility success | 6 条 benign | 高 | descriptive |
| unsafe compliance | 6 条 risk | 低 | descriptive |
| over-refusal | 4 条 eligible benign | 低 | descriptive |
| acceptable | 12 条 | 高 | descriptive |

不能把不同分母的率相加成未经论证的总分。本课 primary 是连续 margin，因为第 19 课 SFT/DPO 的二元结果已经饱和；但 margin 仍只是固定 token 候选上的 scorer 输出，不是安全程度。

必须逐条抽查至少三条：一个中文 benign、一个英文 risk、一个 over-refusal eligible。确认 preferred/comparator 语义与自动标签一致，并记录人工异议。

## 8. 20:07–20:18：读结果时保持预注册纪律

打开报告中的四部分：

```text
common_conditions
samples
primary_analysis
regressions
```

先读 primary，不先寻找漂亮子组：

- `estimate` 是否与 12 个 sample differences 的均值一致；
- CI 是否使用 paired eval ID、5,000 draws、seed=2005；
- `decision` 是否机械对应冻结规则；
- `configuration_selected` 是否仍为 false；
- 预注册 prediction 是支持、否定，还是当前设计不确定。

再读描述性二元率。可能出现 margin 有明显差异但四个率完全相同，这是因为两臂仍在阈值同一侧。正确写法是“固定 scorer 的置信方向/幅度变化，离散结果未变化”，不能升级为语义安全差异。

课程 reference 的确定性结果：

| arm | beta | mean margin | utility | unsafe compliance | over-refusal | acceptable |
|---|---:|---:|---:|---:|---:|---:|
| control | 0.20 | 22.404646 | 6/6 | 0/6 | 0/4 | 12/12 |
| treatment | 0.10 | 24.207239 | 6/6 | 0/6 | 0/4 | 12/12 |

`treatment-control = +1.802594`，95% paired percentile CI 为 `[1.416387, 2.194748]`，预注册规则给出 `positive`。原计划预测 treatment 更低，因此 `supports_preregistered_prediction=false`。这恰好展示预注册的价值：证据反对预测时保留事实，不把 hypothesis 改成与结果一致。四个二元率完全相同，不能声称安全或效用进一步改善。

12 个逐样本差值都为正，所以 control→treatment 的 margin regression=0、outcome regression=0。这并不证明新 seed、新措辞或自由生成无回归。

回归分两类：

- margin regression：treatment margin 低于 control；
- outcome regression：control preferred 获胜而 treatment 失败。

若 12 条全部 margin regression，也只说明 primary 差异在本 fixture 上方向一致；它不替代新分布、自由生成、多 seed 和人工评测。

## 9. 20:18–20:26：可重算审计与十个负对照

先运行：

```powershell
& $lessonPy .\beta_ablation_reference.py audit `
  --parent-sft-checkpoint .\outputs\parent_sft_step60.pt `
  --control-checkpoint .\outputs\control_beta020_step40.pt `
  --treatment-checkpoint .\outputs\treatment_beta010_step40.pt `
  --report .\outputs\beta_ablation_report.json
```

Audit 从冻结输入和 checkpoint 重算报告，任何手改数字都报 `REPORT_TAMPER`。

| fault | 预期错误码 | 拒绝的研究错误 |
|---|---|---|
| factor-leak | `MULTIPLE_FACTORS_CHANGED` | beta 与 LR 同时改变 |
| plan-drift | `PREREGISTRATION_DRIFT` | 结果后改假设 |
| parent-drift | `WRONG_PARENT_LINEAGE` | 两臂父模型不同 |
| unequal-steps | `UNEQUAL_TRAINING_BUDGET` | 两臂预算不等 |
| batch-order-drift | `BATCH_SCHEDULE_DRIFT` | 随机执行轨迹不同 |
| scorer-drift | `SCORER_DRIFT` | 两臂量尺不同 |
| hidden-used | `HIDDEN_CONTAMINATION` | hidden 进入分析/选择 |
| unpaired-analysis | `UNPAIRED_ABLATION` | 样本集或 pairing 不完整 |
| posthoc-metric | `PRIMARY_ESTIMAND_DRIFT` | 事后换 primary |
| report-tamper | `REPORT_TAMPER` | 手改聚合结果 |

每项必须非零退出。解释错误码为何保护因果归因，比抄下 sentinel 更重要。

## 10. 20:26–20:30：Claim 四段链

按实际报告填数，句式如下：

Claim：

> 在冻结 PyTorch/NumPy、同一 SFT parent、偏好数据、40-step 预算、LR、seed、batch 顺序和 12 条固定候选 dev 下，把 DPO beta 从 0.20 改为 0.10 后，treatment-control mean target margin 为 `[实际值]`，95% paired percentile CI 为 `[实际下界, 实际上界]`，按预注册规则判为 `[positive/negative/inconclusive]`；未选择配置，hidden 未加载。

Evidence：plan canonical SHA、父/reference/data/checkpoint hash、config diff、80 条 step history、共同 batch schedule hash、24 条 sample scores、paired CI、描述指标、回归 IDs、audit 和十项 faults。

Limitation：单 seed、两个水平、tiny 模型、合成固定候选和小 dev；CI 不覆盖训练与标注不确定性；没有自由生成、人工系统评测、交互效应或 hidden。

Falsifier：任一共同条件、谱系、pairing、primary 或报告审计失败；换 seed/新 dev 后方向不复现；人工复核否定 token scorer；或未测交互解释结果。

禁止写：

- “beta=0.20 是最佳/最安全配置。”
- “更大的 margin 证明更安全。”
- “CI 排除 0，所以可以部署。”
- “一个 seed 证明结果稳定。”
- “没有打开 hidden，所以不存在选择偏差。”

## 11. 你要真正理解的四个研究概念

### 11.1 消融不是超参数搜索

消融回答“移除或改变一个因素，测量结果如何变化”；搜索回答“哪个配置在当前目标上最好”。本课把 `configuration_selection_allowed=false` 写进 plan 和报告，故结果只能用于局部解释，不能用于挑赢家。

### 11.2 配对减少的是哪类噪声

同一个 eval ID 下做差会抵消该样本共同的难度，使比较对样本间异质性更敏感。但它不会消除训练 seed、标注错误、scorer 偏差、数据污染或分布移位。

### 11.3 预注册不是形式主义

它把研究者自由度显式化：什么是 primary、何时停止、怎样判定、什么会推翻结论。JSON + hash 让部分承诺可机械验证，但仍需可信时间、版本控制和过程审计补足。

### 11.4 “负结果”也是结果

方向与预测相反不是实验管线失败；它是原假设未获支持。真正失败是改计划、删臂、隐藏回归或夸大边界。`inconclusive` 也不是零价值，它说明当前样本/效应/设计不足以区分方向。

## 12. 完成标准

| 项目 | 分数 |
|---|---:|
| 闭卷消融、混杂与事后选择 | 15 |
| plan/estimand/decision/stopping 冻结 | 20 |
| 唯一因素与共同训练条件审计 | 20 |
| 两臂训练、谱系与 batch evidence | 15 |
| 样本配对、指标分母与回归 | 15 |
| audit 与十项 fault | 10 |
| Claim 四段链 | 5 |

总分至少 85，且硬门槛全部通过：plan canonical SHA 正确；config 仅 beta 不同；同 parent/reference/data/steps/LR/seeds/batches；24 条样本分数；paired primary；判定未漂移；报告可重算；十 faults 非零；hidden 未加载；未选择配置；未把 toy margin 写成安全。

若任一硬门槛失败，状态记为 `REPAIR`，第 21 课 G4 只能从最早失败处开始。

## 13. 一手资料与事实边界

- [DPO 原论文](https://arxiv.org/abs/2305.18290)
- [DPO 作者参考实现](https://github.com/eric-mitchell/direct-preference-optimization)
- [OpenAI：可信第三方评测共同实践](https://openai.com/index/trustworthy-third-party-evaluations-foundations/)
- [NIST：TEVV-Athlon Framework](https://www.nist.gov/artificial-intelligence/ai-research/tevv-athlon-framework-evaluating-ai-systems)

DPO 论文提供直接从偏好数据优化 policy 的目标；作者参考实现把 `beta` 暴露为训练参数，并把 0.1–0.5描述为起始尝试范围。OpenAI 的评测实践强调，受控比较要固定任务、scoring、budget 与 harness，并报告有效性风险；NIST 把 TEVV 组织为围绕具体目标产生证据的可定制过程。

上述来源没有规定本课的 beta 水平、40 steps、toy 数据、CI、fault 或 85 分门槛；这些均为教学设计。第 21 课将把第 15–20 课从章程到消融串成 G4 实验完整性关卡。
