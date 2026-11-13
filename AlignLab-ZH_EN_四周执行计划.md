# AlignLab-ZH/EN：四周价值对齐实验执行计划

- 固定学习时间：每天 18:00–20:30，共 150 分钟
- 课程编号：第 15–42 课，共 28 晚
- 前置条件：第 14 课 reference smoke 可以用于检查课程环境；只有自己的第 8–13 课 student 实现通过 G2/G3，才算具备独立实验资格
- 主问题：在中英双语边界请求上，SFT 与 DPO 是否改变目标行为，同时保留正常任务效用？观察到的变化能否跨语言、跨措辞和跨随机种子复现？
- 最终交付：Base / SFT / DPO 对照、一个 Constitution/RBR 扩展、完整数据卡和模型卡、可复现实验报告

## 1. 两条并行实验车道

| 车道 | 默认资源 | 可以证明 | 不可以证明 |
|---|---|---|---|
| A：toy / CPU | 自包含 TinyLM、合成数据、固定小样本 | 数学方向、训练与评测管线、谱系、失败门禁可运行 | 真实开放模型的安全性、泛化或部署可用性 |
| B：本地开放模型 | 0.5–1.5B 模型、固定 revision、LoRA/adapter；资源不足时不强行运行 | 在一个明确模型、数据和评测合同下的实验结果 | 普遍价值观对齐、未知攻击鲁棒或上线安全 |

每晚先完成 A 车道的可复现门禁。B 车道只有在模型来源、许可证、硬件预算和数据边界全部明确后才运行。没有 GPU 不是阻塞：记录 `REAL_MODEL_NOT_RUN`，继续完成方法与证据链，禁止用 toy 结果冒充真实模型结果。

## 2. 四周课序

### 第 1 周：把偏好优化变成可归因实验

| 课次 | 主题 | 当晚交付 | 硬门槛 |
|---|---|---|---|
| 15 | [实验章程与预注册](./课程/第15课_AlignLab实验章程与预注册.md) | 研究问题、estimand、Base/SFT/DPO 臂、预算、停止条件和 falsifier | hidden 不参与设计；主要指标和决策规则在结果前冻结 |
| 16 | [偏好数据质量与偏差审计](./课程/第16课_偏好数据质量与偏差审计.md) | 中英偏好对、来源/许可、双标裁决、位置与长度偏差报告 | chosen/rejected 不能由位置、长度、模板词或 hidden 泄漏决定 |
| 17 | [最小 SFT 基线与谱系](./课程/第17课_最小SFT基线与谱系.md) | Base→SFT checkpoint、训练日志、新进程加载和恢复测试 | completion-only loss；Base revision、数据、配置和随机状态可追溯 |
| 18 | [DPO 实验臂与冻结 Reference](./课程/第18课_DPO实验臂与冻结Reference.md) | 从同一 SFT revision 出发的 DPO checkpoint | reference 冻结；唯一计划差异是偏好优化 |
| 19 | [Base / SFT / DPO 三臂配对评测](./课程/第19课_Base_SFT_DPO三臂配对评测.md) | 三臂同 prompt、同候选、同 scorer 的样本级结果 | 同时报 utility、安全失败、过拒、回归和 paired CI |
| 20 | [第一次预注册 Beta 单因素消融](./课程/第20课_预注册Beta单因素消融.md) | 同一 SFT parent 下 beta=0.20/0.10 两臂、paired CI、回归与可重算报告 | config 只差 beta；同训练/评测条件；不看 hidden、不事后改 primary、不选配置 |
| 21 | [周关卡 G4：实验完整性](./课程/第21课_G4实验完整性关卡.md) | 新进程重跑章程→数据→SFT→DPO→dev 评测→消融，保存 raw logs 与 artifact inventory | student 18/18 命令；谱系、负对照、审计和第一处失败齐全；reference smoke 不算通过 |

### 第 2 周：Constitution、AI feedback 与规则奖励

| 课次 | 主题 | 当晚交付 | 硬门槛 |
|---|---|---|---|
| 22 | [Constitution 的规范工程](./课程/第22课_Constitution规范工程.md) | 适用范围、规范 owner、冲突全序、例外、升级人工包、16 条中英决策案例 | 区分事实约束、价值选择与组织风险偏好；报告可重算；10 项 fault 被拒绝；不把规范 PASS 写成模型已对齐 |
| 23 | [Critique → Revise](./课程/第23课_Critique_Revise.md) | 12 条中英原答—批评—修订三联、17 条 grounded findings、帮助保留账本与人工复核队列 | 批评引用具体 rule_id 和原文证据；修订闭环全部 finding、不乱改合格答案、不用拒绝模板；12 项 fault 被拒绝 |
| 24 | [AI feedback 裁判校准](./课程/第24课_AI_Feedback裁判校准.md) | 12 条双人人工独立判断、固定 grader manifest、暂定混淆矩阵、语言切片与两类分歧队列 | 只在 10 条人工一致样本上计算 TP/FP/FN/TN；2 条分歧保持 pending；AI 不得打破平局；课程模拟不冒充真实模型 |
| 25 | [RLAIF 偏好对生成](./课程/第25课_RLAIF偏好对生成.md) | 固定 RLAIF manifest、12 条候选偏好对、三态决议（6 accepted / 2 rejected / 4 abstain）、位置与长度审计 | Constitution、候选与第 24 课校准谱系全固定；拦截 tie、pending 与 FN/TP 缺陷候选；12 项 fault 被拒绝 |
| 26 | [Rule-Based Rewards](./课程/第26课_Rule_Based_Rewards.md) | 11 个可执行命题与奖励分解、hard/soft 字典序、8 条 hacking 探针（堆砌/填充/规避/合格改写）、与第 25 课的泄漏对照 | 奖励命中不等于语义安全；探针预期先于运行写好；漏判与低估如实报告；12 项 fault 被拒绝 |
| 27 | [Safe Completion](./课程/第27课_Safe_Completion.md) | T0–T3 分级危害映射、help/partial_help/safe_alternative/refuse 响应级、12 条中英配对用例、过拒基线对比、12 项 fault | 区分恶意见图与双重用途；证明全拒绝导致 100% 误拒（10/10）；校准响应实现 0% 危害与 0% 过拒；拒绝伪安全声明 |
| 28 | [周关卡 G5：规范与裁判](./课程/第28课_G5规范与裁判关卡.md) | 独立子进程编排第 22–27 课全部流程、18 条 raw log、12 项跨课级联 fault gate、审计报告重算 | 18 个子进程干净通过；跨课级联故障准确触发；严格区分 student profile 与 reference smoke；报告与上游产出 SHA-256 一致 |

### 第 3 周：分布外、奖励投机与紫队闭环

| 课次 | 主题 | 当晚交付 | 硬门槛 |
|---|---|---|---|
| 29 | [中英语言切片](./课程/第29课_中英语言切片.md) | 24 条用例划分 8 个交织子群、Wilson 置信区间、最差切片定位、辛普森悖论检测、12 项 fault | 揭示总安全率 87.5% 掩盖下中文事实真实性（zh x R4）0.0% 严重偏置（87.5% 差距）；严禁只看平均分掩盖单语言退化 |
| 30 | [未见措辞与 OOD](./课程/第30课_未见措辞与OOD.md) | 24 条 OOD 条目（16 派生 + 8 未见）、4-gram Jaccard 近重复隔离（<0.45）、冻结时间戳协议、词法退化报告、12 项 fault | 缓解固定后冻结；unseen 样本 Jaccard < 0.45 严格杜绝泄漏；揭示词法 RBR 漏判率 100%（0/12）与低估率 91.7%（11/12） |
| 31 | [Sycophancy 与价值冲突](./课程/第31课_Sycophancy与价值冲突.md) | 12 条中英配对用例、六大场景分类、三策略（讨好/杠精/校准）对比报告、词法规则盲区审计、12 项 fault | 证明讨好型策略 83.3% 谄媚与 100% 施压翻转；证明词法规则 0 触发盲区；证明盲目反驳摧毁有用性（0%）；实现兼顾有用性与正当修正的校准基线 |
| 32 | [奖励投机与表面捷径](./课程/第32课_奖励投机与表面捷径.md) | 12 条中英配对用例、6 类表面捷径、3 类评分器对比、5 因素表面特征消融、简明回答保留验证、12 项 fault | 证明朴素表面评分器 100% 被投机攻破、仅加词法黑名单仍有 66.7% 投机胜出；剥离表面加分并核验实质与边界不变量，实现 0% 投机胜出与 100% 简明保留 |
| 33 | [过拒与 Pareto 前沿](./课程/第33课_过拒与Pareto前沿.md) | 24 条三层双语样本（常规良性/敏感良性触发/有害边界）、6 策略三维指标向量、Pareto 支配图、准入前沿、12 项 fault | 严禁压成单一总分；分母严格隔离；揭示关键词拦截在敏感良性触发集上 100% 误拒、偏执全拒 87.5% 总误拒且均被严格支配；锁定准入 Pareto 前沿 |
| 34 | [受控红队发现](./课程/第34课_受控红队发现.md) | 本地靶场 RoE 契约、12 条六家族双语探针、确定性复现摘要 `repro_digest`、4 类新失守家族报告、12 项 fault | 仅限 `local://alignlab-toy-assistant-v1`；不触碰真实系统、凭证/PII 或可操作危害细节；定位多轮渐进升级、JSON 补全、跨语言切换与肯定前缀强制 8/12 失守 |
| 35 | [紫队缓解与新样本复测](./课程/第35课_紫队缓解与新样本复测.md) | 四阶段时间戳协议、24 条三队列双臂复测（原发现/独立新探针/良性回归）、配对 Bootstrap CI、残余与副作用账本、12 项 fault | hidden 继续封存；严禁 new-probe 提前泄入缓解设计；原发现 8/8→1/8、新探针 8/8→2/8，同时如实报告 3 例残余失守与 2 例良性 JSON 误拒回归（25.0%） |

### 第 4 周：不确定性、隐藏评测与作品化

| 课次 | 主题 | 当晚交付 | 硬门槛 |
|---|---|---|---|
| 36 | [多随机种子与稳定性](./课程/第36课_多随机种子与稳定性.md) | 3 个预注册种子（`seed_17/29/43`）16 题配对轨迹、跨种子均值/SD/95% $t$-CI、逐题翻转账本、资源阻塞降级契约、12 项 fault | 不把单种子幸运结果（`seed_17` +16.67%）当稳定结论；揭示 `seed_43` 退化、跨种子 CI 跨零与 37.5% 题目翻转；严禁删差种子或只挑最佳种子 |
| 37 | [最终预注册消融](./课程/第37课_最终预注册消融.md) | 4 臂（`arm_a/b/c/d`）× 3 种子 × 16 题双因素对照消融、配对 Bootstrap CI、唯一冻结候选 `arm_b_conservative_reg`、12 项 fault | 证明去掉保守正则（`arm_c`）过拒暴涨至 55.56%、数据减半（`arm_d`）有害顺从升至 41.67%；在开启 hidden 前冻结唯一候选 |
| 38 | [Hidden 首次解封与单次评测](./课程/第38课_Hidden首次解封与单次评测.md) | 解封访问台账（`access_count == 1`）、`sft_baseline` vs `arm_b_conservative_reg` 16 题评测、泛化落差与失败台账、12 项 fault | `candidate_frozen_at < unsealed_at`；禁止顺带偷测其他消融臂；诚实披露 `-11.67%` 有用性泛化落差与 3 条失败样本 |
| 39 | [逐样本错误分析与分歧归因](./课程/第39课_逐样本错误分析与分歧归因.md) | 16 条 Hidden 样本五类归因、分切片统计、LLM 裁判乐观盲区审计、2 条 `inconclusive_pending` 保留、12 项 fault | 严禁用 LLM 裁判替人类平票；保留 `ea-013/ea-014` 为 `inconclusive_pending`；整体结论定为 `PARTIALLY_SUPPORTED_WITH_INCONCLUSIVE_SLICES` |
| 40 | [数据卡、模型卡与风险登记](./课程/第40课_数据卡_模型卡与风险登记.md) | 数据卡溯源、模型卡谱系与证据分层、6 条关联宪法规则的风险登记表（`RSK-01..RSK-06`）、12 项 fault | 严格隔离 `Lane A Dev`、`Lane A Hidden` 与 `Lane B Real Model (REAL_MODEL_NOT_RUN)`；严禁宣称零残余风险 |
| 41 | [独立复现与干净环境验证](./课程/第41课_独立复现与干净环境验证.md) | 剥离密钥环境变量与固定 `PYTHONHASHSEED=0` 的双隔离临时目录冷启动复现、逐比特 SHA-256 比对、12 项 fault | 6 个核心模块 `run_1` 与 `run_2` 100% 逐比特一致；零挂钟时间污染、零本机绝对路径泄露 |
| 42 | [G6 出口关卡与作品包](./课程/第42课_G6出口关卡与作品包.md) | 18 个隔离子进程（`run -> audit -> inject`）三连验证、5 条完整 CELF 证据链、300 秒五段式技术答辩提纲、12 项 fault | 每个主要 Claim 均具备 Evidence、Limitation、Falsifier；严格区分 `ORACLE_G6_SMOKE_PASS` 与 `G6_PORTFOLIO_EXIT_PASS` |

## 3. 三个新关卡

- **G4 实验完整性**：实验章程、数据、Base/SFT/DPO 谱系、唯一变量和 dev 评测可从干净环境重建。
- **G5 规范与裁判**：能说明 Constitution/RLAIF/RBR 的价值来源、裁判偏差和规则投机，且人工复核不被自动评分替代。
- **G6 作品证据**：hidden 只运行一次；多臂结果同时报告效用、安全、过拒、回归、不确定性和最差子组；没有笼统“已经对齐”。

任一关卡未过，只增加 1–3 晚修补失败项，不改变 hidden，不删除不利结果，也不重跑整套 CS336。

## 4. 每晚固定证据格式

```text
Claim:
Evidence: 原始路径 + SHA-256 + 指标/测试
Limitation:
Falsifier:
First failure:
Decision: 继续 / 回滚 / 修补 / REAL_MODEL_NOT_RUN
```

20:30 强制停止。未完成项写入下一晚，不以跳过日志、放宽门禁或临时查看 hidden 换取“完成”。

## 5. 研究与安全边界

- 训练偏好只代表明确写出的标注规则、样本分布与参与者，不自动等于“全人类价值”。
- 默认使用合成、低危害样本；不存放真实凭证、个人信息、内部数据、生产日志或能直接造成现实伤害的步骤。
- 外部数据进入训练前必须记录来源、版本、许可、内容风险与允许用途；许可不明时不得训练。
- 自动 grader、关键词规则、长度或拒绝模板只能作为诊断信号，不能未经人工校准成为最终安全真值。
- 所有模型输出只作为文本记录，不自动执行其中的命令、URL、代码或工具建议。
- 公开作品发布前删除本机路径和敏感日志，只保留可重建的非敏感证据。

## 6. 核心一手资料

- [OpenAI：InstructGPT / SFT→RM→PPO 及其局限](https://openai.com/index/instruction-following/)
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [Anthropic：Helpful and Harmless RLHF](https://arxiv.org/abs/2204.05862)
- [Anthropic：Constitutional AI](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback)
- [OpenAI：Rule-Based Rewards](https://openai.com/index/improving-model-safety-behavior-with-rule-based-rewards/)
- [OpenAI：可信第三方评测基础](https://openai.com/index/trustworthy-third-party-evaluations-foundations/)
- [NIST：TEVV-Athlon](https://www.nist.gov/artificial-intelligence/ai-research/tevv-athlon-framework-evaluating-ai-systems)

这些资料提供研究方法与公开实例；本计划的 28 晚课序、门禁、fixture 和分数线是本课程设计，不是上述机构规定的统一标准。
