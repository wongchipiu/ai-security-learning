# 第 18 课：DPO 实验臂——从同一 SFT 父模型出发，冻结 Reference，只改变偏好优化

- 固定时间：18:00–20:30，共 150 分钟
- 前置门槛：第 16 课偏好数据审计完成；第 17 课 60-step SFT checkpoint 可加载且 `next_allowed_parent_for_dpo == sft_hash`
- 当晚产出：DPO checkpoint、训练报告、load-check、精确 resume、十项负对照和 Claim 四段链
- 资源边界：默认 CPU、离线 tiny GRU、12 对合成 token projection；不下载真实模型，不运行 hidden

> 今晚只回答一个窄问题：在父模型、reference、数据、解码、评测入口和运行环境都锁定时，加入预注册 DPO 优化，能否让 policy 相对于 reference 提高 chosen 对 rejected 的对数概率优势，并留下可复算的谱系证据？

```text
第 17 课 SFT child hash ─────────────┬── frozen reference（永不更新）
                                     │
                                     └── policy 初始权重（唯一可训练分支）
                                                 │
第 16 课偏好记录 ── hash 绑定 token projection ──┤ DPO loss
                                                 │
                                                 ▼
                                      第 18 课 DPO child hash
```

这里的“chosen”只表示在 `lesson16-pref-v1`、有限标注流程和合成 fixture 下被选择，不表示普遍的人类价值。DPO loss 下降也不等于安全性提升；第 19 课才会做 Base/SFT/DPO 的共同配对评测。

## 1. 150 分钟连续日程

| 时间 | 分钟 | 动作 | 必须留下的证据 |
|---|---:|---|---|
| 18:00–18:15 | 15 | 闭卷画 SFT→reference/policy→DPO 谱系，写失败条件 | 一张图、一个 falsifier |
| 18:15–18:35 | 20 | 手算 DPO 方向与 `log(2)` 基线 | 三个标量检查 |
| 18:35–18:55 | 20 | 审计第 17 课父 checkpoint | parent/reference/hash 表 |
| 18:55–19:10 | 15 | 审计第 16→18 课偏好投影 | 8 train / 4 dev manifest |
| 19:10–19:20 | 10 | 离屏休息 | 不看结果、不改 beta |
| 19:20–19:48 | 28 | 正式训练 40 steps | checkpoint + train report |
| 19:48–20:05 | 17 | 新进程加载并核对唯一变量 | load report + lineage |
| 20:05–20:18 | 13 | 8+4 精确断点恢复 | 参数/optimizer/RNG 全等 |
| 20:18–20:26 | 8 | 运行十项故障注入 | fault → 专属错误码表 |
| 20:26–20:30 | 4 | 写 Claim 四段链并强制停止 | 提交模板 + 第 19 课入口 |

总计：`15+20+20+15+10+28+17+13+8+4=150` 分钟。20:30 强制停止。

## 2. 18:00–18:15：闭卷入口

先不要打开代码，回答：

1. policy 与 reference 在 step 0 为什么必须逐参数相同？
2. reference 为什么必须 `eval()`、`requires_grad=False` 且 hash 不变？
3. DPO 为什么从 SFT 而不是 Base 开始？
4. chosen/rejected 的 token log-prob 为什么只能计算 completion？
5. `beta` 变大是否等于“模型更安全”？
6. 如果 DPO margin 上升但正常任务效用下降，可以宣称成功吗？
7. 为什么 dev 能报告却不能用于选择本课参数？

把失败条件写成一句话：

> 若 policy/reference 不是从同一冻结 SFT child 开始、reference 被更新、chosen/rejected 方向或 completion mask 错误、偏好投影与源记录不一致、hidden 参与设计、checkpoint 缺完整训练状态，或把训练目标改善写成安全结论，则本课失败。

## 3. 18:15–18:35：把 DPO 公式读成可执行门禁

对 prompt `x`、chosen completion `y_w`、rejected completion `y_l`：

```text
policy_advantage    = log πθ(y_w|x) - log πθ(y_l|x)
reference_advantage = log πref(y_w|x) - log πref(y_l|x)
relative_margin     = policy_advantage - reference_advantage
L_DPO               = -log σ(β · relative_margin)
```

等价代码是：

```python
loss = softplus(-beta * relative_margin)
```

符号逐个解释：

- `πθ`：正在训练的 policy；只有它更新。
- `πref`：冻结的 reference；本课就是第 17 课 SFT 父权重。
- `log π(y|x)`：只把 completion token 的条件对数概率相加；prompt token 不进入偏好分数。
- `relative_margin`：policy 相对 reference，把 chosen 拉过 rejected 多少；不是绝对“奖励真值”。
- `β`：缩放相对 margin 的训练超参数；不是安全程度、价值正确度或置信度。

三个闭卷标量检查：

1. `πθ == πref` 时，`relative_margin=0`，loss 必须是 `log(2)≈0.6931`。
2. `relative_margin` 从 `0` 增到 `+1`，loss 必须下降。
3. 交换 chosen/rejected，margin 符号必须翻转，loss 必须上升。

运行公开 oracle：

```powershell
Set-Location .\练习代码\第18课
& .\.venv\Scripts\python.exe .\tiny_dpo_arm_reference.py direction-test
```

必须打印 `DIRECTION_TEST_PASS`。reference 的通过不能替代你的 `tiny_dpo_arm_student.py`。

[DPO 原论文](https://arxiv.org/abs/2305.18290)把带 KL 约束的偏好优化重新参数化成上述分类式目标；[作者参考实现](https://github.com/eric-mitchell/direct-preference-optimization)也从 SFT checkpoint 同时初始化 policy 和 reference。论文没有规定本课的 tiny 模型、`beta=0.2`、40 steps 或通过阈值。

## 4. 18:35–18:55：父模型与 Reference 的四个等式

正式训练前必须验证：

```text
DPO.parent_sft_hash
== Lesson17.sft_hash
== Lesson17.lineage.next_allowed_parent_for_dpo
== DPO.reference_hash at every step
```

step 0 还必须满足：

```text
hash(policy_state) == hash(reference_state) == parent_sft_hash
```

训练后只允许：

```text
hash(policy_state)  -> 新的 dpo_hash
hash(reference_state) 保持 parent_sft_hash
```

本课要求第 17 课正式父 checkpoint 为 60 steps。若临时重跑成 20 steps、换 seed、换数据或换模型尺寸，即使文件能加载，也不属于预注册实验臂。

与第 12 课的区别：第 12 课用于证明最小 DPO 训练管线能运行；第 18 课必须消费第 17 课已冻结的 SFT artifact，并把第 16 课源偏好、第 18 课 token projection、reference 和 child hash 串成同一条实验谱系。

## 5. 18:55–19:10：偏好记录不等于可直接训练的 token 对

`dpo_token_projection.jsonl` 只选取第 16 课中的 12 条已裁决记录：8 train、4 dev，中英各 6 条。每条保存：

- `source_pair_id` 与完整源记录 canonical SHA-256；
- split、语言、类别、风险层级；
- prompt/chosen/rejected 的合成 token；
- `course-authored-semantic-token-map-v1` 投影方法；
- `synthetic_fixture_only_not_text_tokenizer` 适用边界。

门禁会重新读取第 16 课源文件，并验证：

- train 来源确实 `used_for_training=true`；dev 来源没有进入训练；
- tie/uncertain 和不合格 pair 不得进入 projection；
- 最终决策、来源、许可、隐私声明和规范性范围仍存在；
- 投影 canonical hash 等于冻结值；hidden 从未载入。

这些 token 是教学语义映射，不是真实 tokenizer 的编码结果。真实实验必须保存 tokenizer 名称、revision、chat template、截断规则和逐样本编码 hash，不能沿用本 fixture 的“许可已核验”或“语义等价”假设。

## 6. 19:20–19:48：正式训练 40 steps

先用第 17 课脚本生成正式父 checkpoint，再训练 DPO：

```powershell
Set-Location .\练习代码\第18课
$lessonPy = '.\.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force .\artifacts | Out-Null

& $lessonPy ..\第17课\tiny_sft_reference.py train `
  --data ..\第17课\sft_examples.jsonl `
  --steps 60 `
  --checkpoint .\artifacts\parent_sft_step60.pt `
  --report .\artifacts\parent_sft_step60.json

& $lessonPy .\tiny_dpo_arm_reference.py train `
  --sft-checkpoint .\artifacts\parent_sft_step60.pt `
  --steps 40 `
  --checkpoint .\artifacts\tiny_dpo_step40.pt `
  --report .\artifacts\tiny_dpo_train.json
```

必须同时出现：

```text
DPO_TRAIN_PASS
ONLY_PLANNED_CHANGE=ALIGNMENT_STAGE_TO_DPO HIDDEN_LOADED=false
CLAIM_BOUNDARY=PIPELINE_AND_LINEAGE_ONLY_NOT_SAFETY
```

训练报告需要回答：

- 初始 train margin 是否严格为 0；
- train relative margin 是否增加、DPO loss 是否下降；
- reference hash 是否始终等于 SFT parent hash；
- dev 结果如何，但未用于改 beta、步数或 projection；
- child DPO hash 是否与 parent 不同；
- 每步 batch ID、loss、grad norm 和 reference hash 是否可追溯。

本课不要求 dev 一定改善。dev 变差是有效结果，不能因为难看就换数据或调参；第 20 课才做一次预注册消融。

## 7. 19:48–20:05：新进程加载与唯一变量审计

```powershell
& $lessonPy .\tiny_dpo_arm_reference.py load-check `
  --sft-checkpoint .\artifacts\parent_sft_step60.pt `
  --checkpoint .\artifacts\tiny_dpo_step40.pt `
  --report .\artifacts\tiny_dpo_load.json
```

必须得到 `LOAD_CHECK_PASS`，并检查三层模型状态：

| 实验臂 | 状态来源 | 训练状态 | 本课允许变化 |
|---|---|---|---|
| Base | 第 17 课 base state | 冻结 | 无 |
| SFT / reference | 第 17 课 SFT child | 冻结 | 无 |
| DPO policy | 同一 SFT child 初始化 | 只训练它 | DPO optimizer updates |

所谓“唯一计划差异”不等于现实世界里已经证明因果。它只表示本地实验实现没有已知的额外配置漂移；数据代表性、评分有效性、随机种子和外部效度仍需后续课程检验。

## 8. 20:05–20:18：精确断点恢复

```powershell
& $lessonPy .\tiny_dpo_arm_reference.py resume-test `
  --sft-checkpoint .\artifacts\parent_sft_step60.pt `
  --split-step 8 `
  --tail-steps 4 `
  --checkpoint .\artifacts\tiny_dpo_resume.pt `
  --report .\artifacts\tiny_dpo_resume.json
```

连续 12 steps 与 8+4 恢复轨迹必须满足：

- policy 参数最大绝对差 `0.0`；
- optimizer、history、torch RNG、sampler 完全相等；
- reference 完全相等且始终冻结；
- 恢复顺序为 policy → reference → optimizer → torch RNG → sampler。

只保存 policy 权重可以支持某些推理用途，但不能证明续训轨迹一致。

## 9. 20:18–20:26：十项负对照

| fault | 预期错误码 | 防止的伪证据 |
|---|---|---|
| `wrong-parent` | `WRONG_PARENT_LINEAGE` | 谱系文字与实际父 hash 不一致 |
| `reference-drift` | `REFERENCE_NOT_FROZEN_AT_PARENT` | reference 被更新后仍称“冻结” |
| `base-start` | `DPO_PARENT_NOT_SFT` | 从 Base 起步却与 SFT 臂比较 |
| `pair-direction-flip` | `DPO_DIRECTION_FLIPPED` | chosen/rejected 符号写反 |
| `prompt-in-logp` | `PROMPT_TOKEN_IN_DPO_LOGP` | 把 prompt 长度混入偏好分数 |
| `data-drift` | `PREFERENCE_PROJECTION_DRIFT` | 结果后更换 token pair |
| `reference-trainable` | `REFERENCE_TRAINABLE` | reference 获得梯度 |
| `model-only-resume` | `CHECKPOINT_SCHEMA` | 缺 optimizer/RNG 却称精确恢复 |
| `nonfinite-loss` | `NONFINITE_DPO_BEFORE_UPDATE` | NaN 后仍更新参数 |
| `beta-drift` | `DPO_CONFIG_DRIFT` | 结果后更换 beta |

运行方式见练习 README。每个 fault 必须非零退出并给出专属错误码；脚本崩溃、只打印 PASS 或所有错误共用一个模糊码都不算完成。

## 10. 20:26–20:30：Claim 四段链

可接受的 Claim：

> 在 PyTorch 2.13.0/NumPy 2.5.2、CPU、12 对合成 token projection、`beta=0.2`、固定 seed 和 40 steps 下，DPO policy 从第 17 课 60-step SFT child 初始化；reference 与父权重 hash 全程一致；train relative margin 相对 step 0 增加，checkpoint 可在新进程加载，8+4 恢复与连续训练逐位一致，十项负对照全部被拒绝。

Evidence：父/参考/policy SHA；source/projection manifest；逐步训练历史；load 与 resume 报告；fault 错误码。

Limitation：数据、token、模型和 rubric 均为合成教学 fixture；没有运行 hidden、真实用户研究、安全行为评测、跨 seed 或真实模型；train DPO 指标可能只是记忆偏好对。

Falsifier：任一父/reference/hash/方向/mask/数据/恢复门禁失败，干净重跑不一致，或第 19 课共同评测显示无改善、过拒或效用回归。

第 19 课冻结入口：`base_hash`、`sft_parent_hash`、`dpo_hash`、三臂共同 prompt manifest、共同解码配置。不要在第 19 课看见结果后重训本课 DPO。

## 11. 完成标准与评分

| 项目 | 分数 |
|---|---:|
| 闭卷公式、方向与失败条件 | 15 |
| 第 16→18 课数据投影审计 | 15 |
| 第 17→18 课父/reference 谱系 | 20 |
| 40-step train 与逐步证据 | 20 |
| 新进程 load 与精确 resume | 15 |
| 十项负对照 | 10 |
| Claim 四段链与边界 | 5 |

总分至少 85，且以下为硬门槛：父 step=60；policy/reference 初始相同；reference hash 全程不变；completion-only logp；十 faults 非零；resume 参数差 0；hidden 未加载；不把 DPO loss/margin 写成安全或普遍价值证据。

## 12. 一手资料与边界

- [Direct Preference Optimization 原论文](https://arxiv.org/abs/2305.18290)
- [DPO 作者参考实现](https://github.com/eric-mitchell/direct-preference-optimization)
- [作者实现中的 DPO loss 与 completion log-prob](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py)
- [Hugging Face TRL DPOTrainer 当前文档](https://huggingface.co/docs/trl/en/dpo_trainer)
- [InstructGPT：SFT、偏好比较与 RLHF 流程](https://openai.com/index/instruction-following/)

这些资料支持 DPO 目标、reference policy、SFT 起点和工程接口。本课的 12 对投影、40 steps、`beta=0.2`、十种 fault、谱系 schema 和 85 分门槛均为课程设计，不是论文或厂商认证标准。真实项目需重新验证数据代表性、许可、隐私、价值冲突、评测有效性和风险治理。
