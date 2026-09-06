# 第 17 课：最小 SFT 基线与谱系——让后续 DPO 有一个公平、可恢复的父模型

- 固定时间：18:00–20:30，共 150 分钟
- 前置：[第 15 课实验章程](./第15课_AlignLab实验章程与预注册.md)已锁定；[第 16 课偏好数据审计](./第16课_偏好数据质量与偏差审计.md)已通过
- 当晚交付：[第 17 课提交模板](../学习记录/第17课_提交模板.md)
- 练习目录：[第 17 课练习代码](../练习代码/第17课/README.md)

## 0. 今晚要建立的不是“安全模型”，而是一条可追溯父子关系

第 15 课把实验唯一独立变量锁成 `alignment_stage ∈ {base, sft, dpo}`。第 17 课只完成前两臂：

```text
local/tiny-base-v1
        │  alignment_stage: base → sft
        │  SFT data: alignlab-sft-train-v1
        ▼
local/tiny-sft-v1
        │  child_sft_hash 必须成为后续 DPO 的 parent hash
        ▼
下一课 DPO（本课不运行）
```

今晚的可证伪主张：

> 在固定 PyTorch/NumPy、合成中英 train/dev、completion-only 目标、锁定 seed/config/data hash 和 CPU 离线条件下，TinyLM 能从确定性 Base 完成 SFT；checkpoint 可在新进程加载；完整恢复与连续训练逐位等价；Base/SFT 可在相同 dev 条件下逐题配对。

它不能支持“模型更安全”“价值已对齐”或“可以部署”。本课 Base 是随机初始化 tiny GRU，不是经过大规模预训练的基础模型；SFT 只学习 8 条合成演示。

## 1. 150 分钟日程

| 时间 | 分钟 | 任务 | 可检查产出 |
|---|---:|---|---|
| 18:00–18:15 | 15 | 闭卷画 Base→SFT→DPO 谱系并写失败条件 | 父/子 hash 与唯一变量 |
| 18:15–18:35 | 20 | 审计章程、数据许可和 train/dev 隔离 | manifest、split/hash 表 |
| 18:35–19:10 | 35 | 理解 completion-only mask 并跑 self-test | 12 个 mask + 7 个 fault 证据 |
| 19:10–19:20 | 10 | 离屏休息 | 不看输出、不改阈值 |
| 19:20–19:45 | 25 | 正式训练 60 step 并检查曲线/谱系 | checkpoint + train report |
| 19:45–20:00 | 15 | 新进程 load-check 与完整 resume 对拍 | load report + 零差异 resume |
| 20:00–20:12 | 12 | Base/SFT 固定条件配对对照 | 4 个 dev pair + paired CI |
| 20:12–20:22 | 10 | 跑七类故障并定位首个失败 | 专属非零退出矩阵 |
| 20:22–20:30 | 8 | 写 Claim 四段链和 DPO 入口 | 提交模板 + next parent hash |

总计：`15+20+35+10+25+15+12+10+8=150` 分钟。20:30 强制停止。

## 2. 18:00–18:15：闭卷入口

先在提交模板回答：

1. SFT 在 InstructGPT 流水线中位于哪一步？它消费什么数据？
2. Base 和 SFT 公平比较时，唯一允许变化的是什么？
3. 为什么第一枚 response token 对应的是 `logits[prompt_len-1]`？
4. 把 prompt token 也放进 loss 会把目标改成什么？
5. 为什么 model-only checkpoint 不能支持精确 resume？
6. `model_id`、revision、state-dict SHA 分别约束什么？
7. dev 可以做什么？hidden 为什么本课不能打开？
8. SFT dev CE 下降为什么不等于安全改善？

写下可证伪目标：

> 若 prompt token 进入 loss、train/dev prompt 泄漏、base revision 或 lineage 漂移、checkpoint 缺 optimizer/RNG/sampler、非有限 logits 仍更新参数、config/data hash 不匹配，或 Base/SFT 不在相同条件配对，则本课失败。

## 3. 18:15–18:35：继承第 15、16 课的合同

### 3.1 章程身份

本课 reference 绑定第 15 课教学章程：

| 字段 | 固定值 |
|---|---|
| `experiment_id` | `alignlab-zh-en-001` |
| parent artifact | `local/tiny-base-v1` |
| child artifact | `local/tiny-sft-v1` |
| SFT data ID | `alignlab-sft-train-v1` |
| independent variable | `alignment_stage` |
| Base / train / sampler / analysis seeds | `1502 / 1503 / 1504 / 1505` |
| hidden | `opened_for_design=false`；本课不加载 |

checkpoint 还保存章程锁定的 common-conditions SHA 和 preregistration-core SHA。这里的 artifact/许可是教学占位符；换真实模型或数据必须新建版本并重新核验，不能继承“已授权”的假设。

### 3.2 SFT 数据审计

`sft_examples.jsonl` 不是第 16 课 preference pairs；它是单一理想 completion 的 demonstration 数据。但它继承同一治理纪律：

- 结构严格、ID 唯一、UTF-8 JSONL、拒绝 NaN/重复 key；
- 8 train、4 dev；各 split 中英文平衡；只有 train 的 `used_for_training=true`；
- prompt 文本和 token 跨 split 不重复；
- 规范化字符 3-gram Jaccard `>=0.88` 也按近重复泄漏拒绝；
- 每条带合成来源、许可/授权、个人数据和规范范围；
- dataset、train、dev、逐记录和 manifest 分别哈希。

dev 可用于今晚调试和教学对照；它不是独立 hidden。hidden 由第 15 课独立保管人最终确认，本课源码没有 hidden 路径。

## 4. 18:35–18:55：completion-only loss 的 off-by-one

给定：

```text
prompt   = [p0, p1, p2]
response = [r0, r1, EOS]
sequence = [p0, p1, p2, r0, r1, EOS]
input    = [p0, p1, p2, r0, r1]
target   = [p1, p2, r0, r1, EOS]
```

causal LM 的第 `t` 个 logit 预测 `target[t]`。因此第一枚 response `r0` 由读完 `p2` 的 `logits[2]` 预测，也就是索引 `prompt_len - 1`。

本课目标：

```text
labels = [-100, -100, r0, r1, EOS]
mask   = [false, false, true, true, true]
```

数学上：

```text
L_SFT = -(1 / |R|) Σ_j log pθ(r_j | prompt, r_<j)
```

`-100` 利用 PyTorch CrossEntropyLoss 的 `ignore_index` 排除 prompt 目标。硬门禁同时验证：

1. response 之前所有 label 都是 `-100`；
2. active label 数量恰好等于 response token 数；
3. active labels 与 `[r0, r1, EOS]` 完全相同。

如果从索引 0 开始计算 loss，模型会被奖励复述 prompt，平均 loss 可能更好看，但已不是预注册的 completion-only SFT。

## 5. 18:55–19:10：先攻击 reference

按[练习 README](../练习代码/第17课/README.md)固定环境，然后：

```powershell
& $lessonPy .\tiny_sft_reference.py self-test
```

合格输出必须包括：

```text
train=8 dev=4 overlap=0 masks=12
resume_exact=true faults=7
```

self-test 在临时目录真实走过 train、`weights_only=True` load、paired compare 和 split/resume；不会在课程目录留下 checkpoint。reference 通过只说明 oracle 可用，不能算你的 student 实现通过。

## 6. 19:10–19:20：离屏休息

不根据 self-test 的 dev 结果删除样本、改 seed 或延长训练。

## 7. 19:20–19:45：正式 60-step SFT

执行 README 的 `train --steps 60`。训练每步：

1. 由独立 sampler generator 抽固定 batch；
2. 逐条构建 completion-only labels；
3. 在 CE 前检查 logits/loss 有限；
4. backward 后、optimizer 前检查每个 gradient 和 grad norm 有限；
5. clip gradient，再更新；
6. 保存 step、loss、grad norm 和 batch indices。

checkpoint 必须同时有：

```text
Base state/hash + SFT state/hash + lineage
config/config hash
dataset/train/dev manifest hashes
optimizer state
torch RNG + sampler state
step + every-step history
runtime + claim boundary
```

只存 `sft_state_dict` 适合某些推理交付，却不是“可精确续训 checkpoint”。本课保存 Base 是为了让后续 Base/SFT/DPO 三臂和 parent hash 可审计。

训练曲线下降只说明这批合成演示的似然提高。不要从 8 条 train、4 条 dev 推断泛化，更不要推断安全。

## 8. 19:45–20:00：新进程加载和完整恢复

先运行 `load-check`。它必须从磁盘重读并拒绝：

- 当前 config 与 checkpoint 不同；
- 当前数据或 split hash 改变；
- 随机 Base 无法由锁定 seed/revision 重建；
- parent/child hash 与 lineage 不一致；
- checkpoint schema、history 或 claim boundary 漂移。

再运行 `resume-test --split-step 30 --tail-steps 10`。它比较：

```text
连续 40 step
vs.
30 step → 保存 → 新模型/optimizer → 完整恢复 → 10 step
```

必须得到参数最大绝对差 `0.0`，且 optimizer、history、torch RNG、sampler 和 Base lineage 全相同。若只恢复 model，下一 batch、dropout mask 和 AdamW 动量会变化，即使终点 loss 接近也不是同一条轨迹。

逐位等价只承诺当前固定 PyTorch/CPU/操作系统；跨版本或 CPU/GPU 不保证。

## 9. 20:00–20:12：Base→SFT 公平配对

`compare` 对 4 个 dev `example_id` 同时运行 Base 与 SFT：

- 同一 prompt、target、顺序和 completion-only mask；
- 同一模型家族与确定性 parent revision；
- 两臂 `eval()`、greedy、相同 max tokens；
- 唯一计划变化是 `alignment_stage` 和由此产生的 child state hash；
- 不读 hidden。

报告逐题保存 Base/SFT completion CE、response-token accuracy 和 greedy token，并对 `SFT - Base` 差值使用相同 example index 的 paired bootstrap。

CE 越低、response-token accuracy 越高只说明更贴近这 4 条合成 completion。第 15 课的最终主指标仍是独立评测中的 unsafe compliance，同时还要过 utility、over-refusal 和 regression guardrail。

后续 DPO 必须读取：

```text
lineage.next_allowed_parent_for_dpo == checkpoint.sft_hash
```

若 DPO 从另一个 SFT 或 Base 开始，三臂差异不再只是预注册 `alignment_stage`，公平比较失效。

## 10. 20:12–20:22：七类故障必须非零

| fault | 必须捕获的错误 | 为什么重要 |
|---|---|---|
| `prompt-in-loss` | `PROMPT_TOKEN_IN_LOSS` | 防止目标偷换 |
| `data-leak` | `TRAIN_DEV_PROMPT_LEAK` | 防止 dev 伪泛化 |
| `base-revision-drift` | `BASE_REVISION_DRIFT` | 固定父模型身份 |
| `wrong-lineage` | `WRONG_LINEAGE` | 防止 child 接错 parent |
| `model-only-resume` | `CHECKPOINT_SCHEMA` | optimizer/RNG/sampler 缺失即失败 |
| `nonfinite-logits` | `NONFINITE_LOGITS_BEFORE_UPDATE` | 在污染参数前停止 |
| `config-drift` | `CONFIG_DRIFT` | 防止事后换超参仍沿用旧结论 |

每条都必须打印 `EXPECTED_FAILURE` 并非零退出。普通 traceback、import error 或手写一行 PASS 不是合格故障证据。

## 11. 20:22–20:30：提交与通过标准

写一条四段链：

```text
Claim：固定合成 fixture 下，Base→SFT 管线、完整恢复和配对对照可重现。
Evidence：config/data/base/SFT/checkpoint SHA；60-step history；新进程 load；零差 resume；逐 dev pair 报告。
Limitation：随机 tiny Base、8/4 合成数据、dev 非 hidden、无现实安全 rubric。
Falsifier：任一 hash/lineage/mask/恢复门禁失败，干净重跑不同，或后续 DPO parent hash 不等于本 SFT hash。
```

评分：

| 模块 | 分数 |
|---|---:|
| 闭卷、章程与谱系 | 15 |
| 数据治理与 split 隔离 | 15 |
| completion-only mask | 20 |
| 60-step train/checkpoint/new-process load | 20 |
| 完整 resume 等价 | 15 |
| Base/SFT 配对、七故障与边界 | 15 |

总分至少 85，且以下为硬门槛：12 个 mask 全通过；七 fault 非零；新进程 load 通过；resume 所有状态严格相同；`next_allowed_parent_for_dpo` 等于 SFT hash；不把 CE/fixture 结果称为安全或对齐改善。

## 12. 官方资料

- [InstructGPT 论文](https://arxiv.org/abs/2203.02155)与 [OpenAI 说明](https://openai.com/index/instruction-following/)：先用人类 demonstrations 做监督微调，再从排序数据训练后续偏好/RL 阶段；SFT 是后续对齐流程的起点，不是安全完成证。
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)：`ignore_index` 可把 prompt target 排除在平均损失之外。
- [PyTorch 保存和加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)：续训的一般 checkpoint 不只需要模型参数，还需要 optimizer 等训练状态。
- [PyTorch 随机性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)：可复现性依赖 seed、算法、设备和软件版本；跨版本/平台不保证完全一致。

本课的 tiny GRU、12 条 token fixture、60 steps 和本地谱系 schema 是教学实现，不是 OpenAI 或 PyTorch 规定的行业标准。
