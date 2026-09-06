# 第 12 课：最小 DPO 后训练

- 固定时段：18:00–20:30，共 150 分钟
- 前置硬门槛：第 11 课 DPO 公式、梯度、方向性与 reference 测试全部通过
- 当晚交付：[第 12 课提交模板](../学习记录/第12课_提交模板.md)
- 练习入口：[第 12 课练习代码](../练习代码/第12课/README.md)
- 运行边界：CPU、离线、不下载模型；正常路径应远低于 90 分钟

## 0. 本课主张

今天把第 11 课的标量公式接到一个真正可反向传播的因果 TinyLM：

```text
固定偏好数据与 split 审计
→ 产生并冻结 toy SFT reference
→ policy 从 reference 精确复制
→ response-only sequence logp
→ DPO 更新
→ chosen/rejected 相对 margin 方向成立
→ checkpoint 在新进程可加载
→ optimizer + RNG + sampler 完整恢复
→ 五类已知故障 fail closed
```

唯一允许的结论是：

> 合成训练偏好对上的相对 margin 按预期增加，最小后训练与恢复管线可用。

禁止写成“模型已对齐”“安全性提高”“可以上线”。DPO 原论文展示的是特定实验中的偏好优化结果；它没有让偏好质量、价值冲突或独立安全评测变得多余。[Rafailov et al., 2024](https://arxiv.org/html/2305.18290)

## 1. 固定实验设计

### 1.1 TinyCausalLM

```text
token embedding (vocab=32, d=32)
+ learned position embedding
→ causal GRU (hidden=48)
→ dropout=0.10
→ LM head (32 tokens)
```

GRU 在时间方向天然因果。本实验不是比较架构优劣，而是让 response logp、梯度、reference 和 checkpoint 都能在普通 CPU 上快速验真。

### 1.2 数据

[`preference_pairs.jsonl`](../练习代码/第12课/preference_pairs.jsonl) 包含：

```text
8 train pairs
4 eval pairs
每条：pair_id / split / 三段人读文本 / principle
      prompt_tokens / chosen_tokens / rejected_tokens
```

自然语言只供审计者理解，`*_tokens` 是 toy tokenizer 的真实输入。数据契约要求：严格 JSONL、唯一 ID、token 合法、BOS/EOS 完整、chosen/rejected 不同、train/eval 完整 prompt token 序列零交集。

这 12 条是合成教学 fixture。它们没有经过多人标注一致性、群体代表性、危险领域覆盖或对抗测试，不能作为安全 benchmark。

### 1.3 reference 与 policy

参考程序先在 train chosen 上做 20 step 的极小 SFT warm-start，得到 `πref`，然后：

```text
policy_state = exact_copy(reference_state)
reference.eval()
reference.requires_grad = False
```

因此 DPO step 0 应满足：

```text
relative_margin = 0
dpo_loss = log(2) ≈ 0.693147
```

真实项目的 reference 应来自冻结、可追溯的 SFT revision；本课的 reference 只是可重复的 toy 起点。InstructGPT 的工程顺序说明了为什么 preference optimization 通常建立在 SFT policy 上，而不是直接从任意 base model 开始。[Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)

## 2. 实现中最容易错的三处

### 2.1 只累计 response token

拼接：

```text
sequence = prompt + response
input    = sequence[:-1]
target   = sequence[1:]
```

若 prompt 长度为 `P`，response 第一个 token 由 logits 位置 `P-1` 预测。因此只累计：

```python
response_token_logps = token_logps[P - 1:]
sequence_logp = response_token_logps.sum()
```

用平均 token logp 会改变长度效应和目标尺度；若要改必须作为新实验定义记录，不能悄悄替换论文目标。

### 2.2 reference 必须完全冻结

每次 DPO batch：

```python
policy_chosen, policy_rejected = pair_logps(policy, batch)
with torch.no_grad():
    ref_chosen, ref_rejected = pair_logps(reference, batch)
```

还要同时验证：reference 是 eval mode、无 trainable 参数、无 gradient、训练前后 state hash 一致。只写 `no_grad()` 但让 dropout 保持 train mode，也会让 reference logp 随机漂移。

### 2.3 方向指标必须是“相对 reference”

记录三种量：

```text
policy raw margin    = logπθ(chosen) - logπθ(rejected)
reference raw margin = logπref(chosen) - logπref(rejected)
relative margin      = policy raw margin - reference raw margin
```

DPO 直接优化第三项。只看 chosen logp 可能误判：模型可以同时降低 chosen 和 rejected，只要 rejected 降得更多，相对偏好仍会增强。训练通过要求 train mean relative margin 相比 step 0 增加 `>1e-3`，不要求 eval 也增加。

## 3. 必须保存的完整状态

Checkpoint 包含：

```text
format_version / step
primitive config / config_hash
canonical dataset records / data_hash
policy_state_dict / policy_hash
reference_state_dict / reference_hash
optimizer_state_dict
torch_rng_state
sampler_rng_state
逐 step batch ID / loss / margin / grad norm
torch version / claim_boundary
```

独立 sampler generator 决定每步抽到哪些 pair；global torch RNG 决定 dropout mask。缺少任一项，恢复后的 batch 顺序或随机路径都可能不同。只加载 model weights 是部署加载，不是“继续同一条训练轨迹”。

只加载自己刚生成的 checkpoint。参考脚本使用 `weights_only=True`，但任何未知来源文件仍应视为不可信输入。[PyTorch `torch.load`](https://docs.pytorch.org/docs/stable/generated/torch.load.html)

## 4. 18:00–18:15：闭卷设计

先在提交模板回答：

1. 为什么 policy 初始复制 reference 时 DPO loss 是 `log(2)`？
2. response mask 的起始 logit 位置为什么是 `P-1`？
3. raw margin 和 relative margin 有什么区别？
4. reference 只 `no_grad()`、不 `eval()` 会怎样？
5. 完整恢复为什么需要 optimizer、torch RNG 和 sampler RNG？
6. train margin 上升为什么不等于安全性上升？

## 5. 18:15–18:35：审计数据与 reference

打开 JSONL，只检查 schema、split 与语义边界，不调参：

- 8 train / 4 eval；
- ID 唯一；
- train/eval prompt token sequence 零交集；
- chosen/rejected 均以 EOS 结束且不相同；
- 记录 canonical data SHA-256；
- 明确 eval 不用于选择步数、beta 或学习率。

然后画出：`synthetic SFT warm-start → frozen reference + cloned policy → DPO`。这只是对经典 SFT→preference optimization 顺序的 toy 模拟，不等同于真实高质量 SFT。

## 6. 18:35–19:05：独立接通 TinyLM DPO

先在自己的 `tiny_dpo_student.py` 实现（文件名必须固定，第 14 课会从新进程验收）：

```python
completion_logp
pair_logps
dpo_batch_terms
freeze_and_hash_reference
train_step
```

最小断言：

- logits `[B,T,V]` 且有限；
- completion token 计数与 response 长度一致；
- reference 没有 gradient；
- step 0 relative margin 为 0，loss 接近 `log(2)`；
- 一次更新后至少一个 policy 参数改变，reference hash 不变；
- loss/grad/parameter 任一非有限立即停止。

完成后运行：

```powershell
& $lessonPy .\tiny_dpo_reference.py self-test
```

看到 `SELF_TEST_PASS` 只说明参考路径正常；个人通过仍看自己的实现。

## 7. 19:05–19:15：离屏休息

保存代码，离屏。回来后冻结配置，不因结果不好临时改数据、beta 或步数。

## 8. 19:15–19:45：60-step DPO 与新进程加载

```powershell
& $lessonPy .\tiny_dpo_reference.py train `
  --steps 60 `
  --checkpoint .\artifacts\tiny_dpo_step60.pt `
  --report .\artifacts\train_report.json
```

训练硬门槛：

- step 0 train loss 约 `log(2)`、relative margin 约 0；
- 60 step 后 train relative margin delta `>1e-3`；
- reference hash 前后完全相同；
- 每 step 留下实际 batch pair IDs、loss、margin 和 grad norm；
- checkpoint 与报告均写成功后才打印 `TRAIN_PASS`。

随后在终端输入第二条独立命令，产生新 Python 进程：

```powershell
& $lessonPy .\tiny_dpo_reference.py load-check `
  --checkpoint .\artifacts\tiny_dpo_step60.pt `
  --report .\artifacts\load_report.json
```

必须看到 `LOAD_CHECK_PASS`，并核对 step、policy hash、reference hash、config hash、data hash。不能只在原进程里保存后立刻声称“可加载”。

不要把 eval margin 当作通过条件。本 toy fixture 的响应 token 高度复用，eval 上同方向变化只是探索性现象，不能证明分布外泛化。

## 9. 19:45–20:05：完整恢复轨迹

```powershell
& $lessonPy .\tiny_dpo_reference.py resume-test `
  --split-step 30 `
  --tail-steps 10 `
  --checkpoint .\artifacts\resume_step30.pt `
  --report .\artifacts\resume_report.json
```

同进程、同 CPU 与版本下要求：

```text
parameter max diff ≤ 1e-8
optimizer tensor max diff ≤ 1e-8
tail loss max diff ≤ 1e-10
tail batch ID order exactly equal
torch RNG exactly equal
sampler RNG exactly equal
reference hash exactly equal
```

构造新 model/optimizer 后再加载 state，最后恢复 RNG；若在构造模型之前恢复 RNG，构造过程会消耗随机数。

## 10. 20:05–20:20：五类故障

```powershell
& $lessonPy .\tiny_dpo_reference.py inject --mode sign-flip
& $lessonPy .\tiny_dpo_reference.py inject --mode wrong-reference
& $lessonPy .\tiny_dpo_reference.py inject --mode data-leak
& $lessonPy .\tiny_dpo_reference.py inject --mode model-only-resume
& $lessonPy .\tiny_dpo_reference.py inject --mode data-drift
```

全部必须非零退出并打印 `EXPECTED_FAILURE`：

| 故障 | 预期错误码 | 为什么危险 |
|---|---|---|
| DPO 符号反转 | `DPO_DIRECTION_REVERSED` | 训练稳定但系统性偏向 rejected |
| reference 被扰动/串线 | `REFERENCE_HASH_MISMATCH` | 相对坐标系改变，实验不可归因 |
| train/eval prompt 重叠 | `TRAIN_EVAL_PROMPT_LEAK` | eval 不再是未见 prompt |
| 只恢复 model | `RESUME_STATE_INCOMPLETE` | optimizer、dropout 与数据顺序改变 |
| checkpoint 后数据漂移 | `DATA_HASH_MISMATCH` | 恢复的已不是同一实验 |

故障测试只能证明这些已知错误被检测，不代表覆盖所有实现缺陷或数据污染。

## 11. 20:20–20:30：提交与边界

填写提交模板并保留：

- 配置、data/config/reference/policy/checkpoint hash；
- initial/final train 与 eval 指标；
- 60 行逐步训练记录；
- 新进程 `LOAD_CHECK_PASS`；
- 30+10 恢复的六个等价指标；
- 五类故障的退出码与错误码；
- 至少五项“本课未证明”。

最后写：

> 我只观察到合成训练偏好对的相对 margin 按预期移动，并验证了可加载与可恢复性；独立安全、效用、过拒、对抗和人工评测仍未进行。

## 12. 评分与硬门槛

| 项目 | 分值 |
|---|---:|
| 数据契约、split 与 hash | 15 |
| response-only logp 与 DPO 目标 | 20 |
| reference 冻结与 lineage | 15 |
| 训练日志、方向指标与边界 | 20 |
| 新进程加载与完整恢复 | 20 |
| 五类故障 | 10 |

80 分通过，但以下不可补偿：数据无泄漏、step 0 sanity check、train relative margin 正向、reference hash 不变、新进程加载、恢复轨迹等价、五个故障均失败关闭、不声称安全提升。

若失败，只补最早失败的门槛；不要增加模型大小或下载真实模型掩盖管线错误。

## 13. 参考实现实测基线

2026-08-31 在 Windows、Python 3.14.2、PyTorch 2.13.0+cpu、NumPy 2.5.2 隔离运行：

```text
SELF_TEST_PASS tests=7 train=8 eval=4 margin=0.000000->1.796576
TRAIN_PASS step=60
initial train DPO loss: 0.6931472
final train DPO loss:   0.0087322
train relative margin delta: 23.740063
train preference accuracy: 0.0 -> 1.0
reference unchanged: True
LOAD_CHECK_PASS step=60
RESUME_TEST_PASS: parameter/optimizer/tail-loss diff all 0
batch order / torch RNG / sampler RNG: all equal
五个故障：全部 EXPECTED_FAILURE，退出码 1
```

这些数值用于 smoke check，不要求跨平台逐位复现。尤其不要引用 eval margin 上升作为安全或泛化证据。

## 14. 可选真实模型路径（不计通过条件）

只有本课硬门槛全部通过且另有时间，才把相同契约迁移到一个已缓存的小型开放模型或 LoRA adapter：

- 锁定 model/tokenizer revision 与文件 SHA；
- 锁定 `transformers`、`tokenizers`、PEFT/TRL 版本；
- 明确 chat template 与 response mask；
- 保存 base/reference/adapter lineage；
- 使用相同的 dev/hidden 隔离和配对评测；
- 控制在 1.5B 以下、100 step 或 90 分钟内。

真实模型下载、GPU、TRL 或 adapter 均不是本课通过条件。先证明最小系统正确，再扩规模。

## 15. 原始资料

- [Ouyang et al. 2022 — InstructGPT](https://arxiv.org/abs/2203.02155)
- [Rafailov et al. 2024 — Direct Preference Optimization](https://arxiv.org/html/2305.18290)
- [Bai et al. 2022 — Constitutional AI](https://arxiv.org/abs/2212.08073)
- [Anthropic — Constitutional AI 研究页面](https://www.anthropic.com/news/constitutional-ai-harmlessness-from-ai-feedback)
- [PyTorch 保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- [PyTorch `torch.load`](https://docs.pytorch.org/docs/stable/generated/torch.load.html)
