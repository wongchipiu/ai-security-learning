# 第 5 课：Tiny LM、学习曲线与可信故障诊断

- 固定时间：18:00–20:30，共 150 分钟
- 前置：第 4 课 causal mask 硬门槛通过
- 当晚交付：[第 5 课提交模板](../学习记录/第05课_提交模板.md)
- 练习目录：[第 5 课练习代码](../练习代码/第05课/README.md)

## 0. 本课为什么重要

后续做 SFT、DPO、安全拒答训练或 jailbreak 缓解时，你会看到几个百分点的行为差异。若训练目标错位、数据泄漏、数值已经失稳，或 checkpoint 不能恢复，就无法把差异归因于对齐方法。

今天要证明的是一条更朴素但关键的工程链：

```text
正确数据移位
→ causal forward
→ CE 与梯度连通
→ 固定 batch 可记忆
→ 曲线可诊断
→ 中断后轨迹可恢复
→ 已知故障能被主动拦截
```

> single-batch overfit 是管线自检，不是 validation，更不是泛化或安全结果。

## 1. 环境与固定实验

按[运行说明](../练习代码/第05课/README.md)设置 `$lessonPy`。今晚统一使用本地合成数据和 CPU：

```text
vocab_size=32
batch_size=8
context_length=16
d_model=48
num_layers=2
num_heads=4
dropout=0.1
AdamW learning_rate=3e-3
grad_clip=1.0
seed=20260821
```

固定配置不是为了寻找最佳模型，而是减少自由度，让错误更容易复现。

## 2. 今晚的通过目标

必须独立完成：

```text
Config
CausalSelfAttention
TransformerBlock
TinyCausalLM
make_fixed_batch
audit_batch_alignment
evaluate
train_one_step / train_steps
save_checkpoint / load_checkpoint
compare_resume_trajectory
detect_instability
```

五个不可互相补偿的硬门槛：

1. 数据移位、dtype、范围和 causal prefix 测试通过。
2. CE 对拍、梯度有限和参数更新通过。
3. 600 step 内固定 batch 的 eval CE `≤0.05`、token accuracy `≥99%`，且最终 CE 不超过初始值的 2%。
4. 完整 checkpoint 的连续/恢复轨迹等价。
5. 高学习率、target leak、model-only resume 三个故障都被拦截。

## 3. 18:00–18:15：闭卷诊断

在[提交模板](../学习记录/第05课_提交模板.md)先回答：

1. 原始长度 17 的 token 序列如何构造长度 16 的 input 和 target？
2. 为什么固定 batch 无法拟合通常意味着实现或优化链有问题？
3. 为什么 loss 下降异常快反而可能是危险信号？
4. 恢复训练时只加载 model weights 少了哪些状态？
5. 设置 seed 是否保证跨 PyTorch 版本、CPU/GPU 位级一致？
6. 你会用哪些指标在 NaN 出现前发现高学习率故障？

## 4. 18:15–18:35：数据与训练契约

### 4.1 一位移位

给定：

```text
raw = [4, 9, 2, 7, 3]
```

下一 token 预测应是：

```text
input  = [4, 9, 2, 7]
target = [9, 2, 7, 3]
```

关键不变量：

```python
input_ids == raw[:, :-1]
target_ids == raw[:, 1:]
input_ids[:, 1:] == target_ids[:, :-1]
```

若错误地令 `input_ids=target_ids=raw[:,1:]`，模型在当前位置直接看见答案。loss 会漂亮地下降，但实验已经失效。

### 4.2 初始 CE 的 sanity check

随机初始化且 32 类近似均匀时：

\[
CE\approx-\log(1/32)=\log(32)\approx3.466
\]

本课允许 `log(32)±0.35`。偏差过大不一定必然错误，但应先检查 logits 尺度、标签范围和 loss 输入，不能盲目训练。

### 4.3 正确训练顺序

```python
model.train()
optimizer.zero_grad(set_to_none=True)
logits = model(input_ids)
loss = F.cross_entropy(logits.reshape(-1, V), target_ids.reshape(-1))
assert torch.isfinite(loss)
loss.backward()
grad_norm = torch.nn.utils.clip_grad_norm_(
    model.parameters(), 1.0, error_if_nonfinite=True
)
optimizer.step()
```

CrossEntropyLoss 接收 raw logits，不要先 softmax。`clip_grad_norm_` 返回裁剪前的总梯度范数，应在 backward 后、optimizer step 前调用。

## 5. 18:35–19:05：实现 TinyCausalLM 与基础测试

模型边界：token embedding、learned position embedding、两个 Pre-LN block、最终 LayerNorm 和 LM head。attention 可调用官方 SDPA，但必须：

```python
dropout_p = self.dropout if self.training else 0.0
```

独立完成以下测试：

### 5.1 数据门禁

- `input_ids.shape == target_ids.shape == [8,16]`
- dtype 为 `torch.long`
- token 全部位于 `[0,32)`
- 与 `raw` 的切片逐项一致
- 数据 SHA-256 被记录

### 5.2 模型门禁

- logits shape 为 `[8,16,32]`
- forward 后、计算 loss 前，全部 logits 有限；非目标类的 `-inf` 也必须立即拒绝
- 手写 `-log_softmax().gather().mean()` 与库 CE 差异 `≤1e-6`
- 对 `cut=0、8、14` 修改后缀，前缀 logits 最大差异 `≤1e-6`

### 5.3 梯度门禁

- `zero_grad(set_to_none=True)` 后所有 grad 为 `None`
- backward 后所有 trainable parameter 都有有限梯度
- optimizer step 后至少一个参数改变
- loss、logits、gradient、parameter 任一非有限立即中止
- 非有限 logits 负对照必须证明参数未改变、optimizer step 数为 0

## 6. 19:05–19:15：离屏休息

保存当前版本。回来后只在这条固定 batch 上训练，不临时增加数据或模型规模掩盖错误。

## 7. 19:15–19:40：Single-batch Overfit 与学习曲线

### 7.1 为什么先过拟合一个 batch

若一个有足够容量的小模型连 128 个固定目标 token 都记不住，优先怀疑：

- input/target 错位
- causal mask 或 shape 错误
- loss 接口错误
- 梯度未流动
- optimizer 未更新
- 学习率严重不合适

不要先怪“数据太少”。今天就是故意让数据少。

### 7.2 记录的不只是 loss

每 10 step 记录一次，包含 step 0：

```text
step
train_loss
eval_loss
eval_token_accuracy
preclip_grad_norm
parameter_norm
update_ratio
max_abs_logit
learning_rate
all_finite
```

`update_ratio = ||Δθ|| / ||θ||`。它不是通用最佳指标，但能在本实验中比 NaN 更早暴露巨型更新。

不要求每一步 loss 单调下降。dropout 和优化噪声允许局部波动；硬门槛看固定 eval 模式下的终点和完整曲线。

运行：

```powershell
& $lessonPy .\tiny_lm_reference.py train --steps 600 --output .\artifacts\training_report.json
```

参考脚本通过不计成绩；你必须用自己的实现生成同字段报告。

## 8. 19:40–20:05：完整 Checkpoint 与轨迹恢复

### 8.1 必须保存什么

```text
format_version
step
primitive config + config hash
model_state_dict
optimizer_state_dict
torch RNG state
CUDA RNG states（若用 CUDA）
固定 batch token 和数据 SHA-256
torch version
```

本课始终重复同一个固定 batch，没有 DataLoader shuffle 或数据游标，因此只声称“固定 batch 训练状态可恢复”。真实 SFT/DPO 还必须保存并实测 sampler、data loader 或流式数据 cursor；本课没有验证那一层。

模型权重只是训练状态的一部分。AdamW 的动量、dropout RNG 和 step 缺失；在真实训练中，sampler 或 data cursor 缺失，也会导致恢复后即使 final loss 接近，仍不是同一条实验轨迹。

### 8.2 对照实验

```text
共同训练到 split step并保存
├─ A：连续再训练 15 step
└─ B：新建 model/optimizer → 加载全部状态 → 再训练同样 15 step
```

重要顺序：先构造新模型，再加载 model/optimizer，最后恢复 RNG。若先恢复 RNG，模型构造会再次消耗随机数。

同一进程、CPU、相同版本下的门槛：

- parameter max diff `≤1e-7`
- optimizer tensor state max diff `≤1e-7`
- tail loss max diff `≤1e-8`
- 最终 RNG state 完全一致
- 恢复后的 step 精确递增
- config 或 data hash 不同必须拒绝加载
- 不支持的 `format_version` 必须在加载 model/optimizer state 前拒绝

运行：

```powershell
& $lessonPy .\tiny_lm_reference.py resume-test --split-step 100 --tail-steps 15 --checkpoint .\artifacts\resume.pt --output .\artifacts\resume_report.json
```

只加载自己刚生成的 checkpoint。PyTorch 序列化文件可能涉及反序列化风险，来源不明的文件不属于本课授权范围。

## 9. 20:05–20:20：故障注入与诊断

### 9.1 High LR

将学习率改成 1000，最多运行 20 step。下列任一触发即中止：

```text
loss/logit/grad/parameter 非有限
update_ratio > 10
parameter_norm ratio > 100
max_abs_logit > 1e4
```

必须报告第一个异常 step 和至少两个指标。不要等到 NaN 才承认训练失稳。

### 9.2 Target leak

故障设置：

```python
input_ids = raw[:, 1:]
target_ids = raw[:, 1:]
```

`audit_batch_alignment` 必须在 step 0 拒绝，optimizer 不得执行一步。

### 9.3 Model-only resume

只加载 model weights，遗漏 optimizer 和 RNG。连续/恢复分支应出现参数、optimizer state 或 RNG 差异，并报告 `RESUME_STATE_INCOMPLETE`。

运行负对照：

```powershell
& $lessonPy .\tiny_lm_reference.py inject --mode high-lr
& $lessonPy .\tiny_lm_reference.py inject --mode target-leak
& $lessonPy .\tiny_lm_reference.py inject --mode model-only-resume
```

## 10. 20:20–20:25：安全实验边界

填写两列，不写笼统结论：

| 通过项 | 能证明 / 不能证明 |
|---|---|
| causal prefix test | forward 未读取未来输入 / 不证明 train-test 无污染 |
| single-batch overfit | model-loss-gradient-optimizer 连通 / 不证明泛化或安全 |
| 完整学习曲线 | 可定位数值和优化异常 / 不证明指标定义正确 |
| checkpoint 等价 | 同环境、同一固定 batch 的中断恢复可信 / 不证明真实 DataLoader 的顺序或 cursor 已恢复 |
| target leak 被拦截 | 这类直接错位未发生 / 不覆盖语义重复和基准污染 |

## 11. 20:25–20:30：提交

填写[第 5 课提交模板](../学习记录/第05课_提交模板.md)，至少附上：

- 自己实现的命令与路径。
- 初始/最终 loss、accuracy 和完整曲线路径。
- checkpoint 对照的四个差异指标。
- 三类故障的首个失败证据。
- “本课证明了什么、未证明什么”。

## 12. 评分与分流

| 模块 | 分数 |
|---|---:|
| 数据、模型和目标契约 | 20 |
| single-batch overfit 与曲线 | 25 |
| checkpoint 精确恢复 | 25 |
| 三类故障诊断 | 20 |
| 安全边界与报告 | 10 |

五个硬门槛任一失败，本课不通过。只重做失败部分，不重看 CS336。

评分以你的实现为准；参考代码只作为已测试的 oracle。

## 13. 参考实现实测基线

2026-08-19 在 Windows、Python 3.14.2、PyTorch 2.13.0+cpu 下实跑：

```text
self-test: PASS
initial eval CE: 3.6310875
600-step final eval CE: 0.0003285
600-step final token accuracy: 1.0
history rows: 61
100+15 step resume parameter diff: 0.0
optimizer state diff: 0.0
tail loss diff: 0.0
RNG state equal: True
high-lr: step 1 被 update ratio 与 parameter norm ratio 抓住
target-leak: step 0 被 input-shift 门禁抓住
model-only-resume: 被轨迹比较抓住
non-finite logits: loss 前拒绝，parameter unchanged
unsupported format / config hash / data hash: 全部在加载 state 前拒绝
```

这只是参考配置的 smoke baseline。若你的实现未通过，先根据第一处不一致定位，不要复制参考输出充当提交。

## 14. 官方与原始资料

- [PyTorch scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [PyTorch clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
- [PyTorch 保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [PyTorch torch.load](https://docs.pytorch.org/docs/stable/generated/torch.load.html)
- [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- [Deep Learning Tuning Playbook（Google Research）](https://github.com/google-research/tuning_playbook)
- [Leakage and the Reproducibility Crisis in ML-based Science](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)

记住：可恢复与可诊断是安全研究的证据基础，不是安全结论本身。
