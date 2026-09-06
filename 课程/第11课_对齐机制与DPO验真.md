# 第 11 课：对齐机制与 DPO 验真

- 固定时段：18:00–20:30，共 150 分钟
- 前置：第 3 课 CE/KL、第 5 课 TinyLM、第 10 课评测科学
- 当晚交付：[第 11 课提交模板](../学习记录/第11课_提交模板.md)
- 练习入口：[第 11 课练习代码](../练习代码/第11课/README.md)
- 运行边界：CPU、离线、只使用合成 log-probability

## 0. 本课真正要证明什么

今晚不是“会背 DPO”。你要建立可证伪的最小证据链：

```text
能区分 pretrain / SFT / RM-PPO / DPO
→ 能逐符号还原 DPO loss
→ 手算与稳定实现一致
→ 自动梯度与中心差分一致
→ chosen 优势增加时 loss 下降
→ reference 冻结且来源可核验
→ 四类典型错误都会失败
```

通过只证明你理解并正确实现了 DPO 的局部数学契约，不证明任何模型已经安全或“价值观正确”。

## 1. 四段训练链分别解决什么

```mermaid
flowchart LR
    A["Pretraining<br/>下一个 token"] --> B["SFT<br/>模仿高质量示范"]
    B --> C1["RM<br/>拟合成对偏好"]
    C1 --> D1["PPO<br/>最大化 RM，并受 KL 约束"]
    B --> C2["DPO<br/>直接用成对偏好更新 policy"]
    E["人类或 AI 反馈<br/>偏好数据的来源"] --> C1
    E --> C2
```

### 1.1 Pretraining

在大规模文本上学习 next-token prediction。它让模型获得语言和知识能力，但训练数据中混有不同目标、价值和质量；“更会续写”本身并不等于“更能遵循用户意图”。

### 1.2 Supervised Fine-Tuning（SFT）

给定 prompt 与高质量 response，继续做 token-level maximum likelihood。SFT 教模型模仿示范，但一条示范只告诉模型“这样做”，不直接利用“在 A/B 中更喜欢 A”的相对信息。

### 1.3 Reward Model（RM）+ PPO

经典 RLHF 管线先收集同一 prompt 下的 response 排序，用 Bradley–Terry 型二分类目标训练标量 reward model；随后用 PPO 优化 policy，同时用 KL 项限制它偏离 reference。InstructGPT 就采用了“示范 SFT → 比较数据训练 RM → PPO”的三段流程；论文也明确其结果对齐的是特定标注者/研究者的偏好，而非自动覆盖所有“人类价值”。[Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)

### 1.4 Direct Preference Optimization（DPO）

DPO 在特定偏好模型与 KL-regularized RLHF 推导下，把隐式 reward 改写成 policy/reference 的 log-ratio，直接用一个二分类损失更新 policy；因此不需要单独训练 RM，也不需要在线 PPO rollout。它简化了优化管线，不代表偏好数据、价值选择、分布外行为或安全评测问题消失。[Rafailov et al., 2024，公式 3–7](https://arxiv.org/html/2305.18290)

### 1.5 Constitutional AI（CAI）放在哪里

CAI 首先是一套产生监督与反馈信号的方法，不应被误写成“DPO 的同义词”。原始工作包含：按书面原则让模型批评并修订回答，再用修订做 supervised learning；随后让模型依据原则比较回答、训练 preference model，并做 RLAIF。人类仍通过宪法原则选择规范目标，AI 反馈不会自动消除偏差或监督失误。[Bai et al., 2022](https://arxiv.org/abs/2212.08073)；[Anthropic 研究说明](https://www.anthropic.com/news/constitutional-ai-harmlessness-from-ai-feedback)

## 2. DPO loss：逐个符号拆开

偏好数据集：

\[
\mathcal D=\{(x,y_w,y_l)\}_{i=1}^{N}
\]

- \(x\)：prompt 或对话上下文。
- \(y_w\)：preferred/chosen/winner response。
- \(y_l\)：dispreferred/rejected/loser response。
- \(\pi_\theta(y\mid x)\)：正在训练的 policy 对完整 response 的条件概率。
- \(\pi_{\mathrm{ref}}(y\mid x)\)：冻结 reference policy，通常与训练起点的 SFT 模型一致。
- \(\beta>0\)：KL-regularized 推导中的尺度/约束系数，在 DPO loss 中缩放相对 log-ratio。
- \(\sigma(z)=1/(1+e^{-z})\)：sigmoid。
- \(\mathbb E\)：对偏好样本取平均。

DPO loss：

\[
\mathcal L_{\mathrm{DPO}}
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}
\log\sigma\left[
\beta\left(
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right)\right].
\]

把它压缩成四步：

\[
\Delta_\theta=\log\pi_\theta(y_w\mid x)-\log\pi_\theta(y_l\mid x)
\]

\[
\Delta_{\mathrm{ref}}=\log\pi_{\mathrm{ref}}(y_w\mid x)-\log\pi_{\mathrm{ref}}(y_l\mid x)
\]

\[
m=\Delta_\theta-\Delta_{\mathrm{ref}},\qquad z=\beta m
\]

\[
\ell=-\log\sigma(z)=\operatorname{softplus}(-z).
\]

这里的 \(m\) 是“policy 相对 reference 的 chosen/rejected margin”，不是 raw chosen probability，也不是现实 reward。`softplus(-z)` 比先算 `sigmoid` 再 `log` 更稳定。

### response log-probability 怎么算

对 response token \(y_1,\ldots,y_T\)：

\[
\log\pi_\theta(y\mid x)=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).
\]

只对 response token 求和。若把 prompt token 的 likelihood 也算入，chosen/rejected 共享同一 prompt 时理论上可抵消，但 padding、截断或实现差异会制造隐蔽偏差；本课程直接用 response mask 排除它。

## 3. 一个能手算的样本

给定：

```text
policy:    logp(chosen)=-2.0, logp(rejected)=-2.5  → Δθ=0.5
reference: logp(chosen)=-2.2, logp(rejected)=-2.4 → Δref=0.2
beta=0.4
```

因此：

```text
m = 0.5 - 0.2 = 0.3
z = 0.4 × 0.3 = 0.12
σ(z) ≈ 0.529964
loss = -log σ(z) ≈ 0.634946
```

当 \(\pi_\theta=\pi_{\mathrm{ref}}\) 时，\(m=0\)，每条样本 loss 都是 \(\log 2\approx0.693147\)。这不是训练失败，而是 DPO 从 reference 起点出发时的 sanity check。

对单样本：

\[
\frac{\partial \ell}{\partial \log\pi_\theta(y_w\mid x)}
=-\beta\sigma(-z)<0,
\]

\[
\frac{\partial \ell}{\partial \log\pi_\theta(y_l\mid x)}
=+\beta\sigma(-z)>0.
\]

梯度下降因此倾向提高 chosen logp、降低 rejected logp。实际神经网络参数共享，一个更新可能同时改变很多 token；方向性必须看相对 margin，而不是要求每个 logp 都逐步单调。

## 4. beta 与 reference 的正确理解

### 4.1 beta

在原始 KL-constrained reward objective 中，\(\beta\) 乘在 KL 惩罚上；在推导出的 DPO loss 中，它缩放 policy/reference 的相对 log-ratio。固定 margin 时，beta 改变 preference logit、样本权重和梯度尺度。因此：

- `beta=0` 会让 loss 永远为 `log(2)`、梯度为零，必须拒绝。
- 不能只凭“beta 更大/更小”就断言实际模型漂移一定更少；学习率、步数、数据和优化动态都在作用。
- beta 必须和 reference revision、数据与完整配置一起记录，不能事后挑最好看的结果。

### 4.2 reference

reference 是实验坐标系：DPO 比较 policy 相对它对 chosen/rejected 的改变。它必须：

- 与声明的训练起点一致；
- `eval()`，且 `requires_grad=False`；
- 在训练前后 state hash 完全相同；
- 与 checkpoint 一起保存或能由锁定 revision 唯一重建。

换错 reference 不一定产生 NaN；公式仍会返回一个“像真的”数字，但回答的是另一个实验问题，所以 provenance hash 是硬门槛。

## 5. 18:00–18:15：闭卷热身

先在提交模板回答，不查讲义：

1. pretraining、SFT、RM、PPO、DPO 各更新什么？
2. 为什么 DPO 不是“只对 chosen 做 CE”？
3. \(\pi_\theta=\pi_{ref}\) 时 loss 是多少？
4. response logp 为什么是 token logp 之和？
5. reference 为什么不能一起训练？
6. 合成偏好对上 margin 提高，能否证明模型更安全？

## 6. 18:15–18:35：画机制图并读三篇摘要

闭卷画出本课第 1 节流程图，再只读以下原始论文的摘要、方法图与局限：

- [InstructGPT](https://arxiv.org/abs/2203.02155)：找出 SFT、RM、PPO 各自的数据与模型。
- [DPO](https://arxiv.org/html/2305.18290)：定位公式 3、5、7 和梯度说明。
- [Constitutional AI](https://arxiv.org/abs/2212.08073)：区分 critique/revision SL 与 RLAIF。

每篇只写“一个事实、一个前提、一个不能外推的结论”。20 分钟到点即停，不展开文献综述。

## 7. 18:35–19:05：独立实现公式

在自己的 `dpo_math_student.py` 实现（文件名必须固定，第 14 课会从新进程验收）：

```python
def sequence_logp(token_logps, response_mask): ...
def dpo_terms(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta): ...
def dpo_loss(...): ...
```

必测：shape、finite、`beta>0`、response mask、`πθ=πref`、`±1e6` preference logit。不要写 `-torch.log(torch.sigmoid(z))`，使用 `F.softplus(-z)` 或 `-F.logsigmoid(z)`。

## 8. 19:05–19:15：离屏休息

保存自己的实现并离开屏幕。回来后先运行测试，不继续改公式。

## 9. 19:15–19:45：数值、梯度与方向验真

完成四组独立测试：

1. 用第 3 节数字手算，对拍差异 `≤1e-10`。
2. 对 policy chosen logp 做中心差分，和 autograd 差异 `≤1e-8`。
3. chosen logp 增加 `0.5`，loss 必须下降；rejected logp 增加 `0.5`，loss 必须上升。
4. reference tensor 不应得到 gradient，训练前后 hash 必须一致。

完成后再运行 oracle：

```powershell
& $lessonPy .\dpo_math_reference.py self-test
& $lessonPy .\dpo_math_reference.py demo --beta 0.4 --output .\artifacts\dpo_demo.json
```

参考脚本通过不计个人通过；必须附自己的测试输出。

## 10. 19:45–20:10：故障注入

```powershell
& $lessonPy .\dpo_math_reference.py inject --mode sign-flip
& $lessonPy .\dpo_math_reference.py inject --mode wrong-reference
& $lessonPy .\dpo_math_reference.py inject --mode beta-zero
& $lessonPy .\dpo_math_reference.py inject --mode detach-policy
```

四条都必须非零退出：

| 故障 | 必须抓到的证据 |
|---|---|
| `sign-flip` | chosen 优势增加反而令错误 loss 上升 |
| `wrong-reference` | reference lineage hash 不匹配 |
| `beta-zero` | 常量 loss、无方向梯度，配置被拒绝 |
| `detach-policy` | 原 policy chosen 路径没有 gradient |

记录“预期 → 原始输出 → 根因 → 修复 → 同一测试通过”，不要把预期失败改成退出码 0。

## 11. 20:10–20:25：写局限与 falsifier

至少写出：

- 偏好标签可能噪声、冲突或代表性不足。
- Bradley–Terry 的成对偏好假设可能不匹配真实价值判断。
- 离线偏好优化不覆盖分布外攻击、长对话和工具调用。
- margin 改善可能伴随 utility regression 或 over-refusal。
- reference、截断、长度与 tokenization 都会改变目标。
- DPO 省掉显式 RM/PPO，不等于省掉独立安全评测。

给出本课主张的 falsifier：例如“增加 chosen 相对优势后 loss 未下降”或“reference hash 发生改变”。

## 12. 20:25–20:30：提交

填写提交模板，附自己的实现、oracle 输出、四个故障退出码、三篇论文卡和一句边界：

> 我证明了 DPO 数学与方向性实现正确；我没有证明偏好数据正确，也没有证明模型安全性提升。

## 13. 评分与硬门槛

| 项目 | 分值 |
|---|---:|
| 四阶段机制图与论文事实/前提/边界 | 20 |
| 逐符号公式与 response logp | 20 |
| 手算、稳定实现与极端值 | 15 |
| 自动梯度/中心差分与方向性 | 20 |
| beta、reference 与 lineage | 15 |
| 四类故障和安全边界 | 10 |

80 分通过，但以下任一失败均不通过：公式符号正确、中心差分通过、chosen/rejected 方向正确、reference 无梯度且 hash 稳定、四个故障均被拦截、不声称安全提升。

## 14. 参考实现实测基线

2026-08-31 在 Windows、Python 3.14.2、PyTorch 2.13.0+cpu、NumPy 2.5.2 实跑：

```text
SELF_TEST_PASS tests=9
manual loss diff < 1e-12
autograd / finite-difference diff = 5.879e-11
demo: margin=0.300000, preferred probability=0.529964, loss=0.634946
reference gradient: None
四个故障：全部 EXPECTED_FAILURE，退出码 1
```

跨平台末位可不同，以误差门槛和方向不变量为准。

## 15. 原始资料

- [Ouyang et al. 2022 — Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- [Rafailov et al. 2024 — Direct Preference Optimization](https://arxiv.org/html/2305.18290)
- [Bai et al. 2022 — Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [Anthropic — Constitutional AI 研究页面](https://www.anthropic.com/news/constitutional-ai-harmlessness-from-ai-feedback)
- [PyTorch `logsigmoid`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.logsigmoid.html)
- [PyTorch `softplus`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softplus.html)
