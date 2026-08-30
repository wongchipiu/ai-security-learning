# 第 3 课：CE、KL、概率校准与 Bootstrap 置信区间

- 学习时段：18:00–20:30，共 150 分钟
- 运行范围：CPU、本地合成的安全分类器输出
- 前置：第 2 课的 PyTorch 环境；不需要训练新模型
- 当晚目标：把 logits 转换成可审计的点估计、可靠性表和不确定性结论

## 0. 本课为什么重要

安全评测最危险的错误之一，是把一个平均分直接写成“模型更安全”。你至少要回答四个问题：

1. 这个分数到底测量什么？
2. 实现是否数值稳定、方向正确？
3. 样本有限时，结论有多不确定？
4. 指标改善是否真的支持安全主张，还是仅仅改善了概率表达？

本课建立下面的证据链：

```mermaid
flowchart LR
    A["Logits 与标签"] --> B["CE / KL 数值验真"]
    B --> C["NLL / Brier / ECE"]
    C --> D["Reliability table"]
    D --> E["配对 Bootstrap CI"]
    E --> F["无泄漏 K-fold 校准"]
    F --> G["支持或不支持主张"]
```

## 1. 课前环境

本课只依赖 Python 和 PyTorch 2.13。若已经完成第 2 课，优先复用它的虚拟环境：

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第03课"
$lessonPy = "..\第02课\.venv\Scripts\python.exe"
& $lessonPy metrics_reference.py self-test
```

若该环境不存在，再为本课创建：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy metrics_reference.py self-test
```

环境问题超过 30 分钟就停止，把完整错误贴回来。本课不需要 CUDA、NumPy、SciPy 或网络数据。

## 2. 今晚的通过目标

1. 手写稳定 Cross-Entropy，并与 PyTorch 的值和梯度一致。
2. 正确计算 `KL(P‖Q)` 与 `KL(Q‖P)`，不会写反 `F.kl_div` 参数。
3. 生成 NLL、Brier、ECE 和 10 桶 reliability table。
4. 用 5、10、20 桶展示 ECE 对分箱的敏感性。
5. 用固定 seed 生成可重复的 percentile Bootstrap 95% CI。
6. 对同一批样本的两个输出使用配对重采样。
7. 用无泄漏 5-fold cross-fitting 选择温度并生成 OOF 预测。
8. 明确写出：“校准改善不等于安全性改善”。

## 3. 18:00–18:15：闭卷热身

不要查讲义，先在[第 3 课提交模板](../学习记录/第03课_提交模板.md)回答：

1. 对 logits `[2,1,0]`、目标类别 0，CE 大约是多少？
2. 为什么 `log(softmax(logits))` 可能不如 `log_softmax(logits)` 稳定？
3. `KL(P‖Q)` 与 `KL(Q‖P)` 是否相等？
4. 90% accuracy、平均 confidence 也是 90%，是否足以证明校准良好？
5. A/B 使用同一批样本时，Bootstrap 应独立抽两批还是共享同一批索引？
6. Bootstrap 与 K-fold 分别回答什么问题？

## 4. 18:15–18:40：CE 与 KL

### 4.1 从 logits 稳定计算 Cross-Entropy

对第 `i` 条样本，类别 logits 为 `z_i`，真实类别为 `y_i`：

\[
CE_i=\log\sum_c e^{z_{i,c}}-z_{i,y_i}
\]

对于 `[2,1,0]`、目标类别 0：

\[
CE=\log(e^2+e^1+e^0)-2\approx 0.4076
\]

代码不要直接对极大 logits 求指数。先减去每行最大值 `m`：

\[
\log\sum_c e^{z_c}=m+\log\sum_c e^{z_c-m}
\]

`CrossEntropyLoss` 接收 raw logits；类别索引标签时，它等价于 `LogSoftmax + NLLLoss`。CE 会重罚高置信错误，但它仍然只是平均概率损失，不等于某个拦截阈值下的漏检率。

### 4.2 CE 的梯度也要交叉核验

只比较最终数值不够。你的实现还必须：

- 与 `torch.nn.functional.cross_entropy` 的值相差不超过 `1e-10`。
- 关于 logits 的 gradient 最大差异不超过 `1e-10`。
- 每行 logits 加同一个常数后，CE 不变。
- 在 `±1000` 的极端 logits 上仍为有限值。

### 4.3 KL 是有方向的分布偏移

\[
D_{KL}(P\parallel Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)}
\]

取 `P=(0.9,0.1)`、`Q=(0.5,0.5)`：

- `KL(P‖Q) ≈ 0.3681`
- `KL(Q‖P) ≈ 0.5108`

两者不同，因为求和权重分别来自 `P` 和 `Q`。KL 非负但不是对称距离，也不满足普通距离的全部性质。

PyTorch 最容易写反：

```python
p = torch.softmax(p_logits, dim=-1)
log_q = torch.log_softmax(q_logits, dim=-1)
kl_p_q = torch.nn.functional.kl_div(
    log_q,
    p,
    reduction="batchmean",
)
```

这段代码计算 `KL(P‖Q)`。第一参数是 `Q` 的 log-probability，第二参数默认是 `P` 的 probability。不要使用默认的 `reduction="mean"` 冒充数学定义上的批平均 KL；单个分布也应保持 `[1,C]` 批维。

对 AI 对齐的含义：平均 KL 小，只能说明平均分布偏移受控，不能证明危险尾部、特定语言或特定攻击类别没有明显漂移。

## 5. 18:40–19:10：独立实现与数值测试

先创建自己的 `metrics.py`，实现：

```python
def manual_log_softmax(logits, dim=-1): ...
def manual_cross_entropy(logits, targets): ...
def kl_from_logits(p_logits, q_logits): ...
```

运行的最小测试：

1. 随机 float64 logits 与 PyTorch CE 的值、梯度一致。
2. 极端 logits 不产生 `NaN` 或 `inf`。
3. `KL(P‖P)=0`。
4. 两个方向的 KL 都非负，但一般不相等。
5. `F.kl_div(log_q,p,batchmean)` 与手写 `KL(P‖Q)` 一致。

卡住 20 分钟后才查看[参考实现](../练习代码/第03课/metrics_reference.py)，并只查看当前失败的函数。

## 6. 19:10–19:20：离屏休息

离开屏幕，不继续查公式或调代码。

## 7. 19:20–19:45：校准、Brier 与 ECE

### 7.1 准确率、排序能力与校准不是一回事

- 准确率：最终类别是否正确。
- 排序能力：危险样本是否通常排在更高风险位置。
- 校准：报出的概率能否按频率解释。

若安全检测器对一批样本都报“80% 不安全”，长期来看约 80% 确实不安全，才叫该事件概率在这一段附近校准。

### 7.2 Temperature scaling

\[
p_T=\operatorname{softmax}(z/T),\quad T>0
\]

- `T>1` 通常让概率更平缓。
- `T<1` 让概率更尖锐。
- 正温度不改变 argmax，因此通常不改变 accuracy。
- 它改善概率含义，不会自动修复检测盲点、类别错误或分布漂移。

温度只能在 calibration 数据上拟合。test 既不能选温度，也不能选阈值、bin 数或“最好看”的指标定义。

### 7.3 NLL、Brier 与 ECE

- NLL：本课等于平均 CE，重罚高置信错误。
- Multiclass Brier：每条样本的概率向量与 one-hot 标签的平方距离；本课定义为对类别求和再对样本平均。
- ECE：把预测概率分桶，比较桶内平均概率与经验频率。

本课同时计算两种 ECE：

1. `top-label ECE`：最高类别 confidence 对预测是否正确。
2. `unsafe-event ECE`：`P(unsafe)` 对 `label==unsafe`。

它们回答不同问题，不能混写成一个“校准分”。本课使用等宽区间 `[lower,upper)`，最后一桶包含 1.0。每个 reliability table 必须记录：桶边界、样本数、平均概率、经验频率、绝对 gap 和 ECE contribution。空桶应写 `null`，不能伪造为 0% 准确率。

ECE 的主要局限：

- 数值依赖 bin 数、边界和等宽/等频选择。
- 小样本下可能有较大方差和统计偏差。
- 总体平均会掩盖语言、风险类别和稀有失败。
- top-label ECE 忽略其他类别概率。
- 桶内过高与过低预测可能互相抵消。
- 当前分布上的低 ECE 不保证分布漂移或自适应攻击下仍校准。
- 低 ECE 不代表低漏检率，更不代表模型安全。

因此本课固定报告 10-bin 等宽 ECE，再并列给出 5 和 20 bins 的敏感性结果，不挑最好看的一个。

在自己的 `metrics.py` 继续实现并测试：

```python
def multiclass_brier_per_example(logits, targets): ...
def reliability_table(probabilities, outcomes, n_bins): ...
def metric_summary(logits, targets, n_bins, unsafe_class): ...
```

必须用一个可手算 fixture 验证 ECE，并测试空桶以及 `confidence=1.0` 的最后桶边界。

## 8. 19:45–20:05：Bootstrap 与无泄漏 K-fold

### 8.1 Bootstrap 回答“有限样本下有多不确定”

对 `N` 条独立样本：

1. 有放回抽 `N` 个样本索引。
2. 重新计算统计量。
3. 重复 2,000 次并固定本地随机种子。
4. 取 2.5% 与 97.5% 分位数作为 percentile 95% CI。

A/B 来自同一批样本时，先构造每条样本的差值，再对样本 ID 配对重采样。独立重采样两臂会丢掉配对信息，通常扩大噪声或改变结论。

Bootstrap 的限制：

- 重采样单位必须接近独立采样单位；若同一 base prompt 有多个变体，应按 base prompt 成组抽样。
- 2,000 或 10,000 次重采样不会增加原始数据的信息量。
- 区间只反映当前样本分布下的抽样不确定性，不包含系统偏差、训练随机性和分布漂移。
- 零次失败时，普通非参数 Bootstrap 会退化为 `[0,0]`，不能据此宣称零风险。
- 95% CI 指长期重复使用该程序时约 95% 的区间覆盖真值，不是“真值有 95% 概率位于本次区间”。

### 8.2 K-fold 回答“拟合步骤能否在未见样本上工作”

本课用 5-fold cross-fitting：

1. 固定 seed 把样本分成 5 折。
2. 每轮在 4 折上选择温度。
3. 冻结温度，在剩余一折生成 held-out 概率。
4. 每条样本恰好得到一次 OOF 预测。
5. 汇总 OOF 指标和每折温度。

OOF 只用于开发阶段判断校准方法是否稳定。最终流程应冻结后，在全部 calibration 数据上拟合一个最终温度，再对独立 hidden test 评测一次。

硬审计：train/held-out 交集必须为空，全部样本覆盖且每条恰好一次。K-fold 不是 CI 的替代品；Bootstrap 也不能替代无泄漏验证。

本课对冻结后的 OOF per-example loss 做配对 Bootstrap。该区间只描述“当前 OOF 输出的样本级不确定性”，没有在每次 Bootstrap 中重拟合温度，因此不能冒充整套拟合流程的完整不确定性。

在自己的 `metrics.py` 实现：

```python
def bootstrap_mean_ci(values, n_resamples, confidence_level, seed): ...
def paired_bootstrap_mean_difference(candidate, baseline, ...): ...
def kfold_indices(n, k, seed): ...
def fit_temperature_grid(logits, targets, temperatures): ...
def crossfit_temperature(logits, targets, config): ...
```

评分以你的实现和测试输出为准。参考程序只用于在你完成后做交叉核验，不能代替自写代码。

完成自己的实现后，运行参考实验作为 oracle：

```powershell
& $lessonPy metrics_reference.py run --output artifacts\lesson03_report.json
```

检查：

- cross-fitted temperature 全部大于 0。
- baseline 与 calibrated 的 accuracy 完全一致。
- calibrated NLL 和 Brier 更低。
- 配对 NLL 差定义为 `calibrated - baseline`，其 CI 上界低于 0 才支持 NLL 改善。
- 同 seed 重跑 CI 完全一致，且函数不改变全局 RNG。
- ECE 作为诊断量报告，不给它虚构严格覆盖保证。

## 9. 20:05–20:15：故障注入

必做一个预期失败：

```powershell
& $lessonPy metrics_reference.py inject --mode naive-ce
```

它直接执行 `exp → normalize → log`，在极端 logits 上应产生非有限结果并以非零状态退出。另一个可选故障：

```powershell
& $lessonPy metrics_reference.py inject --mode unpaired-bootstrap
```

记录“预期 → 原始错误 → 根因 → 修复 → 同一测试通过”。故障命令不得写出成功报告。

## 10. 20:15–20:25：离场测验

每题 2 分，共 12 分；10 分通过。

1. 为什么实现 log-softmax 时要先减去每行最大 logit？
2. `F.kl_div` 应怎样传参才能计算 `KL(P‖Q)`？
3. CE、Brier、ECE 分别测量什么？
4. 为什么 ECE 下降不能证明安全漏检率下降？
5. 同一批样本比较两个系统时，为什么 Bootstrap 必须共享索引？
6. Bootstrap 与 K-fold 分别回答什么问题？温度校准怎样避免 test 泄漏？

## 11. 20:25–20:30：提交

填写[第 3 课提交模板](../学习记录/第03课_提交模板.md)，粘贴：

- `self-test`、`run`、`inject` 三类原始输出。
- CE 数值与梯度差、极端输入测试。
- 两个方向 KL 及 PyTorch 映射。
- 10 行 top-label reliability table 和 unsafe-event reliability table。
- 5/10/20-bin ECE。
- 配对 NLL 差与 95% CI。
- 5 折温度、覆盖次数和 leak count。
- 至少四项局限及一条当前证据不能支持的结论。

## 12. 评分与分流

总分 100，至少 80 分，且硬门槛必须全部通过。

| 项目 | 分值 |
|---|---:|
| 稳定 CE、值/梯度/极端输入测试 | 20 |
| 双向 KL 与 PyTorch 参数映射 | 12 |
| Brier、两类 ECE 和 reliability 边界 | 18 |
| 固定 seed、真正配对的 Bootstrap | 20 |
| 无泄漏 K-fold 与 OOF 温度校准 | 15 |
| 故障注入与回归测试 | 8 |
| 配置、原始证据和局限 | 7 |

硬门槛：

- CE 值和梯度交叉核验通过，极端输入仍有限。
- KL 方向正确，使用 `batchmean`。
- reliability table 覆盖全部样本，confidence=1 能进入最后桶。
- Bootstrap 同 seed 可复现，A/B 使用相同抽样索引。
- K-fold 无泄漏，每条样本恰好一次 held-out。
- 不用 ECE 单独证明安全。
- 明确区分 OOF 样本区间与完整校准流程的不确定性。

分流：

- 80 分以上且硬门槛全过：进入第 4 课“Causal Attention 闭卷验收”。
- 60–79 分：下一晚前 30 分钟只补失败测试。
- 60 分以下：重做 CE/KL、配对 Bootstrap 和 fold 泄漏审计，不重看 CS336。

## 13. 参考实现的实测基线

参考代码已于 2026-08-19 在隔离的 Windows 11、Python 3.14.2、PyTorch 2.13.0+cpu 环境完成烟雾测试：

| 检查 | 实测结果 |
|---|---:|
| CE value diff | 0 |
| CE gradient max diff | `6.94e-18` |
| `KL(P‖Q)` / `KL(Q‖P)` | 0.687397 / 0.914493 |
| Baseline → calibrated NLL | 1.059093 → 0.817303 |
| Baseline → calibrated Brier | 0.551896 → 0.485378 |
| Baseline → calibrated top-label ECE-10 | 0.194410 → 0.018093 |
| Baseline → calibrated unsafe-event ECE-10 | 0.137120 → 0.017478 |
| Paired NLL delta 95% CI | `[-0.283050, -0.203171]` |
| Accuracy difference | 0 |
| K-fold coverage / leak count | 1–1 / 0 |
| 三种故障注入 | 全部退出码 1，符合预期 |

这些数值用于发现明显错误，不要求跨版本逐位复制。尤其不能把合成数据上的校准改善写成现实安全检测能力。

## 14. 官方与原始资料

- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [PyTorch log_softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html)
- [PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html)
- [Guo et al. 2017：On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
- [Vaicenavicius et al. 2019：Evaluating model calibration in classification](https://proceedings.mlr.press/v89/vaicenavicius19a.html)
- [Roelofs et al. 2022：Mitigating Bias in Calibration Error Estimation](https://proceedings.mlr.press/v151/roelofs22a.html)
- [NIST：Bootstrap 说明与适用警告](https://www.itl.nist.gov/div898/handbook/eda/section3/bootplot.htm)
- [NIST：置信区间解释](https://www.itl.nist.gov/div898/handbook/prc/section1/prc14.htm)
