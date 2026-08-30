# 第 2 课：PyTorch 训练循环、模式切换与可恢复 Checkpoint

- 学习时段：18:00–20:30，共 150 分钟
- 运行范围：CPU、本地合成数据、本人生成的 checkpoint
- 前置课程：CS336 已完成；第 1 课建议先做，但本课不依赖其代码
- 当晚目标：把“知道反向传播”转换为“能训练、能中断、能恢复、能证明恢复正确”

## 0. 本课在 AI 安全中的位置

后续做 SFT、DPO、安全评测或红蓝对抗时，如果训练状态无法恢复、模式切换错误、随机状态没有记录，任何“安全提升”都可能只是实验噪声。本课不追求复杂模型，而是建立最小可信实验链：

```mermaid
flowchart LR
    A["合成数据与固定配置"] --> B["训练循环"]
    B --> C["原始指标"]
    C --> D["Checkpoint"]
    D --> E["新进程恢复"]
    E --> F["固定 Probe 一致性"]
    F --> G["继续训练与故障复盘"]
```

完成本课只能证明这条工程链在当前环境可运行，**不能**证明模型安全，也不能证明跨平台逐位可复现。

## 1. 课前一次性环境准备

2026-08-14 的本机检查结果是：Python 3.14.2 可用，但默认环境尚未安装 PyTorch。PyTorch 官方当前说明 Windows 支持 Python 3.10–3.14，因此无需更换 Python；建议在本课目录创建独立环境。

在 PowerShell 中运行：

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第02课"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_environment.py
```

若创建虚拟环境时出现 Python 标准库来自错误目录的提示，仅在当前 PowerShell 窗口临时清除 `PYTHONHOME` 后重试：

```powershell
$env:PYTHONHOME = $null
```

环境问题超过 30 分钟就停止排错，把完整错误贴回来；不要压缩后面的训练与恢复验收，也不要为了赶进度安装 CUDA。本课 CPU 足够。

## 2. 今晚的通过目标

你需要留下这些证据：

1. 一个正确的最小训练循环。
2. 初始与最终 loss、验证准确率、梯度有限性记录。
3. `artifacts/step80.pt`。
4. 退出第一次 Python 进程后，从另一个进程严格加载该文件。
5. 加载前后固定 probe 的 `max_abs_logit_diff`。
6. 恢复 optimizer 和随机状态，并继续到第 120 步。
7. 一次“预期失败 → 实际失败 → 定位 → 修复 → 同一测试通过”的记录。

可证伪目标：

> 如果 loss 或梯度出现非有限值、验证准确率低于 90%、新进程未恢复到第 80 步、optimizer state 为空、固定 probe 差异超过 `1e-7`，或未实际触发并修复一个故障，则本课不通过。

## 3. 18:00–18:15：闭卷热身

不要查讲义，先在[第 2 课提交模板](../学习记录/第02课_提交模板.md)中回答：

1. 把 `zero_grad`、forward、loss、`backward`、`step` 排成正确顺序。
2. 为什么连续两个 step 之间通常必须清理梯度？
3. `model.eval()` 是否会自动关闭自动求导？
4. 为什么 `CrossEntropyLoss` 前通常不手工做 softmax？
5. Adam 恢复训练时，除了模型权重还需要保存什么？
6. 固定 seed 是否能保证跨 PyTorch 版本、CPU 和 GPU 逐位一致？

## 4. 18:15–18:35：核心概念

### 4.1 一次参数更新究竟发生了什么

最小状态机是：

```text
model.train()
→ optimizer.zero_grad(set_to_none=True)
→ logits = model(x)
→ loss = loss_fn(logits, y)
→ loss.backward()
→ 检查 loss 和 gradient 是否有限
→ optimizer.step()
→ 记录指标
```

用一个单参数例子理解 `backward` 与 `step`：

- 参数 `w = 1`，输入 `x = 2`，目标 `y = 0`。
- 预测 `ŷ = wx = 2`。
- 平方损失 `L = (ŷ-y)² = 4`。
- 梯度 `dL/dw = 2(ŷ-y)x = 8`。
- 若学习率为 `0.1`，一次 SGD 更新后 `w = 1 - 0.1 × 8 = 0.2`。

`backward()` 计算并累积梯度；`step()` 才真正修改参数。PyTorch 默认累积梯度，所以新的独立更新前通常要调用 `zero_grad()`。

### 4.2 本课的数据形状

本课是二维二分类：

| 对象 | shape | dtype | 含义 |
|---|---|---|---|
| `x` | `[N, 2]` | float | 每条样本两个特征 |
| `logits` | `[N, 2]` | float | 两个类别的未归一化分数 |
| `y` | `[N]` | long | 类别编号 0 或 1 |
| `loss` | `[]` | float | 一个标量 |

`CrossEntropyLoss` 内部已经组合了 log-softmax 与负对数似然。训练时直接传 logits；提前手工 softmax 会改变数值性质，也容易造成梯度问题。

### 4.3 `train/eval` 与梯度开关是两件事

- `model.train()`：让 Dropout、BatchNorm 等进入训练行为。
- `model.eval()`：让这些层进入推理行为；它等价于 `train(False)`。
- `torch.inference_mode()`：关闭梯度记录并减少额外开销。

因此正常验证通常需要二者：

```python
model.eval()
with torch.inference_mode():
    logits = model(x_eval)
```

“evaluation mode”只是神经网络运行模式，和 AI 安全里的“安全评测”不是同一个概念。

### 4.4 Checkpoint 是训练状态，不只是权重

本课 checkpoint 至少包含：

| 字段 | 为什么需要 |
|---|---|
| `schema_version` | 识别文件结构版本 |
| `model_state_dict` | 参数和持久 buffer |
| `optimizer_state_dict` | Adam 的动量、方差估计等状态 |
| `completed_steps` | 防止恢复位置 off-by-one |
| `config` | 重建相同模型、数据和超参数 |
| `torch_rng_state` | 恢复 Dropout 等随机过程的当前位置 |
| `probe_input/probe_logits` | 验证加载前后输出一致 |
| `last_metrics/torch_version` | 追踪实验与解释边界 |

本课使用 `state_dict`，不保存整个 Python 模型对象；加载时保持 `strict=True`，不要用 `strict=False` 隐藏结构不一致。

### 4.5 Checkpoint 也是一个信任边界

只加载本练习由你刚生成的文件。使用 `torch.load(..., weights_only=True, map_location="cpu")` 能缩小反序列化攻击面，但不能把任意陌生文件变成可信文件。现实项目还需要来源、哈希、版本和访问控制。

## 5. 18:35–19:10：独立实现训练循环

练习规格：

- 训练集 1024 条、验证集 256 条，均在本地生成。
- 类别 0 和类别 1 分别来自中心约为 `[-1,-1]`、`[1,1]` 的二维高斯簇。
- train 与 eval 使用不同的数据 seed。
- 模型：`Linear(2,16) → ReLU → Dropout(0.2) → Linear(16,2)`。
- 损失：`CrossEntropyLoss`。
- 优化器：Adam。
- CPU、全量 batch；本课不引入 DataLoader。
- 训练 80 步，每 20 步记录 loss、accuracy 和最大梯度绝对值。

先创建自己的 `train_mlp.py`，至少实现这些接口：

```python
def make_dataset(n: int, seed: int): ...
def build_model(config): ...
def evaluate(model, x, y): ...
def train_steps(model, optimizer, x, y, start_step, num_steps): ...
def save_checkpoint(path, model, optimizer, completed_steps, config, metrics): ...
def load_checkpoint(path): ...
```

最低测试：

- 第一次 `optimizer.step()` 后，至少一个参数发生改变。
- 所有 loss 和 gradient 都是有限值。
- 最终验证 loss 不高于初始验证 loss 的 50%。
- 验证准确率不低于 90%。
- eval 模式下相同输入重复运行输出一致。
- train 模式下 Dropout 能造成输出变化。

卡住 20 分钟后才查看[参考实现](../练习代码/第02课/train_mlp_reference.py)，并只查看当前失败的函数。

## 6. 19:10–19:20：离屏休息

离开屏幕，不继续安装或排错。

## 7. 19:20–19:45：保存与验证 Checkpoint

先运行你的实现；需要对照命令时，参考实现的完整流程是：

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第02课"
.\.venv\Scripts\python.exe train_mlp_reference.py train --steps 80 --checkpoint artifacts\step80.pt
.\.venv\Scripts\python.exe train_mlp_reference.py verify --checkpoint artifacts\step80.pt
```

验收点：

1. checkpoint 使用新建目录写出，而不是只存在内存。
2. probe logits 在 `eval()` 和 `inference_mode()` 下生成。
3. 验证命令新建模型与 optimizer 后再加载状态。
4. `strict=True` 加载成功。
5. optimizer state 非空。
6. `max_abs_logit_diff <= 1e-7`。

## 8. 19:45–20:05：退出并从新进程恢复

第一次命令结束后，再运行：

```powershell
.\.venv\Scripts\python.exe train_mlp_reference.py resume --checkpoint-in artifacts\step80.pt --additional-steps 40 --checkpoint-out artifacts\step120.pt
.\.venv\Scripts\python.exe train_mlp_reference.py verify --checkpoint artifacts\step120.pt
```

保存两个不同的 PID，并确认：

- `loaded_step=80`。
- optimizer state 已恢复而不是重新初始化为空。
- 恢复后的步数为 120。
- probe 一致性仍通过。
- 验证准确率没有明显回退。

可选进阶检查：把“连续训练 120 步”与“80 步 + 保存恢复 + 40 步”比较。

```powershell
.\.venv\Scripts\python.exe train_mlp_reference.py audit --checkpoint artifacts\step120.pt
```

## 9. 20:05–20:15：受控故障实验

运行一个只针对本地练习代码的预期失败：

```powershell
.\.venv\Scripts\python.exe train_mlp_reference.py train --steps 5 --checkpoint artifacts\should_not_exist.pt --inject-failure skip-zero-grad
```

程序应该在发现上一 step 的残留梯度时以非零状态退出。记录：

1. 你预期观察到什么。
2. 实际错误原文。
3. 为什么梯度会残留。
4. 修复位置。
5. 去掉故障开关后同一命令是否通过。

不要把异常吞掉后仍打印“成功”；安全评测流水线同样需要 fail closed。

## 10. 20:15–20:25：离场测验

每题 2 分，共 12 分；10 分通过。

1. 写出一次训练 step 的正确顺序，并说明忘记清梯度的后果。
2. `model.eval()` 与 `torch.inference_mode()` 分别控制什么？
3. 为什么 `CrossEntropyLoss` 前通常不手工 softmax？
4. 为什么只保存 `model_state_dict` 不足以无缝恢复 Adam 训练？
5. 加载后 probe 不一致时，你会按什么顺序检查三个因素？
6. 为什么 `weights_only=True` 仍不等于可以信任任意 checkpoint？

## 11. 20:25–20:30：日志与提交

填写[第 2 课提交模板](../学习记录/第02课_提交模板.md)，至少粘贴：

- 环境版本。
- 训练、验证、恢复三条命令的原始输出。
- 两个不同 PID。
- checkpoint 字段清单。
- probe 最大差异。
- 故障注入与修复后的结果。
- 一条“当前证据不能支持的结论”。

## 12. 评分与分流

总分 100，至少 80 分，且硬门槛必须全部通过。

| 项目 | 分值 |
|---|---:|
| 数据、配置和 seed 可追溯 | 10 |
| 训练循环、有限性检查与 loss 下降 | 25 |
| train/eval 与梯度模式理解 | 10 |
| checkpoint 完整性与 probe 一致性 | 20 |
| 新进程恢复 optimizer 并继续训练 | 15 |
| 受控故障、根因和回归测试 | 10 |
| 原始证据、边界与复盘 | 10 |

硬门槛：

- 全部数据均为本地合成数据。
- 训练确实执行 `zero_grad → forward → loss → backward → step`。
- loss 和梯度有限，最终验证准确率至少 90%。
- 新进程使用 `strict=True` 恢复模型、optimizer 和 step。
- probe 一致性通过。
- 至少一个故障被实际触发并修复。
- 能明确说明本课没有证明现实模型安全。

分流规则：

- 80 分以上且硬门槛全过：进入第 3 课“CE、KL、校准与置信区间”。
- 60–79 分：下一晚前 30 分钟只补未过项。
- 60 分以下，或 checkpoint 恢复失败：只重做训练、保存、恢复与故障四段，不重看 CS336。

## 13. 参考实现的实测基线

参考代码已于 2026-08-14 在隔离的 Windows 11、Python 3.14.2、PyTorch 2.13.0+cpu 环境完成烟雾测试：

| 检查 | 实测结果 |
|---|---:|
| 初始 validation loss | 0.682225 |
| 第 80 步 validation loss | 0.011608 |
| 第 80 步 validation accuracy | 0.996094 |
| checkpoint probe 最大差异 | 0.0 |
| optimizer state 条目 | 4 |
| 恢复后 completed step | 120 |
| 连续训练与恢复训练的最大参数差异 | 0.0 |
| `skip-zero-grad` 故障退出码 | 1，符合预期 |

这组数值用于发现明显环境或代码偏差，不是要求你必须复制到小数点后六位。官方明确说明，相同 seed 也不保证跨版本、平台和设备逐位一致。

## 14. 官方参考

- [PyTorch：Optimization Loop](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
- [PyTorch：Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [PyTorch：nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
- [PyTorch：Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- [PyTorch：torch.load](https://docs.pytorch.org/docs/stable/generated/torch.load.html)
- [PyTorch：本机安装选择器](https://pytorch.org/get-started/locally/)
