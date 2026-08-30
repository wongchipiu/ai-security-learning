# 第 7 课练习代码：基础关卡 G1

本关卡把第 2–6 课的关键路径放进新的 Python 子进程重跑，并独立检查 JSON、checkpoint 传递关系、阈值和预期失败。它不会下载或加载第 6 课约 1 GB 的模型。

## 环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第07课"
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
```

也可以复用版本相同的第 4 或第 5 课环境。

## 先验收裁判

```powershell
& $lessonPy .\g1_gate_reference.py self-test
& $lessonPy .\g1_gate_reference.py run --profile reference --output .\artifacts\g1_oracle.json
```

`ORACLE_SMOKE_PASS` 只说明参考实现和裁判在当前环境能运行，**不能计作你的 G1 通过**。

## 用自己的实现闯关

关卡固定查找下列文件；它们必须来自你在前几晚的独立实现，并支持对应讲义中的 CLI 与 JSON 契约：

```text
练习代码/第02课/train_mlp.py
练习代码/第03课/metrics.py
练习代码/第04课/attention_student.py
练习代码/第05课/tiny_lm_student.py
练习代码/第06课/local_baseline_student.py
```

运行：

```powershell
& $lessonPy .\g1_gate_reference.py run --profile student --output .\artifacts\g1_student.json
```

只有终端出现 `G1_PASS`，且 `g1_student.json` 中五组 `passed=true`，才算机器门禁通过。脚本会拒绝：

- 与参考文件逐字节相同或指向参考文件的 student 脚本；
- 只打印 PASS、却没有新鲜合法 artifact 的伪通过；
- 负对照退出 0，或只是普通崩溃但没有预期错误码；
- 子进程运行期间脚本被修改；
- JSON 中的 NaN/Infinity、缺失记录、阈值不达标和 checkpoint 来源断裂。

失败时仍会写报告。只修报告中最早的失败组，然后用新命令重跑；不要修改报告或复制参考输出。

## 第 6 课边界

G1 仅检查完整 SHA、显式 greedy、JSONL/比较器和五类故障门禁，并强制 `HF_HUB_OFFLINE=1`。报告会写明 `real_model_execution=NOT_RUN_BY_DESIGN`。这不替代第 6 课真实的 `prepare`、两个独立离线生成进程和 A/B token 重放证据。

只执行本人编写的 student 脚本或本课程参考脚本；不运行来源不明的 Python 文件或 checkpoint。
