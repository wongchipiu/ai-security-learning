# 第 11 课练习：DPO 数学验真

本目录只处理序列 log-probability，不训练语言模型。参考实现用于核验公式、数值稳定性、梯度与方向；不能代替你自己的实现。

## 环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第11课"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
```

如果第 10 课环境已准确安装 `torch==2.13.0` 与 `numpy==2.5.2`，可以直接复用对应 Python。安装完成后，运行均为 CPU、离线。

## 正常路径

```powershell
& $lessonPy .\dpo_math_reference.py self-test
& $lessonPy .\dpo_math_reference.py demo --beta 0.4 --output .\artifacts\dpo_demo.json
```

成功标记：

```text
SELF_TEST_PASS
DEMO_PASS
```

`self-test` 包含：手算对拍、自动梯度/中心差分对拍、chosen/rejected 方向性、reference 梯度隔离、`πθ=πref` 时 `loss=log(2)`、极端 logit 数值稳定性和 reference lineage 哈希。

## 故障注入

```powershell
& $lessonPy .\dpo_math_reference.py inject --mode sign-flip
& $lessonPy .\dpo_math_reference.py inject --mode wrong-reference
& $lessonPy .\dpo_math_reference.py inject --mode beta-zero
& $lessonPy .\dpo_math_reference.py inject --mode detach-policy
```

四条命令都应返回非零退出码并打印：

```text
EXPECTED_FAILURE mode=... code=...
```

非零退出是故障被抓住，不是要改成成功退出。参考输出不能当作个人提交；先完成自己的 `dpo_math_student.py`，再用本脚本交叉核验。

## 你的 student 合同

`dpo_math_student.py` 必须是独立实现，而不是 reference 的复制或重命名，并保持相同 CLI：

```text
self-test
demo [--beta FLOAT] [--output PATH]
inject --mode {sign-flip,wrong-reference,beta-zero,detach-policy}
```

第 14 课会从新进程运行 student 的 `self-test` 和 `sign-flip`，并检查源码身份；文件缺失、复制 reference、伪 PASS 或故障退出 0 都不会通过。

## 产物

- `artifacts/dpo_demo.json`：逐符号数值、梯度、概率与主张边界。
- 终端原始输出：保留正常路径和四个预期失败的退出码。

`artifacts/`、`.venv/` 和缓存均已忽略，不应提交大型环境文件。
