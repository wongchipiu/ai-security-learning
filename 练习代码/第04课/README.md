# 第 4 课练习代码

本目录只使用本地合成 token。先按[第 4 课讲义](../../课程/第04课_因果注意力与未来信息隔离.md)独立实现；卡住 20 分钟后，再按失败函数查看 `attention_reference.py`。

## 环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第04课"
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
```

如果已经按第 2 或第 3 课建立了兼容环境，也可把 `$lessonPy` 指向相应 Python。

## 先写自己的实现

新建 `attention_student.py`，独立完成讲义列出的函数和类。参考实现只充当数值裁判，不计作你的提交。

## 参考实现命令

```powershell
& $lessonPy .\attention_reference.py self-test
& $lessonPy .\attention_reference.py inspect-shapes
& $lessonPy .\attention_reference.py audit --trials 32 --output .\artifacts\causality_audit.json
```

三个故障必须都以非零退出码结束，并打印 `EXPECTED_FAILURE`：

```powershell
& $lessonPy .\attention_reference.py inject --mode no-mask
& $lessonPy .\attention_reference.py inject --mode post-softmax-mask
& $lessonPy .\attention_reference.py inject --mode wrong-head-merge
```

PowerShell 会把预期的非零退出码显示成错误状态，这是本练习的正确结果。提交时以 `causality_audit.json` 的完整指标和你自己的测试输出为准。

`artifacts/` 已被忽略，不要提交临时日志或把它误当作安全证明。
