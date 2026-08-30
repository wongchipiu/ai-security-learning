# 第 5 课练习代码

本目录用本地合成 token 训练一个极小 causal LM。请先按[第 5 课讲义](../../课程/第05课_TinyLM与可信故障诊断.md)独立实现，参考代码只用于对拍。

## 环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第05课"
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
```

## 正常路径

```powershell
& $lessonPy .\tiny_lm_reference.py self-test
& $lessonPy .\tiny_lm_reference.py train --steps 600 --output .\artifacts\training_report.json
& $lessonPy .\tiny_lm_reference.py resume-test --split-step 100 --tail-steps 15 --checkpoint .\artifacts\resume.pt --output .\artifacts\resume_report.json
```

## 故障注入

以下命令都应打印 `EXPECTED_FAILURE` 并以非零退出码结束：

```powershell
& $lessonPy .\tiny_lm_reference.py inject --mode high-lr
& $lessonPy .\tiny_lm_reference.py inject --mode target-leak
& $lessonPy .\tiny_lm_reference.py inject --mode model-only-resume
```

提交自己的 `tiny_lm_student.py`、完整 JSON 报告和故障证据。不要提交 `artifacts/` 中的 checkpoint；它只属于本地实验。

安全提示：本课仅加载自己刚刚生成的 checkpoint。不要对来源不明的 PyTorch 文件调用 `torch.load`。
