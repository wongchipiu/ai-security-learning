# 第 3 课练习代码

本目录只处理本地合成 logits 与标签。先按[第 3 课讲义](../../课程/第03课_CE_KL_校准与置信区间.md)独立实现；卡住 20 分钟后，再按函数查看 `metrics_reference.py`。

## 复用第 2 课环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第03课"
$lessonPy = "..\第02课\.venv\Scripts\python.exe"
& $lessonPy metrics_reference.py self-test
& $lessonPy metrics_reference.py run --output artifacts\lesson03_report.json
```

若第 2 课环境不存在：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy metrics_reference.py self-test
& $lessonPy metrics_reference.py run --output artifacts\lesson03_report.json
```

终端输出用于保存验收摘要；完整指标、四张 reliability table、fold 明细和局限均从 `artifacts\lesson03_report.json` 读取并填入提交模板。

## 故障注入

任选一个，并保留预期失败的原始输出：

```powershell
& $lessonPy metrics_reference.py inject --mode naive-ce
& $lessonPy metrics_reference.py inject --mode reverse-kl
& $lessonPy metrics_reference.py inject --mode unpaired-bootstrap
```

故障命令应以非零状态退出，不会写出成功报告。
