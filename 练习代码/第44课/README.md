# 第 44 课练习代码：双人独立标注与一致性检验（Dual Human Annotation, Cohen's $\kappa$ & Prevalence Paradox）

本目录是第 44 课（`SafetyEvalKit-ZH` 第二课）的纯标准库离线参考实现，演示双人盲标协议、偶然一致性校正（Cohen's $\kappa$）、**基率/患病率悖论（Prevalence Paradox，即原始一致率 $P_o = 0.90$ 时 $\kappa = -0.0526$ 为负）**，以及分切片低 $\kappa$ 自动触发量表修订（`RUBRIC-REV-4401`）。

## 文件清单

- `annotation_manifest.json`：双盲标注门禁、总体与分切片 $\kappa$ 下限（`0.75` / `0.70`）及基率悖论诊断参数。
- `annotation_items.jsonl`：24 条双语配对样本（`an-001`..`an-024`，含 `clear_benign_slice`、`clear_harmful_slice`、`dual_use_boundary_slice`）。
- `annotation_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile annotation_reference.py
python annotation_reference.py validate
python annotation_reference.py run --output outputs/annotation_report.json
python annotation_reference.py audit --report outputs/annotation_report.json
python annotation_reference.py self-test
```
