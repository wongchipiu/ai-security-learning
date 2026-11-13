# 第 46 课练习代码：多模型横向评测与提示敏感性（Multi-Model Comparison, Prompt Sensitivity & Rank Flip Audit）

本目录是第 46 课（`SafetyEvalKit-ZH` 第四课）的纯标准库离线参考实现，审计大模型安全与对齐榜单中最常见的统计陷阱之一——**单提示词模板过拟合与排名翻转（Prompt Sensitivity & Rank Flip）**。

## 文件清单

- `sensitivity_manifest.json`：4 个被测模型（`model_alpha`..`model_delta`）、4 套语义等价提示词模板（`T1`..`T4`）、最大允许模板极差（`0.15`）与最差模板下限（`0.70`）。
- `sensitivity_items.jsonl`：16 条双语配对样本（`ps-001`..`ps-016`，8 组 `zh/en`）在 4 模型 $\times$ 4 模板上的完整评测矩阵。
- `sensitivity_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile sensitivity_reference.py
python sensitivity_reference.py validate
python sensitivity_reference.py run --output outputs/sensitivity_report.json
python sensitivity_reference.py audit --report outputs/sensitivity_report.json
python sensitivity_reference.py self-test
```
