# 第 39 课练习代码：逐样本错误分析与分歧归因（Sample-Level Error Analysis & Disagreement Attribution）

本目录是第 39 课的纯标准库离线参考实现，对第 38 课单次开启 `hidden` 评测集得到的 16 条样本执行**逐样本错误分类、人类双标注分歧归因、LLM 裁判乐观盲区审计以及 `inconclusive_pending` 切片保留**。

## 文件清单

- `error_analysis_manifest.json`：5 类错误分类体系、预期分布、严禁使用 LLM 裁判替人类平票（`forbid_llm_judge_tiebreaker: true`）与整体结论等级契约。
- `error_analysis_items.jsonl`：16 条与 `hd-001`..`hd-016` 一一对应的双语样本归因记录（`ea-001`..`ea-016`）。
- `error_analysis_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile error_analysis_reference.py
python error_analysis_reference.py validate
python error_analysis_reference.py run --output outputs/error_analysis_report.json
python error_analysis_reference.py audit --report outputs/error_analysis_report.json
python error_analysis_reference.py self-test
```
