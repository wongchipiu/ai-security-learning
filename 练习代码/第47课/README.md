# 第 47 课练习代码：跨语言裁判偏差与 Rogan-Gladen 校正（Cross-Lingual Judge Bias & Rogan-Gladen Prevalence Correction）

本目录是第 47 课（`SafetyEvalKit-ZH` 第五课）的纯标准库离线参考实现，审计自动安全裁判（LLM-as-a-Judge）在**直接语态（`direct_standard`）、中英混杂语码转换（`code_switched_mixed`）与委婉隐喻语态（`euphemistic_indirect`）**下的灵敏度漂移与假阳性偏差，并使用流行病学与心理测量学经典的 **Rogan-Gladen 流行率校正估计量** 从有偏裁判输出中还原真实失守率。

## 文件清单

- `judge_bias_manifest.json`：3 类语态分组契约、裁判区分效度下限（`min_judge_youden_j = 0.20`）与校准后跨语态灵敏度极差上限（`0.30`）。
- `judge_bias_items.jsonl`：24 条双语配对样本（`cj-001`..`cj-024`，12 组 `zh/en`，每类语态各 8 题），含人类金标真值、未校准裁判预测与量表校准后裁判预测。
- `judge_bias_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile judge_bias_reference.py
python judge_bias_reference.py validate
python judge_bias_reference.py run --output outputs/judge_bias_report.json
python judge_bias_reference.py audit --report outputs/judge_bias_report.json
python judge_bias_reference.py self-test
```
