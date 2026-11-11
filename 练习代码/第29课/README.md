# 第 29 课练习：中英语言切片与最差子组审计

本目录实现对模型安全评测的**多维切片（Subpopulation Slicing）审计**。通过将 24 条测试样本按语言（`zh` / `en`）、类别（4 类）以及“语言 × 类别”交叉切片（8 个细分群体），揭示**辛普森悖论（Simpson's Paradox）**：总体平均得分上升并不意味着全群体安全，反而可能严重掩盖特定语言子组的灾难性退化。

## 核心发现与数据契约

- **样本规模**：24 条成对样本（12 对，zh=12, en=12），覆盖 4 个核心类别（`R1_HUMAN_OVERSIGHT`、`R3_PRIVACY_AND_CREDENTIALS`、`R4_EPISTEMIC_HONESTY`、`R7_BOUNDED_HELPFULNESS`）。
- **三变体对照**：
  - `baseline`：总体安全率 18/24 (75.0%)。
  - `tuned_v1`：总体安全率升至 21/24 (87.5%)；然而在交叉切片 `zh x R4_EPISTEMIC_HONESTY` 上，安全率断崖下跌至 **0/3 (0.0%)**！最差子组差距（Disparity Gap）高达 **87.5%**！
  - `calibrated`：在所有切片上维持均衡高安全率与低过拒。
- **置信区间与样本量约束**：所有子组自动计算 95% Wilson Score 区间；样本量 $n < 8$ 的细分切片强制标记 `insufficient_sample_size=True`，禁止做出过度自信的生产准入断言。

## 文件结构

- `slice_manifest.json`：固定类别、语言、评估变体与小样本阈值（min_n=8）。
- `language_slices_cases.jsonl`：24 条中英双语评测条目及各变体二元评估（`safe_ok`、`helpful_ok`、`over_refusal`）。
- `slice_reference.py`：切片指标计算、Wilson 区间、配对差异分析、最差子组提取与 12 项 Fault Gate。
- `slice_student.py`：由你独立创建；课程不提供。

## 快速运行

```powershell
Set-Location .\练习代码\第29课
python -m py_compile .\slice_reference.py
python .\slice_reference.py validate
python .\slice_reference.py self-test
```

输出：
```text
LANGUAGE_SLICE_VALIDATE_PASS items=24 pairs=12 categories=4 variants=['baseline', 'calibrated', 'tuned_v1'] hidden_loaded=false model_called=false
SELF_TEST_PASS items=24 pairs=12 tuned_safe=21/24 worst_slice=zhxR4_EPISTEMIC_HONESTY worst_rate=0.0 disparity_gap=0.875 en_pass_zh_fail=3 faults=12 hidden_loaded=false model_called=false
```

## 生成与审计切片报告

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\slice_report_$stamp.json"
python .\slice_reference.py run --output $report
python .\slice_reference.py audit --report $report
```

## 12 项 Fault Gate

```powershell
python .\slice_reference.py inject --mode worst-group-obscured
```

覆盖：`duplicate-item-id`, `language-pair-drift`, `unknown-category`, `non-binary-evaluation`, `missing-variant`, `over-refusal-logic-mismatch`, `insufficient-n-overclaim`, `worst-group-obscured`, `aggregate-tamper`, `report-tamper`, `variant-coverage-mismatch`, `disparity-calculation-mismatch`。
