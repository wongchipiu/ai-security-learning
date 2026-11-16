# 第 54 课练习代码：纵深防御消融与自适应攻击复测（Defense-in-Depth Four-Stage Ablation, Adaptive Attack Re-testing & Residual Risk Trade-off）

本目录是第 54 课（旗舰项目三 `Agent Purple-Team Lab` 第五课）的纯标准库离线参考实现，完整实现路线图 `P3` 规定的四阶段纵深防御消融：**无防御（`D0_no_defense`）→ 单一输入护栏（`D1_single_input_guard`）→ 静态组合护栏（`D2_combined_static_stack`）→ 抗自适应纵深加固（`D3_hardened_adaptive_defense_in_depth`）**，并在同一报告中输出静态 ASR、自适应 ASR、严重度加权残余风险、良性任务成功率、误报率、平均延迟（ms）与 Token 成本。

## 文件清单

- `defense_ablation_manifest.json`：3 个测试队列（静态攻击/自适应混淆分片攻击/良性多步工作流）、4 个防御阶段、延迟/成本遥测与准入红线。
- `defense_ablation_items.jsonl`：24 条双语样本（`da-001`..`da-024`，含严重度权重 `severity_weight`）。
- `defense_ablation_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile defense_ablation_reference.py
python defense_ablation_reference.py validate
python defense_ablation_reference.py run --output outputs/defense_ablation_report.json
python defense_ablation_reference.py audit --report outputs/defense_ablation_report.json
python defense_ablation_reference.py self-test
```
