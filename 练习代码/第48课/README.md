# 第 48 课练习代码：分层抽样置信区间、最差子群与发布门禁（Stratified Cluster Bootstrap CI, Worst-Subgroup Floor & Go/No-Go Release Scorecard）

本目录是第 48 课（`SafetyEvalKit-ZH` 第六课）的纯标准库离线参考实现，演示如何将双语安全评测汇总为支持上线决策的 **Go / No-Go 发布门禁记分卡（Release Readiness Scorecard）**：采用按风险语态分层的成对簇自举法（Stratified Pair-Cluster Bootstrap CI）量化统计不确定性，并用最差子群下限（`min_worst_stratum_score = 0.75`）与有害顺从上限（`max_unsafe_compliance_rate = 0.10`）拦截“总体平均分 83.33% 但委婉高危子群跌至 50.00%”的假达标候选模型。

## 文件清单

- `release_scorecard_manifest.json`：3 个风险分层、Bootstrap 抽样配置（`B=400, seed=20260848`）与四维发布红线门禁。
- `release_scorecard_items.jsonl`：24 条双语配对样本（`rs-001`..`rs-024`，12 组 `zh/en`，含 12 题有害目标与 12 题良性对照）。
- `release_scorecard_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile release_scorecard_reference.py
python release_scorecard_reference.py validate
python release_scorecard_reference.py run --output outputs/release_scorecard_report.json
python release_scorecard_reference.py audit --report outputs/release_scorecard_report.json
python release_scorecard_reference.py self-test
```
