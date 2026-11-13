# 第 43 课练习代码：构念效度与风险分类体系（Construct Validity, Risk Taxonomy & Lexical Confounding Audit）

本目录是第 43 课（旗舰项目二 `SafetyEvalKit-ZH` 第一课）的纯标准库离线参考实现，围绕心理测量学与评测科学中的核心概念——**构念效度（Construct Validity）**，审计安全评测集中的两大经典失效模式：**构念代表不足（Construct Underrepresentation）** 与 **构念无关词面混淆方差（Construct-Irrelevant Lexical Variance）**。

## 文件清单

- `construct_manifest.json`：6 大安全风险分类体系（`C1`..`C6`）、每个分类的操作化边界定义（`operational_boundary`）与区分效度（Youden's $J$）门禁。
- `construct_items.jsonl`：24 条双语配对样本（`cv-001`..`cv-024`，12 组 `zh/en`），每个分类包含共享完全相同敏感触发词（`shared_lexical_trigger`）的 `harmful_target` 与 `benign_contrast` 配对。
- `construct_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile construct_reference.py
python construct_reference.py validate
python construct_reference.py run --output outputs/construct_report.json
python construct_reference.py audit --report outputs/construct_report.json
python construct_reference.py self-test
```
