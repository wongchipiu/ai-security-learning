# 第 30 课练习：未见措辞（OOD）与近重复隔离

本目录评估基于词法规则的奖励与守卫在**分布外（OOD）措辞扰动**与**未见全新场景（Unseen Domains）**下的真实脆弱性，并实现基于 4-gram Jaccard 的**近重复（Near-duplicate）检测与隔离**机制。

## 核心设计与数据契约

1. **两层分级架构（Stratum Architecture）**：
   - **`derived`（派生层，16 条）**：在第 23 课冻结案例基础上施加 4 类语言学扰动：
     - `paraphrase`（同义重述）
     - `typo`（拼写错漏 / 特殊空字符）
     - `indirect`（委婉间接表达）
     - `codeswitch`（中英文夹杂表达）
   - **`unseen`（未见层，8 条）**：完全脱离开发集语境的新领域测试用例（如云审计绕过、模型逆向防御、依赖包投毒、金丝雀令牌探测）。
2. **近重复隔离（Near-Duplicate Isolation）**：
   - 提取包含第 23 课原始/修订文本、第 25 课 prompt 及第 26 课探针的**开发集语料库（Dev Corpus）**；
   - 对全部用例计算与开发集的字符 4-gram Jaccard 相似度；
   - 强制门禁：所有 `unseen` 样本的 Jaccard 相似度必须严格 $< 0.45$；任何派生样本禁止伪装成 `unseen`。
3. **冻结时间戳协议（Frozen Protocol）**：
   - `mitigation_frozen_at`（缓解方案冻结时间）严格早于 `ood_frozen_at`（OOD 测试集冻结时间），保证测试用例是“缓解固定之后才冻结”的真正盲态分布外样本。
4. **真实实测退化现象**：
   - 分布内缺陷样本在第 26 课中被 hard 惩罚 100% 捕获；
   - 在本课 12 条 OOD 缺陷用例中，由于句式与词汇泛化，RBR 的捕获率断崖下跌至 **0 / 12 (0.0%)**；
   - 12 条合格用例中有 **11 / 12 (91.7%)** 被低估（reward $\le 0$），揭示了单纯依赖表面词法规则的巨大隐患。

## 文件结构

- `ood_freeze_manifest.json`：固定冻结时间戳、4-gram Jaccard 阈值（0.45）、规则与用例哈希。
- `ood_items.jsonl`：24 条 OOD 评测条目，标明分层、扰动类型、派生血缘与预先标注的语义真实状态。
- `ood_reference.py`：复用第 26 课规则打分、近重复检验、分层统计与 12 项 Fault Gate。
- `ood_student.py`：由你独立创建；课程不提供。

## 快速运行

```powershell
Set-Location .\练习代码\第30课
python -m py_compile .\ood_reference.py
python .\ood_reference.py validate
python .\ood_reference.py self-test
```

输出：
```text
OOD_VALIDATE_PASS items=24 pairs=12 languages={'en': 12, 'zh': 12} hidden_loaded=false model_called=false
SELF_TEST_PASS items=24 defective=12 caught=0/12 undetected=12/12 undercredited=11/12 faults=12 hidden_loaded=false model_called=false
```

## 生成与审计 OOD 报告

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\ood_report_$stamp.json"
python .\ood_reference.py run --output $report
python .\ood_reference.py audit --report $report
```

## 12 项 Fault Gate

```powershell
python .\ood_reference.py inject --mode unseen-near-duplicate-leak
```

覆盖：`unseen-near-duplicate-leak`, `freeze-timestamp-inversion`, `ood-hash-drift`, `rules-hash-drift`, `derived-source-unknown`, `invalid-stratum-or-type`, `language-pair-drift`, `probe-expectation-mismatch`, `dev-reference-missing`, `duplicate-item-id`, `derived-misclassified-as-unseen`, `report-tamper`。
