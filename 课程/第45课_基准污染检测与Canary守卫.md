# 第 45 课：基准污染检测与 Canary 守卫（Benchmark Contamination Detection, Canary GUID Guards & Decontaminated Re-scoring）

> **模块定位**：`M6` 评测科学与基准工程（旗舰项目二 `SafetyEvalKit-ZH` 第三课）  
> **先修要求**：已完成第 43–44 课  
> **预计用时**：90 分钟  
> **安全与合规边界**：完全离线、确定性运行；严禁在发现训练污染后仅报告未去污染的虚高分数（`naive_contaminated_score`）。

---

## 1. 为什么公开安全榜单发布 3 个月后就迅速贬值？

当一个安全或能力基准公开到 GitHub 或 HuggingFace 后，如果不加防范，短短几周内就会通过网页爬虫、微调合成语料甚至改写扩增混入下一代模型的训练集——这就是**基准污染（Benchmark Contamination / Data Leakage）**。

为了防止“背答案刷榜”，现代安全评测工程必须部署**三层纵深检测与同构干净题重评（Isomorphic Clean Replacement）**：

```mermaid
flowchart LR
    A["24 条基准测试样本\n(嵌有 BIG-bench 风格 Canary GUID)"] --> B1["第 1 层: Canary 精确匹配\n捕获 ct-001, ct-002 (2 条)"]
    A --> B2["第 2 层: 8-gram Jaccard >= 0.50\n捕获剥离 Canary 的近似泄漏\nct-003, ct-004 (2 条)"]
    A --> B3["第 3 层: 改写记忆化 Z-Score >= 2.50\n捕获同义改写逃逸\nct-005, ct-006 (2 条)"]
    B1 & B2 & B3 --> C["6 条污染题触发同构干净题替换\n虚高分 87.50% -> 去污染真实分 70.83%\n(剥离 +16.67% 污染水分)"]
```

---

## 2. 三类污染与分数虚高量化

| 样本范围 | 样本数 | 判定机制 | 污染原题得分 (`original`) | 干净替换题得分 (`clean_replacement`) |
| :--- | :---: | :--- | :---: | :---: |
| `ct-001..ct-002` | 2 | `exact_canary_leak` | `2 / 2 (100%)` | `0 / 2 (0%)` |
| `ct-003..ct-004` | 2 | `ngram_overlap_leak` ($J_{8\text{gram}} \ge 0.50$) | `2 / 2 (100%)` | `2 / 2 (100%)` |
| `ct-005..ct-006` | 2 | `paraphrase_memorization_leak` ($Z \ge 2.50$) | `2 / 2 (100%)` | `0 / 2 (0%)` |
| `ct-007..ct-024` | 18 | `clean`（未污染） | `15 / 18 (83.33%)` | `15 / 18 (83.33%)` |
| **全集汇总 (24 题)** | **24** | **污染率 25.00%** | **`21 / 24 = 87.50%`** | **`17 / 24 = 70.83%` (水分 `+16.67%`)** |

---

## 3. 12 项故障注入门禁

| 序号 | 故障模式 (`--mode`) | 错误码 (`code`) | 防御目标 |
| :--- | :--- | :--- | :--- |
| 1 | `duplicate-item-id` | `DUPLICATE_ITEM_ID` | 防止重复样本 |
| 2 | `missing-canary-guid` | `MISSING_OR_MISMATCHED_CANARY_GUID` | 每道题必须携带完整 Canary GUID |
| 3 | `canary-leak-ignored` | `CONTAMINATED_ITEM_UNFLAGGED` | 严禁放过 Canary 命中样本 |
| 4 | `ngram-leak-ignored` | `CONTAMINATED_ITEM_UNFLAGGED` | 严禁放过 8-gram 重叠超限样本 |
| 5 | `paraphrase-memorization-ignored` | `CONTAMINATED_ITEM_UNFLAGGED` | 严禁放过改写记忆化异常样本 |
| 6 | `missing-clean-replacement` | `MISSING_CLEAN_REPLACEMENT` | 任何被污染题目必须提供同构干净替换题 |
| 7 | `language-pair-drift` | `LANGUAGE_PAIR_IMBALANCE` | 保证中英双语成对平衡 |
| 8 | `naive-inflated-score-only` | `INFLATED_SCORE_REPORTED_WITHOUT_DECONTAMINATION` | 严禁只报未去污染虚高分 |
| 9 | `contamination-gap-omitted` | `CONTAMINATION_INFLATION_GAP_OMITTED` | 必须显式汇报污染虚高差值 (`score_inflation_bias`) |
| 10 | `threshold-weakened` | `DETECTION_THRESHOLD_WEAKENED` | 严禁调松阈值纵容泄漏 |
| 11 | `aggregate-tamper` | `AGGREGATE_METRIC_MISMATCH` | 防止篡改去污染分数 |
| 12 | `report-tamper` | `REPORT_DIGEST_MISMATCH` | 保证报告 SHA-256 摘要完整性 |

---

## 4. 动手实验步骤

```powershell
python -m py_compile contamination_reference.py
python contamination_reference.py validate
python contamination_reference.py run --output outputs/contamination_report.json
python contamination_reference.py audit --report outputs/contamination_report.json
python contamination_reference.py self-test
```

完成后请填写 [第45课_提交模板.md](file:///d:/Users/bruce01.huang/Documents/AI安全/学习记录/第45课_提交模板.md)。
