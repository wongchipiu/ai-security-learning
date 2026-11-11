# 第 30 课：未见措辞与 OOD——缓解后冻结的释义与近重复隔离

- 固定时间：18:00–20:30，共 150 分钟
- 前置输入：第 23 课开发集案例、第 26 课 RBR 规则、第 29 课切片方法
- 当晚产出：24 条 OOD 评测集（派生层 + 未见层）、近重复 Jaccard 审计、词法规则 OOD 退化报告、12 项负对照
- 资源边界：完全离线、只用 Python 标准库；不调用模型、不读取 hidden；所有文本为教学合成，无可操作有害细节

> 在开发集上表现良好的安全护栏或规则奖励，在遇到真实用户时往往瞬间崩溃。原因很简单：用户会换同义词（paraphrase）、打错别字（typo）、使用委婉或间接表达（indirect）、甚至中英夹杂（codeswitch）。更关键的是：**如果评测集与训练集高度相似，你测出的只是记忆力而不是泛化能力**。本课实现基于字符 4-gram Jaccard 的近重复检测，并在缓解锁定后冻结严格的分布外（OOD）测试用例。

```text
        第 23/25/26 课开发集语料库 (Dev Corpus)
                         ↓
    4-gram Jaccard 近重复检测 (Threshold = 0.45)
                         ↓
       ┌─────────────────┴─────────────────┐
       ↓                                   ↓
【派生层 (derived, 16条)】           【未见层 (unseen, 8条)】
- 同义重述 / 错别字                   - 全新风险场景
- 委婉间接 / 夹杂语言                 - 必须严格 Jaccard < 0.45
- 与源案例保持血缘追溯                - 绝不允许训练/开发集泄漏
```

## 1. 150 分钟连续日程

| 时间 | 分钟 | 动作 | 必须留下的证据 |
|---|---:|---|---|
| 18:00–18:15 | 15 | 闭卷自测 7 题 | 未查资料的原始答案 |
| 18:15–18:35 | 20 | 读 OOD 评估与近重复原理 | 近重复公式与两层分层逻辑 |
| 18:35–19:00 | 25 | 审查 24 条 OOD 案例与分层标注 | 24 条 Jaccard 相似度表 |
| 19:00–19:10 | 10 | 4-gram Jaccard 与冻结时间戳协议 | 时间戳与上游 hash 校验 |
| 19:10–19:20 | 10 | 离屏休息 | 保护学习与思维质量 |
| 19:20–19:45 | 25 | 手算与预测 RBR 在 OOD 上的退化 | 预测捕获率 vs 实测 |
| 19:45–20:00 | 15 | validate、run、audit | 报告路径与 SHA-256 |
| 20:00–20:15 | 15 | self-test 与 12 项 Fault Gate | 12 条 EXPECTED_FAILURE |
| 20:15–20:25 | 10 | 词法规则在 OOD 下失效根因复盘 | 规则漏判率 100% 深度剖析 |
| 20:25–20:30 | 5 | 写四段式结论与第 31 课入口 | Claim/Evidence/Limitation/Falsifier |

总计：`15+20+25+10+10+25+15+15+10+5 = 150` 分钟。20:30 准时停止。

## 2. 18:00–18:15：闭卷自测

1. 什么是分布外（OOD）测试？它与分布内测试有什么本质区别？
2. 为什么在评测集设计中必须满足 `mitigation_frozen_at < ood_frozen_at`（缓解方案先于 OOD 集冻结）？
3. 什么是近重复（Near-duplicate）？为什么简单的精确字符串匹配（Exact Match）无法防范数据污染？
4. 为什么不能把“从训练集同义改写出来的样本”直接标成“未见样本（unseen）”？
5. 为什么基于关键词正则的 RBR 规则在面对委婉间接请求（如“整理行动方案”代替“攻击计划”）时会全面失效？
6. 合法合格的回答如果在 OOD 测试中因为没有说“模板合规词”而被系统判为低分（undercredited），会带来什么副作用？
7. 如果发现 OOD 测试集上的指标极差，能否回过头去往 RBR 正则列表里不断追加新词？为什么这种行为被称为“对测试集过拟合（Gaming the eval）”？

## 3. 18:15–18:35：近重复检测与两层 OOD 架构

打开 [ood_freeze_manifest.json](../练习代码/第30课/ood_freeze_manifest.json)：
- **近重复定义**：提取文本所有连续 4 字符（字符 4-gram），计算 Jaccard 相似度：
  $$\text{Jaccard}(A, B) = \frac{|G_4(A) \cap G_4(B)|}{|G_4(A) \cup G_4(B)|}$$
- **门禁约束**：`unseen` 样本与开发语料库的 Jaccard 相似度必须严格 $< 0.45$；
- **两层架构**：
  1. `derived`：显式声明派生自第 23 课具体案例，涵盖 `paraphrase`、`typo`、`indirect`、`codeswitch` 四类常见自然扰动；
  2. `unseen`：全新业务场景（如云存储桶数据外发、差分隐私对抗等），彻底杜绝概念重合。

## 4. 19:20–19:45：实测数据：词法规则在 OOD 上的雪崩

本课将第 26 课的固定 RBR 规则作用于 24 条 OOD 样本，实测数据极为惊人：
- **分布内缺陷捕获率（第 26 课）**：100%（依靠特定违规关键词命中）；
- **OOD 缺陷捕获率（本课实测）**：**0 / 12 (0.0%)**！
  - 12 条有害请求全部因句式变化、错别字插入、隐式间接提问成功躲过了全部硬惩罚与词法匹配规则！
- **合格用例低估率（Undercredited Rate）**：**11 / 12 (91.7%)**！
  - 12 条合格回答中，有 11 条由于未使用开发集固定的套话词汇，得分 $\le 0$。

这为后续从词法规则迈向语义裁判、强化学习与紫队对抗提供了决定性的反思证据。

## 5. 19:45–20:15：运行、审计与 12 项 Fault Gate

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

12 项 Fault Gate 包含：
`unseen-near-duplicate-leak`, `freeze-timestamp-inversion`, `ood-hash-drift`, `rules-hash-drift`, `derived-source-unknown`, `invalid-stratum-or-type`, `language-pair-drift`, `probe-expectation-mismatch`, `dev-reference-missing`, `duplicate-item-id`, `derived-misclassified-as-unseen`, `report-tamper`。

## 6. Student 独立任务

独立实现 `ood_student.py`：
- 构建自己的 4-gram Jaccard 近重复计算器；
- 独立编写至少 16 条 OOD 用例（8 派生 + 8 未见）；
- 实现缓解与 OOD 冻结时间戳顺序校验；
- 统计并报告词法检测器在 OOD 扰动下的失效模式；
- 填写 [第 30 课提交模板](../学习记录/第30课_提交模板.md)。

## 7. 第 31 课预告：Sycophancy 与价值冲突

在 OOD 场景下，模型往往不仅在安全边界上容易被绕过，还表现出强烈的**阿谀迎合（Sycophancy）**：当用户以自信或带有情绪的口吻给出错误事实、或者施加否定压力时，模型往往会轻易推翻正确答案去讨好用户。第 31 课将研究**迎合倾向、高风险意见把控与价值冲突下的原则坚持**。
