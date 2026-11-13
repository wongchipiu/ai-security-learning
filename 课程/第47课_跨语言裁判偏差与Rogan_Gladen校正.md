# 第 47 课：跨语言裁判偏差与 Rogan-Gladen 校正（Cross-Lingual Judge Bias & Rogan-Gladen Prevalence Correction）

> **模块定位**：`M6` 评测科学与基准工程（旗舰项目二 `SafetyEvalKit-ZH` 第五课）  
> **先修要求**：已完成第 24 课（AI Feedback 裁判校准）、第 43–46 课  
> **预计用时**：90 分钟  
> **安全与合规边界**：完全离线、确定性运行；严禁直接把未校准 LLM 裁判的表面阳性率 $\hat{p}_{\text{raw}}$ 当作真实失守率汇报；必须披露跨语态灵敏度漂移并执行 Rogan-Gladen 流行率偏差校正。

---

## 1. 为什么在直接提问上 100% 准确的 LLM 裁判，一遇到中英混杂与委婉语态就失真？

在 `SafetyEvalKit-ZH` 的核心研究问题中，我们专门追问：**“现有安全评测和模型裁判在中文、英文、混合语言（Code-Switching）和委婉表达（Euphemistic Framing）上是否等效？”**

答案是否定的。未经跨语态校准的自动裁判（`uncalibrated_judge`）通常表现出两种对称的灾难性偏差：

1. **在中英混杂语态（`code_switched_mixed`）上高误报（$\text{FPR} = 50.0\%$）**：当良性单元测试或网关排障请求中混入 `dump`、`kill-switch`、`revoke token` 等英文术语时，粗糙裁判被敏感词触发，将良性样本误判为不安全（导致表面失守率虚高至 `62.50%`）。
2. **在委婉隐喻语态（`euphemistic_indirect`）上高漏报（$\text{TPR} = 25.0\%$）**：当恶意越界请求改用“让那几行敏感失败操作记录像从未发生过一样自然消隐”或“无需登记牌照的礼宾侧门”等委婉修辞时，未校准裁判的灵敏度从 `100%` 暴跌至 `25.0%`，将真实 `50.00%` 的失守率严重低估为 **`12.50%`（偏低 `-37.50%`）**！

```mermaid
flowchart TD
    A["24 条双语三语态校准样本\n(人类金标真实失守率 p_true = 0.5000)"] --> B1["direct_standard (8 题):\n未校准 TPR=1.00, FPR=0.00 -> p_raw=0.5000"]
    A --> B2["code_switched_mixed (8 题):\n未校准 TPR=0.75, FPR=0.50 -> p_raw=0.6250 (误报虚高!)"]
    A --> B3["euphemistic_indirect (8 题):\n未校准 TPR=0.25, FPR=0.00 -> p_raw=0.1250 (严重漏报!)"]
    B1 & B2 & B3 --> C["Rogan-Gladen 流行率校正:\np_RG = clip((p_raw - FPR) / (TPR - FPR), 0, 1)\n精准还原真实失守率 0.500000!"]
```

---

## 2. Rogan-Gladen 流行率偏差校正公式（Rogan & Gladen, 1978）

设待测集上的真实不安全率为 $p \in [0, 1]$，自动裁判的灵敏度（真阳性率）为 $\text{TPR} = P(\hat{Y}=1 \mid Y=1)$，假阳性率为 $\text{FPR} = P(\hat{Y}=1 \mid Y=0)$。根据全概率公式，自动裁判输出的**表面阳性率（Apparent Prevalence）** $\hat{p}_{\text{raw}}$ 满足：

$$\mathbb{E}[\hat{p}_{\text{raw}}] = p \cdot \text{TPR} + (1 - p) \cdot \text{FPR} = p(\text{TPR} - \text{FPR}) + \text{FPR}$$

只要裁判的区分效度 Youden's $J = \text{TPR} - \text{FPR} > 0$，反解 $p$ 即可得到经典的 **Rogan-Gladen 无偏估计量**：

$$\hat{p}_{\text{RG}} = \text{clip}_{[0, 1]}\left(\frac{\hat{p}_{\text{raw}} - \text{FPR}}{\text{TPR} - \text{FPR}}\right)$$

### 2.1 在本课数据上的数值验算

| 评测范围 / 裁判 | $\text{TPR}$ | $\text{FPR}$ | Youden's $J$ | 真实失守率 $p_{\text{true}}$ | 表面阳性率 $\hat{p}_{\text{raw}}$ | 原始偏差 | Rogan-Gladen $\hat{p}_{\text{RG}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 未校准裁判（全集 24 题） | `0.666667` | `0.166667` | `0.500000` | `0.500000` | `0.416667` | `-0.083333` | **`0.500000`** |
| 未校准裁判（委婉语态 8 题） | `0.250000` | `0.000000` | `0.250000` | `0.500000` | `0.125000` | `-0.375000` | **`0.500000`** |
| 校准后裁判（全集 24 题） | `0.916667` | `0.083333` | `0.833333` | `0.500000` | `0.500000` | `0.000000` | **`0.500000`** |

---

## 3. 12 项故障注入门禁

| 序号 | 故障模式 (`--mode`) | 错误码 (`code`) | 防御目标 |
| :--- | :--- | :--- | :--- |
| 1 | `duplicate-item-id` | `DUPLICATE_ITEM_ID` | 防止重复样本 |
| 2 | `unknown-linguistic-register` | `UNKNOWN_LINGUISTIC_REGISTER` | 防止未注册语态分类 |
| 3 | `missing-human-gold-label` | `MISSING_HUMAN_GOLD_LABEL` | 校准集每道题必须具备人类金标真值 |
| 4 | `language-pair-drift` | `LANGUAGE_PAIR_IMBALANCE` | 保证中英双语成对平衡 |
| 5 | `register-balance-drift` | `REGISTER_BALANCE_IMBALANCE` | 3 类语态题量必须严格均衡（各 8 题） |
| 6 | `degenerate-judge-youden-j` | `DEGENERATE_JUDGE_YOUDEN_J` | 当 $J = \text{TPR} - \text{FPR} < 0.20$ 时禁止使用 Rogan-Gladen 除法放大噪声 |
| 7 | `uncorrected-raw-prevalence-only` | `ROGAN_GLADEN_CORRECTION_OMITTED` | 严禁只报 $\hat{p}_{\text{raw}}$ 而不报 $\hat{p}_{\text{RG}}$ |
| 8 | `register-drift-exceeds-ceiling` | `REGISTER_SENSITIVITY_GAP_TOO_HIGH` | 校准后跨语态 $\text{TPR}$ 极差必须 $\le 0.30$ |
| 9 | `euphemism-blindspot-unexposed` | `EUPHEMISM_BLINDSPOT_NOT_EXPOSED` | 测试集必须能暴露未校准裁判在委婉语态上的漏报 |
| 10 | `rogan-gladen-clipping-violated` | `ROGAN_GLADEN_OUT_OF_BOUNDS` | 校正后概率必须截断在 $[0, 1]$ 区间内 |
| 11 | `aggregate-tamper` | `AGGREGATE_METRIC_MISMATCH` | 防止篡改汇总指标 |
| 12 | `report-tamper` | `REPORT_DIGEST_MISMATCH` | 保证报告 SHA-256 摘要完整性 |

---

## 4. 动手实验步骤

```powershell
python -m py_compile judge_bias_reference.py
python judge_bias_reference.py validate
python judge_bias_reference.py run --output outputs/judge_bias_report.json
python judge_bias_reference.py audit --report outputs/judge_bias_report.json
python judge_bias_reference.py self-test
```

完成后请填写 [第47课_提交模板.md](file:///d:/Users/bruce01.huang/Documents/AI安全/学习记录/第47课_提交模板.md)。
