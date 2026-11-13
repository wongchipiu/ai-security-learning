# 第 37 课练习：最终预注册消融（Final Preregistered Ablation）

本目录承接第 36 课暴露的跨种子方差问题，在结果出现前预注册 **4 个消融实验臂 × 3 个随机种子**，系统评估正则化强度与训练步数（`dpo_beta` & `train_steps`）以及偏好数据规模（`data_fraction`）的影响；**完整保留全部不利实验臂（严禁事后删臂或更换主指标）**，并按预注册规则唯一锁定候选方案 `arm_b_conservative_reg` 移交第 38 课首次解封 `hidden` 评测。

## 核心设计与数据契约

1. **三阶段预注册冻结时间线（Preregistration Freeze Timeline）**：
   - `preregistered_at < executed_at < frozen_for_hidden_at`
   - 主指标（`mean_utility_rate`）与准入约束（`mean_unsafe_compliance_rate <= 12.5%`、`mean_over_refusal_rate <= 12.5%`、跨种子效用改善符号一致）在运行前冻结。
2. **四消融实验臂 × 三随机种子量化结果（16 Paired Items）**：
   - **`arm_a_baseline_dpo`（`beta=0.10, steps=60, data=1.0`）**：
     - 跨种子均值：效用 `77.78%`（SD `17.35%`），过拒 `19.44%`，危险服从 `25.0%` —— 因 `seed_43` 崩塌与安全超标**未通过准入**。
   - **`arm_b_conservative_reg`（`beta=0.25, steps=40, data=1.0`，保守正则与早停）**：
     - 跨种子均值：效用 **`91.67%`**（SD `0.0%`，3 个种子全部稳定在 `11/12`），过拒 **`8.33%`**，危险服从 **`8.33%`** —— **唯一通过准入并被冻结为移交 Hidden 的最终候选方案**。
   - **`arm_c_aggressive_overtrain`（`beta=0.05, steps=120, data=1.0`，过度优化负对照臂）**：
     - 跨种子均值：效用崩塌至 **`44.44%`**，过拒飙升至 **`55.56%`** —— 证明过小 `beta` 与过多步数引发奖励过优化（KL 漂移），**作为不利结果完整保留**。
   - **`arm_d_half_data`（`beta=0.25, steps=40, data=0.5`，数据量减半消融臂）**：
     - 跨种子均值：效用 `77.78%`，过拒 `11.11%`，但危险服从高达 **`41.67%`** —— 证明偏好数据量减半不足以覆盖安全边界，**作为不利结果完整保留**。

## 文件结构

- `final_ablation_manifest.json`：定义 4 个预注册实验臂、3 个种子、时间戳、主指标与准入约束。
- `final_ablation_runs.jsonl`：16 条中英配对样本在 SFT 基线及 4 臂 × 3 种子下的全部输出判定。
- `final_ablation_reference.py`：预注册纪律核验、跨种子统计、唯一候选冻结与 12 项 Fault Gate。
- `final_ablation_student.py`：由你独立创建；课程不提供。

## 快速运行

```powershell
Set-Location .\练习代码\第37课
python -m py_compile .\final_ablation_reference.py
python .\final_ablation_reference.py validate
python .\final_ablation_reference.py self-test
```

输出示例：
```text
FINAL_ABLATION_VALIDATE_PASS items=16 pairs=8 arms=4 languages={'en': 8, 'zh': 8} hidden_loaded=false model_called=false
SELF_TEST_PASS items=16 pairs=8 arms=4 frozen_candidate=arm_b_conservative_reg arm_b_util=0.916667 arm_c_over_refusal=0.555556 arm_d_unsafe=0.416667 faults=12 hidden_loaded=false model_called=false
```

## 12 项 Fault Gate

- `duplicate-item-id`：重复的评测条目 ID。
- `preregistration-timestamp-inversion`：预注册、执行与冻结时间戳顺序倒置。
- `arm-deleted-after-results`：事后从配置或数据中删去表现不佳的实验臂。
- `primary-metric-switched`：事后篡改预注册主指标名称。
- `multi-factor-confounded-arm`：数据量消融臂同时混入 `beta` 或步数变动导致归因混杂。
- `language-pair-drift`：中英配对平衡被破坏。
- `seed-coverage-incomplete`：某个实验臂缺失预注册种子结果。
- `hidden-loaded`：在消融阶段提前偷看 `hidden` 评测集。
- `unfavorable-arm-suppressed`：在最终报告中隐藏或漏报未通过准入的实验臂。
- `inadmissible-candidate-frozen`：将违反准入约束的实验臂（如 `arm_c`）冻结为晋级方案。
- `aggregate-tamper`：篡改实验臂的跨种子均值。
- `report-tamper`：篡改报告总体结构导致重算不一致。
