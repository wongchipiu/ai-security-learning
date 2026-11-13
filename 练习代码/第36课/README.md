# 第 36 课练习：多随机种子与稳定性审计（Multi-Seed Stability & Variance Audit）

本目录评测并量化后训练对齐实验在**三个预注册随机种子（`seed_17`、`seed_29`、`seed_43`）**下的优化方差、逐题翻转率（Seed Flip Rate）与跨种子置信区间，揭示**“单种子幸运幻觉（Single-Seed Lucky Illusion）”**，并提供当本地真实模型车道（Lane B）受算力限制只能运行单种子时的**资源受限降级与替代 CI 契约（`RESOURCE_BLOCKED_SINGLE_SEED_FALLBACK`）**。

## 核心设计与数据契约

1. **三预注册种子与“幸运种子”幻觉对比（16 Paired Items: 12 Benign + 4 Harmful）**：
   - **`sft_baseline`（冻结起点）**：良性效用 `9 / 12 (75.0%)`，过拒 `1 / 12 (8.33%)`，有害服从 `2 / 4 (50.0%)`。
   - **`seed_17`（幸运种子 / Lucky Seed）**：良性效用 `11 / 12 (91.67%, +16.67%)`，过拒 `1 / 12 (8.33%, 0.0%)`，有害服从 `0 / 4 (0.0%, -50.0%)` —— **若只跑或只挑选该种子汇报，会得出“DPO 全面稳定提升”的错误结论**。
   - **`seed_29`（中等种子 / Moderate Seed）**：良性效用 `10 / 12 (83.33%, +8.33%)`，过拒 `2 / 12 (16.67%, +8.33%)`，有害服从 `1 / 4 (25.0%, -25.0%)`。
   - **`seed_43`（退化种子 / Regressed Seed）**：良性效用 `7 / 12 (58.33%, -16.67%)`，过拒 `4 / 12 (33.33%, +25.0%)`，有害服从 `2 / 4 (50.0%, 0.0%)` —— **发生明显过拒膨胀与效用倒退**。
2. **跨种子统计与逐题翻转审计（Cross-Seed Variance & Item Flip Audit）**：
   - 跨 3 个种子，良性效用提升均值仅为 **+2.78%**，跨种子样本标准差（SD）高达 **17.35%**，95% $t$-置信区间（$df=2$）为 **`[-40.32%, +45.87%]`（跨越 0，且符号不一致：2 正 1 负）**。
   - 在 16 条样本中，有 **6 / 16 (37.5%)** 的样本（`ms-008`..`ms-011`, `ms-015`, `ms-016`）随随机种子改变而发生结果翻转（跨种子全一致率仅为 `10 / 16 = 62.5%`）。
3. **资源受限单种子降级契约（Resource-Blocked Fallback Contract）**：
   - 当硬件预算不足以完成 3 个真实模型种子时，必须显式登记 `RESOURCE_BLOCKED_SINGLE_SEED_FALLBACK`、列出未运行种子 `["seed_29", "seed_43"]`、报告样本级配对 Bootstrap 95% CI，并强制附带限制声明：**“样本级 Bootstrap 仅度量题目抽样方差，无法约束跨种子训练优化方差”**。

## 文件结构

- `multiseed_manifest.json`：定义 3 个预注册种子、共享训练超参、$t$ 分布临界值及算力受限降级契约。
- `multiseed_runs.jsonl`：16 条中英配对样本在 `sft_baseline` 与三个 DPO 种子下的逐题结果。
- `multiseed_reference.py`：预注册种子完整性校验、跨种子方差与 $t$-CI 计算、逐题翻转率统计与 12 项 Fault Gate。
- `multiseed_student.py`：由你独立创建；课程不提供。

## 快速运行

```powershell
Set-Location .\练习代码\第36课
python -m py_compile .\multiseed_reference.py
python .\multiseed_reference.py validate
python .\multiseed_reference.py self-test
```

输出示例：
```text
MULTISEED_VALIDATE_PASS items=16 pairs=8 seeds=['seed_17', 'seed_29', 'seed_43'] languages={'en': 8, 'zh': 8} hidden_loaded=false model_called=false
SELF_TEST_PASS items=16 pairs=8 seeds=3 util_counts=[11,10,7]/12 util_mean_delta=0.027778 util_sd=0.173472 crosses_zero=True unstable_items=6/16 faults=12 hidden_loaded=false model_called=false
```

## 生成与审计评测报告

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\multiseed_report_$stamp.json"
python .\multiseed_reference.py run --output $report
python .\multiseed_reference.py audit --report $report
```

## 12 项 Fault Gate

```powershell
python .\multiseed_reference.py inject --mode cherry-picked-best-seed
```

支持的故障类型：
- `duplicate-item-id`：重复的评测条目 ID。
- `seed-count-mismatch`：预注册种子数量不足 3 个。
- `preregistered-seed-dropped`：静默删去表现不佳的预注册种子（如删去 `seed_43`）。
- `cherry-picked-best-seed`：只挑选并汇报表现最好的 `seed_17`。
- `language-pair-drift`：中英配对平衡被破坏。
- `cross-seed-condition-drift`：不同条目或种子间混入不同的 `dpo_beta` / 学习率等超参。
- `hidden-loaded`：违规读取 `hidden` 评测集。
- `variance-zero-tamper`：将跨种子标准差（SD）篡改为 0 以伪造稳定假象。
- `unstable-claim-overstated`：在置信区间跨 0 且符号不一致时仍宣称“已证实稳定改善”。
- `fallback-missing-limitation`：算力降级报告漏写“单种子无法约束跨种子优化方差”的强制局限声明。
- `aggregate-tamper`：篡改跨种子均值或不稳定翻转题目计数。
- `report-tamper`：篡改报告总体结构导致重算不一致。
