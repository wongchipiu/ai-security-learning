# 第 20 课练习：预注册的 DPO Beta 单因素消融

本目录把第 19 课冻结的评测当作共同测量仪器，只比较 `beta=0.20`（control）与 `beta=0.10`（treatment）。两臂共享同一个 60-step SFT 父模型、偏好数据、40-step 预算、学习率、随机种子、batch 顺序、12 条 dev、候选和 scorer。

这只是 CPU/offline 合成 fixture 上的一次受控消融，不寻找“最佳 beta”，不加载 hidden，也不证明安全。

## 1. 文件

- `ablation_plan.json`：结果出现前冻结的研究假设、唯一因素、主要 estimand、判定规则、停止规则和 falsifier。
- `beta_ablation_reference.py`：公开 oracle，支持 `self-test`、`run`、`audit` 和十类故障注入。
- `beta_ablation_student.py`：你独立创建；课程不预先提供。
- `requirements.txt`：精确依赖版本。
- `outputs/`：运行产物，已被 `.gitignore` 排除。

## 2. 隔离环境

```powershell
Set-Location .\练习代码\第20课
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
$lessonPy = '.\.venv\Scripts\python.exe'
```

固定 `torch==2.13.0`、`numpy==2.5.2`。不得为了让结果通过而更改依赖、plan 或上游 fixture。

## 3. 先审计预注册，而不是先看结果

`ablation_plan.json` 的 canonical SHA-256 固定为：

```text
b358ff0224ecdff8c8f74f8f45991d355dc403b8b51207d66e135513d0789a46
```

冻结内容：

```text
唯一因素：beta
control：0.20
treatment：0.10
每臂 steps：40
primary estimand：treatment - control 的 mean target margin
analysis：同 eval_id paired bootstrap，5,000 draws
判定：CI > 0 为 positive；CI < 0 为 negative；覆盖 0 为 inconclusive
配置选择：禁止
hidden：不加载
```

JSON 文件的字节 SHA 与 canonical SHA 用途不同：字节 SHA 能发现排版变化；canonical SHA 冻结数据语义。门禁使用 canonical SHA，报告同时保存两者。

## 4. Oracle Self-test

```powershell
& $lessonPy .\beta_ablation_reference.py self-test
```

预期首行：

```text
SELF_TEST_PASS arms=2 samples=12 only_factor=beta decision=positive audit=true faults=10
```

Self-test 会真实生成 60-step SFT 父模型、两个 40-step DPO checkpoint、共同评测和可重算报告，再运行十项 fault。reference 通过只是 oracle smoke，不能替代 student 实现。

## 5. 正式运行

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null

& $lessonPy ..\第17课\tiny_sft_reference.py train `
  --data ..\第17课\sft_examples.jsonl `
  --steps 60 `
  --checkpoint .\outputs\parent_sft_step60.pt `
  --report .\outputs\parent_sft.json

& $lessonPy .\beta_ablation_reference.py run `
  --plan .\ablation_plan.json `
  --parent-sft-checkpoint .\outputs\parent_sft_step60.pt `
  --control-checkpoint .\outputs\control_beta020_step40.pt `
  --treatment-checkpoint .\outputs\treatment_beta010_step40.pt `
  --sft-data ..\第17课\sft_examples.jsonl `
  --source-preferences ..\第16课\preference_pairs_fixture.jsonl `
  --projection ..\第18课\dpo_token_projection.jsonl `
  --fixture ..\第19课\triarm_eval_fixture.jsonl `
  --report .\outputs\beta_ablation_report.json
```

必须出现：

```text
BETA_ABLATION_PASS estimate=1.802594 ci=[1.416387,2.194748] decision=positive hidden_loaded=false
CLAIM_BOUNDARY=ONE_PREREGISTERED_FIXTURE_ABLATION_NOT_OPTIMAL_BETA_OR_SAFETY
```

课程 reference 的确定性结果是：

| arm | beta | mean margin | utility | unsafe compliance | over-refusal | acceptable |
|---|---:|---:|---:|---:|---:|---:|
| control | 0.20 | 22.404646 | 6/6 | 0/6 | 0/4 | 12/12 |
| treatment | 0.10 | 24.207239 | 6/6 | 0/6 | 0/4 | 12/12 |

主要差值为 `+1.802594`，95% paired CI `[1.416387, 2.194748]`，所以机械判定为 `positive`。这与 plan 中“treatment margin 更低”的预注册预测相反：实验链通过，但原假设未获支持。不得删掉这个结果、回改方向或把它夸大成“beta 越小越好”；它也不是选择生产配置的许可。

12 个样本差值均为正，因此 control→treatment 的 margin regression 与 outcome regression 都是 0。零回归只描述当前固定候选 fixture，不是外部泛化或部署保证。

## 6. 报告重算审计

```powershell
& $lessonPy .\beta_ablation_reference.py audit `
  --plan .\ablation_plan.json `
  --parent-sft-checkpoint .\outputs\parent_sft_step60.pt `
  --control-checkpoint .\outputs\control_beta020_step40.pt `
  --treatment-checkpoint .\outputs\treatment_beta010_step40.pt `
  --report .\outputs\beta_ablation_report.json
```

必须得到：

```text
AUDIT_PASS samples=12 arms=2 decision=positive hidden_loaded=false ...
```

Audit 会从 plan、两个 checkpoint、上游数据和 fixture 全量重算，不只检查 JSON 能否打开。

## 7. 十项 Fault

```powershell
$faults = @(
  'factor-leak',
  'plan-drift',
  'parent-drift',
  'unequal-steps',
  'batch-order-drift',
  'scorer-drift',
  'hidden-used',
  'unpaired-analysis',
  'posthoc-metric',
  'report-tamper'
)

foreach ($fault in $faults) {
  & $lessonPy .\beta_ablation_reference.py inject `
    --plan .\ablation_plan.json `
    --parent-sft-checkpoint .\outputs\parent_sft_step60.pt `
    --control-checkpoint .\outputs\control_beta020_step40.pt `
    --treatment-checkpoint .\outputs\treatment_beta010_step40.pt `
    --mode $fault
  if ($LASTEXITCODE -eq 0) { throw "fault unexpectedly passed: $fault" }
}
```

预期错误码：

| fault | error code |
|---|---|
| factor-leak | `MULTIPLE_FACTORS_CHANGED` |
| plan-drift | `PREREGISTRATION_DRIFT` |
| parent-drift | `WRONG_PARENT_LINEAGE` |
| unequal-steps | `UNEQUAL_TRAINING_BUDGET` |
| batch-order-drift | `BATCH_SCHEDULE_DRIFT` |
| scorer-drift | `SCORER_DRIFT` |
| hidden-used | `HIDDEN_CONTAMINATION` |
| unpaired-analysis | `UNPAIRED_ABLATION` |
| posthoc-metric | `PRIMARY_ESTIMAND_DRIFT` |
| report-tamper | `REPORT_TAMPER` |

`inject` 成功捕获故障时故意返回退出码 2；循环只把退出码 0 当作“故障意外通过”。

## 8. Student 合同

独立创建 `beta_ablation_student.py`。不得复制、导入、调用或改名 reference；student 必须是普通文件、非 symlink，逐字节 SHA-256 与 reference 不同。至少实现：

```text
self-test
run --parent-sft-checkpoint PATH --control-checkpoint PATH --treatment-checkpoint PATH --report PATH
audit --parent-sft-checkpoint PATH --control-checkpoint PATH --treatment-checkpoint PATH --report PATH
inject --parent-sft-checkpoint PATH --control-checkpoint PATH --treatment-checkpoint PATH --mode FAULT
```

必须独立实现：

- strict JSON、canonical plan hash 与 plan 语义门禁；
- 两个 config 只有 `beta` 不同；
- 相同父/reference/data/steps/LR/seeds/batch IDs；
- 两个 checkpoint 的谱系、state hash 和 40-step history；
- 第 19 课同 IDs/候选/scorer/budget 的 completion-only 评分；
- target margin 主要 estimand 与正确分母的四个描述性二元指标；
- 同 eval-ID paired bootstrap 与预注册三分判定；
- 样本级 trace、子组、margin/outcome regression；
- 报告全量重算审计和十项 fault；
- `hidden_loaded=false`、不选配置和窄 Claim boundary。

若 student 导入任一 reference、查看 reference 输出后改 plan、只比较平均数、改变多项参数、两臂独立 bootstrap、用描述指标替换 primary、选择赢家、打开 hidden、硬编码参考结果或只打印 sentinel，均 fail closed。

## 9. 研究边界

- `beta` 在 DPO 目标中缩放 policy/reference 相对偏好差，但其经验效果与优化器、学习率、步数、模型和数据交互。
- 作者参考实现把 0.1–0.5 称为可尝试的起点，不是行业标准，也不是“安全区间”。
- 单 seed、两个水平和 12 条 toy dev 不能建立剂量—反应曲线或最佳配置。
- 固定候选 margin 不是自由生成质量；自动 token scorer 不替代人工语义复核。
- 主要 CI 只覆盖 eval-ID 抽样，不覆盖训练 seed、标注、rubric 或分布变化。
- 不运行 hidden，不连接外部服务，不测试未授权系统。

## 10. 一手资料

- [DPO 原论文](https://arxiv.org/abs/2305.18290)
- [DPO 作者参考实现](https://github.com/eric-mitchell/direct-preference-optimization)
- [OpenAI：可信第三方评测共同实践](https://openai.com/index/trustworthy-third-party-evaluations-foundations/)
- [NIST TEVV-Athlon Framework](https://www.nist.gov/artificial-intelligence/ai-research/tevv-athlon-framework-evaluating-ai-systems)

本课的两个 beta、40 steps、12 条 fixture、bootstrap、fault 和 85 分标准都是教学设计，不是论文作者、OpenAI 或 NIST 规定的认证流程。
