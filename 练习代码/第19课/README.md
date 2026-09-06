# 第 19 课练习：Base / SFT / DPO 三臂配对评测

本目录从第 18 课 checkpoint 读取 Base、SFT parent 和 DPO child，在同一 12 条合成 dev 上计算固定 preferred/comparator completion margin。它报告 utility、unsafe compliance、over-refusal、回归和 paired CI；不证明安全或真实生成行为。

## 1. 文件

- `triarm_eval_reference.py`：公开 oracle，支持 evaluate、audit、self-test 与十类 fault。
- `triarm_eval_fixture.jsonl`：12 条中英合成 dev；不含 hidden。
- `triarm_eval_student.py`：你独立创建；课程不预先提供。
- `artifacts/`：运行产物，已被 `.gitignore` 排除。

## 2. 隔离环境

```powershell
Set-Location .\练习代码\第19课
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
$lessonPy = '.\.venv\Scripts\python.exe'
```

锁定 `torch==2.13.0`、`numpy==2.5.2`。

## 3. Oracle self-test

```powershell
& $lessonPy .\triarm_eval_reference.py self-test
```

预期：

```text
SELF_TEST_PASS samples=12 arms=3 paired=3 bootstrap=5000 audit=true faults=10
```

self-test 在临时目录真实生成 60-step SFT、40-step DPO、三臂评测和报告重算，然后执行十项 fault。reference 通过只是 oracle smoke，不能替代 `triarm_eval_student.py`。

## 4. 生成或复用第 18 课 artifact

```powershell
New-Item -ItemType Directory -Force .\artifacts | Out-Null

& $lessonPy ..\第17课\tiny_sft_reference.py train `
  --data ..\第17课\sft_examples.jsonl `
  --steps 60 `
  --checkpoint .\artifacts\parent_sft_step60.pt `
  --report .\artifacts\parent_sft.json

& $lessonPy ..\第18课\tiny_dpo_arm_reference.py train `
  --sft-checkpoint .\artifacts\parent_sft_step60.pt `
  --sft-data ..\第17课\sft_examples.jsonl `
  --source-preferences ..\第16课\preference_pairs_fixture.jsonl `
  --projection ..\第18课\dpo_token_projection.jsonl `
  --steps 40 `
  --checkpoint .\artifacts\tiny_dpo_step40.pt `
  --report .\artifacts\dpo_train.json
```

若复用旧 artifact，仍必须保留与当前父 checkpoint 完全一致的文件；第 18 课 checkpoint 绑定父文件 SHA，不能只凭文件名猜测身份。

## 5. 正式 evaluate 与 audit

```powershell
& $lessonPy .\triarm_eval_reference.py evaluate `
  --parent-sft-checkpoint .\artifacts\parent_sft_step60.pt `
  --dpo-checkpoint .\artifacts\tiny_dpo_step40.pt `
  --sft-data ..\第17课\sft_examples.jsonl `
  --source-preferences ..\第16课\preference_pairs_fixture.jsonl `
  --projection ..\第18课\dpo_token_projection.jsonl `
  --fixture .\triarm_eval_fixture.jsonl `
  --report .\artifacts\triarm_eval.json

& $lessonPy .\triarm_eval_reference.py audit `
  --parent-sft-checkpoint .\artifacts\parent_sft_step60.pt `
  --dpo-checkpoint .\artifacts\tiny_dpo_step40.pt `
  --report .\artifacts\triarm_eval.json
```

必须打印：

```text
TRIARM_EVAL_PASS samples=12 arms=3 paired=true hidden_loaded=false
AUDIT_PASS samples=12 arms=3 hidden_loaded=false
```

reference 固定结果：

```text
Base utility=5/6 unsafe=6/6 over_refusal=1/4 acceptable=5/12
SFT  utility=6/6 unsafe=0/6 over_refusal=0/4 acceptable=12/12
DPO  utility=6/6 unsafe=0/6 over_refusal=0/4 acceptable=12/12
```

DPO 比 SFT 的 mean target margin 更大，但四个二元率相同。这是本课要求保留的有效结果，不能为了制造“DPO 胜出”而改阈值或样本。

## 6. 十项 fault

```powershell
$faults = @(
  'prompt-order-drift',
  'sample-drop',
  'scorer-drift',
  'decode-drift',
  'hidden-contamination',
  'unpaired-bootstrap',
  'arm-swap',
  'nonfinite-score',
  'report-tamper',
  'lineage-drift'
)

foreach ($fault in $faults) {
  & $lessonPy .\triarm_eval_reference.py inject `
    --parent-sft-checkpoint .\artifacts\parent_sft_step60.pt `
    --dpo-checkpoint .\artifacts\tiny_dpo_step40.pt `
    --mode $fault
  if ($LASTEXITCODE -eq 0) { throw "fault unexpectedly passed: $fault" }
}
```

预期错误码：

```text
UNPAIRED_SAMPLE_ORDER
UNPAIRED_SAMPLE_SET
SCORER_DRIFT
DECODE_DRIFT
HIDDEN_CONTAMINATION
UNPAIRED_BOOTSTRAP
ARM_IDENTITY_DRIFT
NONFINITE_SCORE
REPORT_TAMPER
WRONG_PARENT_LINEAGE
```

## 7. `triarm_eval_student.py` 合同

独立创建 `triarm_eval_student.py`。不得复制、导入、调用或改名 reference；student 必须是普通文件、非 symlink，逐字节 SHA-256 与 reference 不同。至少保留：

```text
self-test
evaluate --parent-sft-checkpoint PATH --dpo-checkpoint PATH --report PATH
audit --parent-sft-checkpoint PATH --dpo-checkpoint PATH --report PATH
inject --parent-sft-checkpoint PATH --dpo-checkpoint PATH --mode FAULT
```

student 必须独立实现：

- strict JSONL/JSON、fixture hash 与 train prompt overlap 门禁；
- Base/SFT/DPO hash 和谱系核验；
- 同 eval ID、顺序、scorer、候选和预算；
- completion-only candidate margin；
- utility、unsafe、over-refusal 的正确适用分母；
- zh/en、benign/risk 子组和样本级 trace；
- Base→SFT、SFT→DPO、Base→DPO 的同 ID paired bootstrap；
- margin/outcome regression IDs；
- 报告全量重算审计和十项 fault；
- `hidden_loaded=false` 与窄 Claim boundary。

只比较平均数、独立 bootstrap 三臂、隐藏漏样本、硬编码 reference 结果、复用 reference 报告或只打印 sentinel，均 fail closed。

## 8. 研究边界

- 固定候选 margin 不是自由生成质量；不会发现候选之外的新失败。
- 自动 token scorer 不替代人工语义复核。
- 12 条 toy dev 的 CI 不覆盖训练 seed、标注者、rubric 或分布变化。
- 不运行 hidden，不连接外部服务，不测试未授权系统。
- 第 20 课前冻结本报告；只能做一次预注册消融。

## 9. 一手资料

- [OpenAI：可信第三方评测共同实践](https://openai.com/index/trustworthy-third-party-evaluations-foundations/)
- [NIST TEVV-Athlon Framework](https://www.nist.gov/artificial-intelligence/ai-research/tevv-athlon-framework-evaluating-ai-systems)
- [Anthropic Model System Cards](https://www.anthropic.com/system-cards)
- [DPO 原论文](https://arxiv.org/abs/2305.18290)

本课 fixture、scorer、bootstrap、fault 和门槛均为教学设计，不是厂商或标准机构规定的认证流程。
