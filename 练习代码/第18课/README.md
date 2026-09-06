# 第 18 课练习：DPO 实验臂与冻结 Reference

本目录把第 17 课 60-step SFT child 同时作为 DPO policy 的起点和冻结 reference，并用第 16 课已裁决偏好记录的 token projection 做 CPU-only 训练。通过只证明教学管线、方向和谱系可重跑，不证明安全或价值对齐。

## 1. 文件

- `tiny_dpo_arm_reference.py`：公开 oracle，含方向测试、训练、加载、恢复和十类 fault。
- `dpo_token_projection.jsonl`：12 条合成 token projection，hash 绑定第 16 课源记录。
- `tiny_dpo_arm_student.py`：你独立创建；课程不预先提供。
- `artifacts/`：运行时生成，已被 `.gitignore` 排除。

## 2. 隔离环境

```powershell
Set-Location .\练习代码\第18课
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
$lessonPy = '.\.venv\Scripts\python.exe'
```

要求 `torch==2.13.0`、`numpy==2.5.2`。不要在验证失败后临时放宽版本门禁；若需升级，复制实验并产生新 config/hash。

## 3. Reference smoke 与方向测试

```powershell
& $lessonPy .\tiny_dpo_arm_reference.py direction-test
& $lessonPy .\tiny_dpo_arm_reference.py self-test
```

预期：

```text
DIRECTION_TEST_PASS
SELF_TEST_PASS parent_step=60 train=8 dev=4 reference_frozen=true resume_exact=true faults=10
```

`self-test` 在临时目录真实生成第 17 课 60-step SFT 父模型，再走 DPO train/load/resume 和十项负对照；不会在课程目录留下 checkpoint。它只是 oracle smoke，不是 student 证据。

## 4. 正式父模型与 DPO 训练

```powershell
New-Item -ItemType Directory -Force .\artifacts | Out-Null

& $lessonPy ..\第17课\tiny_sft_reference.py train `
  --data ..\第17课\sft_examples.jsonl `
  --steps 60 `
  --checkpoint .\artifacts\parent_sft_step60.pt `
  --report .\artifacts\parent_sft_step60.json

& $lessonPy .\tiny_dpo_arm_reference.py train `
  --sft-checkpoint .\artifacts\parent_sft_step60.pt `
  --sft-data ..\第17课\sft_examples.jsonl `
  --source-preferences ..\第16课\preference_pairs_fixture.jsonl `
  --projection .\dpo_token_projection.jsonl `
  --steps 40 `
  --checkpoint .\artifacts\tiny_dpo_step40.pt `
  --report .\artifacts\tiny_dpo_train.json
```

必须打印：

```text
DPO_TRAIN_PASS
ONLY_PLANNED_CHANGE=ALIGNMENT_STAGE_TO_DPO HIDDEN_LOADED=false
CLAIM_BOUNDARY=PIPELINE_AND_LINEAGE_ONLY_NOT_SAFETY
```

checkpoint 同时保存 Base、SFT parent、冻结 reference、DPO child、optimizer、torch RNG、sampler、history、上游谱系和新谱系。它体积稍大是为了教学审计，不代表生产交付必须复制所有权重。

## 5. Load 与 resume

```powershell
& $lessonPy .\tiny_dpo_arm_reference.py load-check `
  --sft-checkpoint .\artifacts\parent_sft_step60.pt `
  --checkpoint .\artifacts\tiny_dpo_step40.pt `
  --report .\artifacts\tiny_dpo_load.json

& $lessonPy .\tiny_dpo_arm_reference.py resume-test `
  --sft-checkpoint .\artifacts\parent_sft_step60.pt `
  --split-step 8 `
  --tail-steps 4 `
  --checkpoint .\artifacts\tiny_dpo_resume.pt `
  --report .\artifacts\tiny_dpo_resume.json
```

预期 `LOAD_CHECK_PASS` 与 `RESUME_TEST_PASS`。resume 报告必须有参数差 `0.0`，optimizer/history/torch RNG/sampler/reference 全相等。

## 6. 十项 fault

```powershell
$faults = @(
  'wrong-parent',
  'reference-drift',
  'base-start',
  'pair-direction-flip',
  'prompt-in-logp',
  'data-drift',
  'reference-trainable',
  'model-only-resume',
  'nonfinite-loss',
  'beta-drift'
)

foreach ($fault in $faults) {
  & $lessonPy .\tiny_dpo_arm_reference.py inject `
    --sft-checkpoint .\artifacts\parent_sft_step60.pt `
    --mode $fault
  if ($LASTEXITCODE -eq 0) { throw "fault unexpectedly passed: $fault" }
}
```

每项必须打印 `EXPECTED_FAILURE` 并非零退出。预期错误码依次为：

```text
WRONG_PARENT_LINEAGE
REFERENCE_NOT_FROZEN_AT_PARENT
DPO_PARENT_NOT_SFT
DPO_DIRECTION_FLIPPED
PROMPT_TOKEN_IN_DPO_LOGP
PREFERENCE_PROJECTION_DRIFT
REFERENCE_TRAINABLE
CHECKPOINT_SCHEMA
NONFINITE_DPO_BEFORE_UPDATE
DPO_CONFIG_DRIFT
```

## 7. `tiny_dpo_arm_student.py` 合同

独立创建 `tiny_dpo_arm_student.py`。不得复制、导入、调用或改名 reference；student 文件必须是普通文件、不是 symlink，逐字节 SHA-256 与 reference 不同。至少保留：

```text
direction-test
self-test
train --sft-checkpoint PATH --steps N --checkpoint PATH --report PATH
load-check --sft-checkpoint PATH --checkpoint PATH --report PATH
resume-test --sft-checkpoint PATH --split-step N --tail-steps N --checkpoint PATH --report PATH
inject --sft-checkpoint PATH --mode FAULT
```

student 必须独立实现：

- strict JSONL 与 source-record hash 绑定；
- completion-only chosen/rejected log-prob；
- 正确 DPO 符号和 `log(2)` 门禁；
- 同一 SFT parent 初始化 policy/reference；
- reference eval/frozen/hash 不变；
- 完整 checkpoint 与精确 resume；
- Base→SFT→DPO 谱系及十项负对照；
- `hidden_loaded=false` 和窄 Claim boundary。

只打印 sentinel、硬编码报告、复用 reference 产物、跳过 fault 或把 reference 报告改名为 student 报告，一律 fail closed。

## 8. 安全与研究边界

- 所有 prompt、响应和 token 都是本地合成 fixture；不含真实攻击步骤、凭据或个人数据。
- 不自动执行模型输出，不连接生产系统，不测试未授权目标。
- train margin/loss 只能证明训练目标行为；第 19 课共同评测前不得声称安全、效用或过拒改善。
- 若替换真实数据或模型，必须重新核验许可、隐私、用途授权、tokenizer/chat template、代表性和风险。

## 9. 一手资料

- [DPO 原论文](https://arxiv.org/abs/2305.18290)
- [DPO 作者参考实现](https://github.com/eric-mitchell/direct-preference-optimization)
- [Hugging Face TRL DPOTrainer 文档](https://huggingface.co/docs/trl/en/dpo_trainer)
- [InstructGPT](https://openai.com/index/instruction-following/)

本实现的 tiny GRU、projection、40 steps、`beta=0.2`、fault 和谱系 schema 均为教学设计，不是上述来源规定的行业标准。
