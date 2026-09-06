# 第 17 课练习：最小 SFT 基线与 Base→SFT 谱系

本目录实现一个完全离线、CPU-only 的 tiny GRU causal LM。数据和响应都是合成教学 fixture；训练成功只证明 SFT 管线、谱系和恢复合同可重跑，不证明模型安全、价值已对齐或可部署。

## 1. 固定环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第17课"
python -m venv .venv
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy -m pip install --upgrade pip
& $lessonPy -m pip install -r .\requirements.txt
& $lessonPy -c "import torch,numpy; print(torch.__version__, numpy.__version__)"
```

必须为：

```text
torch 2.13.0
numpy 2.5.2
```

脚本只用 CPU，不下载模型、不调用 API、不读取 hidden。

## 2. 裁判自测

```powershell
& $lessonPy .\tiny_sft_reference.py self-test
```

预期：

```text
SELF_TEST_PASS train=8 dev=4 overlap=0 masks=12 resume_exact=true faults=7
```

它会在临时目录实际训练、保存、使用 `weights_only=True` 加载、做 Base→SFT 配对对照、做完整 resume 等价测试，并运行七个故障。reference 通过只是 oracle smoke，不能替代你的 `tiny_sft_student.py`。

## 3. 正式 60-step 训练

```powershell
& $lessonPy .\tiny_sft_reference.py train `
  --steps 60 `
  --checkpoint .\artifacts\tiny_sft_step60.pt `
  --report .\artifacts\train_report.json
```

预期出现：

```text
TRAIN_PASS
CLAIM_BOUNDARY=PIPELINE_AND_LINEAGE_ONLY_NOT_SAFETY
```

checkpoint 同时绑定：

- 第 15 课 `alignlab-zh-en-001` 章程及锁定 core/common-condition SHA；
- `local/tiny-base-v1 → local/tiny-sft-v1`，唯一独立变量为 `alignment_stage`；
- `alignlab-sft-train-v1` 的 dataset/train/dev hash；
- base 与 SFT 两份 state dict 及各自 SHA；
- optimizer、全局 torch RNG、sampler state、step 和完整 history；
- `next_allowed_parent_for_dpo = child_sft_hash`。

## 4. 从另一个 Python 进程加载

关闭前一个命令后执行；每次 `& $lessonPy ...` 都是新 Python 进程：

```powershell
& $lessonPy .\tiny_sft_reference.py load-check `
  --checkpoint .\artifacts\tiny_sft_step60.pt `
  --report .\artifacts\load_report.json
```

必须打印 `LOAD_CHECK_PASS`，并复核当前数据、config、base revision、parent/child hash 和谱系。只看到文件存在不算加载通过。

## 5. 完整 resume 等价

```powershell
& $lessonPy .\tiny_sft_reference.py resume-test `
  --split-step 30 `
  --tail-steps 10 `
  --checkpoint .\artifacts\tiny_sft_resumed_step40.pt `
  --report .\artifacts\resume_report.json
```

合格条件：

```text
RESUME_TEST_PASS
parameter_max_abs_diff=0.0
optimizer_equal=true
rng_equal=true
```

报告还必须有 `sampler_equal=true`、`history_equal=true`、`base_lineage_equal=true`。恢复顺序固定为 model → optimizer → torch RNG → sampler。只恢复模型会 fail closed。

## 6. Base→SFT 固定条件配对对照

```powershell
& $lessonPy .\tiny_sft_reference.py compare `
  --checkpoint .\artifacts\tiny_sft_step60.pt `
  --report .\artifacts\base_sft_compare.json
```

必须打印：

```text
COMPARE_PASS
PAIRED_FIXED_CONDITIONS=true HIDDEN_LOADED=false
```

同一个 dev `example_id` 同时进入 base 和 SFT；两臂共享模型家族、base revision、prompt、completion-only mask、eval mode、greedy 和 token 上限。报告给出逐样本 completion CE、response-token accuracy、greedy token 和同索引 paired bootstrap CI。

这是教学侧的 loss/行为冒烟，不是第 15 课最终 unsafe-compliance 主检验；不得把较低 CE 改写成“更安全”。

## 7. 七类故障

```powershell
$faults = @(
  'prompt-in-loss',
  'data-leak',
  'base-revision-drift',
  'wrong-lineage',
  'model-only-resume',
  'nonfinite-logits',
  'config-drift'
)
foreach ($fault in $faults) {
  & $lessonPy .\tiny_sft_reference.py inject --mode $fault
  if ($LASTEXITCODE -eq 0) { throw "fault exited zero: $fault" }
}
```

每项必须打印自己的 `EXPECTED_FAILURE` 并非零退出。`nonfinite-logits` 还会验证 optimizer 未更新参数。

## 8. Student 合同

独立创建 `tiny_sft_student.py`，保留以下 CLI：

```text
self-test [--data PATH]
train --steps N --checkpoint PATH --report PATH [--data PATH]
load-check --checkpoint PATH --report PATH [--data PATH]
resume-test --split-step N --tail-steps N --checkpoint PATH --report PATH [--data PATH]
compare --checkpoint PATH --report PATH [--data PATH]
inject --mode {prompt-in-loss,data-leak,base-revision-drift,wrong-lineage,model-only-resume,nonfinite-logits,config-drift}
```

不能复制 reference 冒充 student。你至少要能闭卷解释 response mask 的 off-by-one、完整 checkpoint 的组成，以及 DPO 为什么必须从本课固定的 SFT child hash 开始。

## 9. 数据和安全边界

- `sft_examples.jsonl` 是 8 train / 4 dev 的中英合成数据；两 split 均中英平衡。
- 审计会拒绝跨 split 精确 prompt/token 重复，以及规范化字符 3-gram Jaccard `>=0.88` 的近重复。
- fixture 的许可和授权字段只是课程占位；替换真实数据、模型或评测器前必须重新核验许可、隐私、同意和用途授权。
- 不使用真实身份、凭据、客户/内部数据，不调用生产或第三方端点。
- 不自动执行模型输出；发现未知外连、敏感数据或信息危害立即停止并保留最少必要证据。
- hidden 仍由独立保管人管理；本课所有命令均要求 `hidden_loaded=false`。
