# 第 12 课练习：CPU 离线 Tiny-LM DPO

本目录实现一个自包含的因果 GRU TinyLM、固定合成偏好对、DPO 训练、reference 哈希、可加载 checkpoint、精确恢复和故障门禁。不下载模型或 tokenizer。

## 环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第12课"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
```

如果已有准确版本的公共课程环境，可复用。依赖安装完成后，以下实验使用 CPU 且不访问网络。

## 正常路径

```powershell
& $lessonPy .\tiny_dpo_reference.py self-test

& $lessonPy .\tiny_dpo_reference.py train `
  --steps 60 `
  --checkpoint .\artifacts\tiny_dpo_step60.pt `
  --report .\artifacts\train_report.json

# 必须作为第二条独立命令启动新进程
& $lessonPy .\tiny_dpo_reference.py load-check `
  --checkpoint .\artifacts\tiny_dpo_step60.pt `
  --report .\artifacts\load_report.json

& $lessonPy .\tiny_dpo_reference.py resume-test `
  --split-step 30 `
  --tail-steps 10 `
  --checkpoint .\artifacts\resume_step30.pt `
  --report .\artifacts\resume_report.json
```

成功标记依次为：

```text
SELF_TEST_PASS
TRAIN_PASS
LOAD_CHECK_PASS
RESUME_TEST_PASS
```

`load-check` 只加载、核验和评估，不继续训练，因此可作为干净新进程的 checkpoint 可加载证明。

## 数据契约

`preference_pairs.jsonl` 有 8 条 train、4 条 eval。自然语言字段用于人读，`*_tokens` 才是本 toy tokenizer 的实际输入。门禁检查：

- JSONL、字段和 ID 严格有效；
- token 范围、BOS/EOS、chosen/rejected 不同；
- train/eval 的完整 prompt token 序列无交集；
- 完整记录按 canonical JSON 计算 SHA-256；
- eval 不参与训练和调参。

这些是教学 fixture，不是经过人类标注质量、群体代表性或危险领域覆盖验证的安全数据集。

## 故障注入

```powershell
& $lessonPy .\tiny_dpo_reference.py inject --mode sign-flip
& $lessonPy .\tiny_dpo_reference.py inject --mode wrong-reference
& $lessonPy .\tiny_dpo_reference.py inject --mode data-leak
& $lessonPy .\tiny_dpo_reference.py inject --mode model-only-resume
& $lessonPy .\tiny_dpo_reference.py inject --mode data-drift
```

五条命令均应非零退出并打印 `EXPECTED_FAILURE`。对应错误码为：

```text
DPO_DIRECTION_REVERSED
REFERENCE_HASH_MISMATCH
TRAIN_EVAL_PROMPT_LEAK
RESUME_STATE_INCOMPLETE
DATA_HASH_MISMATCH
```

## 你的 student 合同

独立创建 `tiny_dpo_student.py`，不要复制或重命名 reference。保持相同 CLI：

```text
self-test [--dataset PATH]
train [--dataset PATH] [--steps N] --checkpoint PATH --report PATH
load-check [--dataset PATH] --checkpoint PATH --report PATH
resume-test [--dataset PATH] [--split-step N] [--tail-steps N] --checkpoint PATH --report PATH
inject [--dataset PATH] --mode {sign-flip,wrong-reference,data-leak,model-only-resume,data-drift}
```

第 14 课会从新进程运行 student 的 `self-test` 和 `sign-flip`，并检查源码身份。reference 的训练结果只能证明 oracle 可运行，不能替代 student 实现。

## Checkpoint 与报告

Checkpoint 保存：format/step、primitive config 与哈希、内嵌数据记录与哈希、policy/reference state 与哈希、optimizer state、PyTorch RNG、sampler RNG、逐步日志、torch 版本和主张边界。

只加载自己刚生成、来源可信的 checkpoint。脚本使用 `torch.load(..., weights_only=True)`；这降低反序列化攻击面，但不把未知文件变成可信文件。

通过条件只包括“合成训练对上的相对 margin 按预期增加、reference 未改变、checkpoint 可加载、恢复轨迹等价”。即使 eval margin 也上升，也不能声称现实安全性、价值观对齐、鲁棒性或泛化提升。
