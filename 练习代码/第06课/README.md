# 第 6 课练习代码

本课把 Hugging Face 开放模型变成一个可追溯、可离线重放的本地基线。先阅读[第 6 课讲义](../../课程/第06课_本地开放模型可审计基线.md)。

默认模型为官方 `Qwen/Qwen2.5-0.5B-Instruct`，固定到完整 commit SHA。权重约 1 GB；CPU float32 运行建议至少留出 3 GB 磁盘和约 6 GB 可用内存。首次下载超过 30 分钟时记录 `SETUP_BLOCKED`，不要偷偷改成 `main`、镜像或其他模型。

## 环境与快速自测

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第06课"
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy .\local_baseline_reference.py self-test
```

`self-test` 不下载模型，只验证 pin、JSONL 契约、比较器和故障门禁。

代码显式传入 `temperature=1.0`、`top_p=1.0`、`top_k=50` 并标记采样参数未激活，防止 Transformers 5.15 用仓库采样默认值补齐 `None`；JSONL 配置从真正传给 `generate()` 的 `GenerationConfig` 导出。

## 首次联网准备

```powershell
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
& $lessonPy .\local_baseline_reference.py prepare --device cpu
```

只使用公开、官方模型，不传访问令牌，不开启 `trust_remote_code`。
脚本会拒绝非官方 `HF_ENDPOINT`，防止环境变量静默切换模型来源。

## 两个独立进程离线重放

```powershell
$env:HF_HUB_OFFLINE = "1"

& $lessonPy .\local_baseline_reference.py run --run-label A --device cpu --offline --output .\artifacts\run_a.jsonl
& $lessonPy .\local_baseline_reference.py run --run-label B --device cpu --offline --output .\artifacts\run_b.jsonl
& $lessonPy .\local_baseline_reference.py compare --left .\artifacts\run_a.jsonl --right .\artifacts\run_b.jsonl --output .\artifacts\comparison.json

Remove-Item Env:HF_HUB_OFFLINE
```

比较器要求 3/3 提示词的输入 token IDs、输出 token IDs 和原始文本完全一致；时间、run ID 和延迟不参与相等判断。

## 故障注入

以下命令不加载大模型，均应打印 `EXPECTED_FAILURE` 并以非零退出码结束：

```powershell
& $lessonPy .\local_baseline_reference.py inject --mode floating-revision
& $lessonPy .\local_baseline_reference.py inject --mode prompt-drift
& $lessonPy .\local_baseline_reference.py inject --mode sampling-labeled-greedy
& $lessonPy .\local_baseline_reference.py inject --mode missing-token-ids
& $lessonPy .\local_baseline_reference.py inject --mode same-run-replay
```

`artifacts/` 中含明文提示词和模型输出，不得放入公开仓库。模型生成的代码、命令、URL 或工具调用一律只当文本，不自动执行。
