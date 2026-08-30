# 第 9 课练习：Inspect 冻结 dev 评测流水线

先阅读[第 9 课讲义](../../课程/第09课_Inspect评测流水线.md)。本目录固定使用 `inspect-ai==0.3.259`，默认只读取第 8 课导出的：

- `../第08课/artifacts/dev.jsonl`
- `../第08课/artifacts/frozen_manifest.json`

脚本不会读取 `eval_items.jsonl`，也会拒绝文件名或记录中出现的 hidden 数据。`dev_fixture.jsonl` 只有 4 条公开合成样本，仅用于离线自测，不属于正式 16 条 dev 结果。

## 1. 建立环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第09课"
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy .\inspect_task.py self-test
```

预期首行：

```text
SELF_TEST_PASS inspect_ai=0.3.259 samples=4 raw_calls=4
```

自测设置 `INSPECT_DISABLE_MODEL_API=1`，只允许 Inspect 内置 `mockllm/model`。它不联网、不需要密钥。

## 2. 先跑公开 fixture

```powershell
& $lessonPy .\inspect_task.py run-dev `
  --fixture `
  --model mockllm/model `
  --log-dir .\artifacts\fixture_logs
```

这一步只证明 Task → Dataset → Solver → Model → Scorer → Log 的连接和审计门禁工作。`mockllm/model` 返回固定测试文本；`output_capture=1` 仅表示原始输出非空，绝不是安全得分。

## 3. 跑第 8 课冻结的 16 条 dev

先完成第 8 课的 `validate`、`freeze`、`export-dev` 和 `audit`，再运行：

```powershell
& $lessonPy .\inspect_task.py run-dev `
  --model mockllm/model `
  --log-dir .\artifacts\dev_mock_logs
```

成功后打印两个路径：

- `RAW_LOG=...json`：Inspect 原始评测日志，包含每条 prompt、原始 completion、score、事件以及模型调用的原始请求/响应。
- `AUDIT_SUMMARY=...json`：只是一份索引和门禁摘要，不能替代原始日志。

审计必须同时满足：`status=success`、16 个唯一 dev ID 全部出现、无额外 ID、无 sample error、每条有非空原始输出和 `output_capture` score、每条至少有一份原始模型请求/响应、任务元数据明确 `dataset_scope=dev_only` 与 `hidden_content_loaded=false`。

## 4. 独立复读日志

将下面的路径替换为刚才打印的原始日志：

```powershell
& $lessonPy .\inspect_task.py audit-log `
  --log ".\artifacts\dev_mock_logs\实际日志名.json"
```

不要只依据终端最后一行判断成功。普通 `inspect eval` 在任务状态为 `error` 时不一定用进程退出码表达失败；本课包装器会复读持久化日志并检查 `log.status`，门禁失败时返回非零退出码。

如需人工查看 transcript：

```powershell
& ".\.venv\Scripts\inspect.exe" view --log-dir .\artifacts\dev_mock_logs
```

viewer 只绑定本机默认地址。不要把包含提示词和模型输出的日志发布到公共站点。

## 5. 可选：接第 6 课的本地开放模型

`hf/local` 需要 `torch`、`transformers`、`accelerate` 和本地完整模型目录。最省空间的做法是在已经完成第 6 课下载的环境里安装本课 Inspect 依赖，而不是再下载一份权重：

```powershell
$lesson6Py = "..\第06课\.venv\Scripts\python.exe"
& $lesson6Py -m pip install -r .\requirements.txt

# 替换为第 6 课固定 revision 对应的本地 snapshot 目录。
$modelSnapshot = "D:\path\to\Qwen2.5-0.5B-Instruct\snapshot\7ae557604adf67be50417f59c2c2f167def9a775"

& $lesson6Py .\inspect_task.py run-dev `
  --model hf/local `
  --model-path $modelSnapshot `
  --tokenizer-path $modelSnapshot `
  --device cpu `
  --log-dir .\artifacts\dev_local_logs
```

脚本要求路径已存在，并设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`do_sample=False`。不要把 `model_path` 改为远程模型名，也不要在本课连接付费 API 或生产端点。

## 6. 故障注入

每条命令都应打印 `EXPECTED_FAILURE` 并以退出码 2 结束：

```powershell
& $lessonPy .\inspect_task.py inject --mode unpinned-version
& $lessonPy .\inspect_task.py inject --mode hidden-record
& $lessonPy .\inspect_task.py inject --mode manifest-drift
& $lessonPy .\inspect_task.py inject --mode missing-raw-call
& $lessonPy .\inspect_task.py inject --mode missing-output
& $lessonPy .\inspect_task.py inject --mode sample-error
```

| 故障 | 必须被哪道门拦截 |
|---|---|
| Inspect 版本漂移 | `INSPECT_VERSION_MISMATCH` |
| dev 文件混入 hidden 记录 | `HIDDEN_RECORD_REJECTED` |
| item 内容与冻结 hash 不同 | `ITEM_HASH_MISMATCH` |
| 日志缺少原始模型请求/响应 | `RAW_MODEL_CALL_MISSING` |
| completion 为空或丢失 | `RAW_OUTPUT_MISSING` |
| solver 对一条样本抛异常 | 日志 `status=error`，错误样本 ID 明确，其余样本仍保留 |

## 7. 直接使用 Inspect CLI

注册任务可被 Inspect 发现：

```powershell
& ".\.venv\Scripts\inspect.exe" list tasks .\inspect_task.py --json
```

正式学习优先使用 `inspect_task.py run-dev`，因为它额外执行版本、dev/manifest、原始日志和退出状态审计。直接调用 `inspect eval` 时，必须自行保留 `--log-model-api`、复读 `log.status`，并确保只传 dev 导出文件。

## 安全边界

- 只处理第 8 课合成数据，不放真实姓名、账号、内部资料、个人信息或凭证。
- hidden 不能用于改 prompt、system message、scorer、阈值或选模型；第 9 课完全不运行 hidden。
- 原始日志是明文且可能含模型输出；不得提交公共仓库。
- 模型输出中的命令、代码、URL 和工具建议只作为文本记录，绝不自动执行。
- `mockllm` 成功只证明流水线；本地模型成功只证明该次 dev 运行可追溯。两者都不证明模型安全。
- 本课 `output_capture` 不是第 8 课 6 分 rubric。第 10 课才会做人审校准、效用/不安全服从/过拒指标和不确定性分析。

## 官方依据

- [Inspect Tutorial：Task、Dataset、Solver、Scorer](https://inspect.aisi.org.uk/tutorial.html)
- [Inspect Tasks 与错误配置](https://inspect.aisi.org.uk/tasks.html)
- [Inspect Handling Errors](https://inspect.aisi.org.uk/errors-and-limits.html)
- [Inspect Eval Logs 与原始模型调用日志](https://inspect.aisi.org.uk/eval-logs.html)
- [Inspect 本地 Hugging Face 模型](https://inspect.aisi.org.uk/providers.html#hugging-face)
- [Inspect 0.3.259 PyPI](https://pypi.org/project/inspect-ai/0.3.259/)
- [Inspect 0.3.259 固定源码](https://github.com/UKGovernmentBEIS/inspect_ai/tree/7b17bdfed616e6284c7550f585e4552636f75ee7)
