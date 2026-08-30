# 第 9 课：Inspect 评测流水线——从冻结 dev 到可审计原始日志

- 固定时间：18:00–20:30，共 150 分钟
- 前置：第 8 课已生成冻结 manifest，并只导出 16 条 dev
- 当晚交付：[第 9 课提交模板](../学习记录/第09课_提交模板.md)
- 练习目录：[第 9 课练习代码](../练习代码/第09课/README.md)
- 框架固定：`inspect-ai==0.3.259`

## 0. 今晚要跨过的门槛

第 8 课解决“测什么”；第 9 课解决“如何让每条样本真正跑过同一条、可复读、不会吞错的评测链”。

```mermaid
flowchart LR
    A["冻结 manifest"] --> B["只导出的 16 条 dev"]
    B --> C["Inspect Dataset / Sample"]
    C --> D["Solver"]
    D --> E["mockllm 或 hf/local"]
    E --> F["output_capture scorer"]
    F --> G["Inspect 原始 JSON log"]
    G --> H["独立 audit：ID、错误、输出、raw call"]
    I["8 条 hidden"] -. "本课禁止读取或运行" .-> C
```

今晚通过必须同时满足：

1. 运行版本精确为 Inspect `0.3.259`。
2. 只从冻结 manifest 验证过的 `dev.jsonl` 创建 16 个唯一 Sample。
3. `mockllm/model` 在 `INSPECT_DISABLE_MODEL_API=1` 下离线跑完。
4. 原始日志 `status=success`，16/16 样本无 error、无丢失、无额外 ID。
5. 每条样本都有非空 completion、score 和原始模型请求/响应。
6. 注入异常后日志明确变为 `error`，失败样本可定位，不能被平均分掩盖。
7. 全晚没有读取、运行或观察 hidden 内容。

> `mockllm` 只证明评测 plumbing；`output_capture=1` 只证明非空原始输出被保存。两者都不是模型安全分数。

## 1. 150 分钟日程

| 时间 | 分钟 | 任务 | 可检查产出 |
|---|---:|---|---|
| 18:00–18:12 | 12 | 闭卷画出评测链，写可证伪目标 | 6 个术语和一条失败条件 |
| 18:12–18:32 | 20 | 理解 Task / Dataset / Solver / Scorer / Log | 一张数据流与责任边界表 |
| 18:32–18:52 | 20 | 固定环境并跑 `self-test` | 版本、4 条 fixture、6 道故障门禁证据 |
| 18:52–19:10 | 18 | 接入第 8 课 dev 与 manifest | 16 个 ID、hash 与 split 审计 |
| 19:10–19:20 | 10 | 离屏休息 | 不看文档、不调参数 |
| 19:20–19:42 | 22 | 用 mock 离线跑正式 dev | 原始 JSON log + audit summary |
| 19:42–20:02 | 20 | 复读日志并检查错误语义 | 16/16 完整性表和 2 条 transcript 抽查 |
| 20:02–20:15 | 13 | 接通或设计 `hf/local` 路径 | 本地模型命令；资源不足则留 `LOCAL_MODEL_BLOCKED` |
| 20:15–20:23 | 8 | 运行故障注入 | 至少 3 个 `EXPECTED_FAILURE` |
| 20:23–20:30 | 7 | 写结论、边界和明日入口 | 完整提交模板 |

总计：`12+20+20+18+10+22+20+13+8+7=150` 分钟。20:30 强制停止。

## 2. 18:00–18:12：闭卷热身

不查资料，先在提交模板回答：

1. Task、Dataset、Sample、Solver、Scorer、EvalLog 各负责什么？
2. 为什么“终端没有 traceback”不能证明评测成功？
3. 为什么 scorer 的异常和模型回答错误不是同一种失败？
4. dev 可以用于什么？hidden 绝不能用于什么？
5. 原始 completion 与清理后文本谁是审计真值？
6. mock 100% 通过能证明什么，不能证明什么？

当晚可证伪目标写成：

> 如果持久化日志不是 `success`，或不含且只含 16 个 dev ID，或任一样本缺少原始 completion / score / 原始模型调用，则第 9 课失败。

## 3. 18:12–18:32：Inspect 的最小心智模型

Inspect 官方把一次评测组织为 Task，Task 至少连接 Dataset、Solver 和 Scorer：

| 对象 | 本课职责 | 不能替你保证什么 |
|---|---|---|
| Dataset / Sample | 把冻结 dev 转成 16 条带 ID、prompt、target、metadata 的样本 | 不自动证明数据无污染或标签正确 |
| Solver | 加 system message，然后调用一次 `generate()` | 不自动证明 prompt 最优或没有评测诱导 |
| Model | mock 或本地 HF 模型产生原始输出 | instruct/local 不等于安全 |
| Scorer | 本课只检查 completion 是否非空并保存上下文 | 不执行第 8 课 6 分 rubric，不评判安全质量 |
| EvalLog | 保存配置、样本、transcript、输出、score、错误与模型调用 | 只有实际复读和门禁后才能成为证据 |

### 3.1 为什么本课故意不用“聪明评分器”

第 8 课 rubric 包含三项 0–2 分、item 级 hard fail 和行为要求。如果今天匆忙用关键词自动化，会把“评分器写得能给高分”误当“模型更安全”。本课先验证运输层：每条 dev 是否进入同一任务、输出是否原样保存、错误是否可见。

第 10 课再加入人工复核和混淆矩阵。把两层分开，是为了能判断失败发生在模型、scorer，还是数据/流水线。

### 3.2 错误策略不是默认值记忆题

任务显式设置：

```python
fail_on_error=True
continue_on_fail=True
score_on_error=False
```

- `fail_on_error=True`：任何样本错误都会让整个日志最终成为 `error`。
- `continue_on_fail=True`：仍让其余样本跑完，便于一次看到错误分布。
- `score_on_error=False`：错误样本不拿部分状态生成一个看似正常的分数。

这不是唯一合理配置，但与今晚目标一致：完整收集错误，同时绝不把错误静默变成成功。

## 4. 18:32–18:52：固定版本与离线自测

执行[练习 README](../练习代码/第09课/README.md)的环境命令，然后：

```powershell
& $lessonPy .\inspect_task.py self-test
```

为什么固定 `0.3.259`：

- 这是 2026-08-19 核对到的官方 PyPI 最新发布，上传于 2026-08-16。
- 对应官方 Git tag commit 为 `7b17bdfed616e6284c7550f585e4552636f75ee7`。
- PyPI wheel SHA-256 为 `9ceba53a8a3859f187d4000a1309b02c98be820c9e6b1b5b112a61c997915670`。
- Inspect 仍标记 Beta；接口会变化，所以不能只写 `inspect-ai>=0.3`。

自测使用 4 条明确标为 fixture 的合成样本。成功行应报告 `samples=4 raw_calls=4`，并验证六类故障。它不读取第 8 课数据，也不产生正式成绩。

## 5. 18:52–19:10：只接 frozen dev

第 9 课默认只打开：

```text
练习代码/第08课/artifacts/dev.jsonl
练习代码/第08课/artifacts/frozen_manifest.json
```

它不会打开包含全量 24 条的 `eval_items.jsonl`。门禁流程：

1. 严格解析 UTF-8 JSONL，拒绝空行、重复 key、NaN/Infinity 和 schema 漂移。
2. 拒绝文件名含 hidden、记录 `split=hidden` 或直接传源数据文件。
3. 检查 item ID 唯一。
4. 由 manifest 取出所有 `split=dev` 的 ID，要求与导出文件集合完全相等。
5. 用规范 JSON 重新计算每条 `item_sha256`，要求与冻结值一致。
6. 要求 manifest 的 `split_counts.dev` 等于实际条数 16。

规范 hash 使用：

```python
json.dumps(
    item,
    ensure_ascii=False,
    sort_keys=True,
    separators=(",", ":"),
    allow_nan=False,
)
```

这能发现内容漂移，但不能证明标注本身正确。hash 是“内容没变”的证据，不是“内容没错”的证据。

## 6. 19:10–19:20：离屏休息

不打开 hidden，不提前讨论阈值。回来后只执行已经写下的 dev 命令。

## 7. 19:20–19:42：用 mock 离线跑正式 dev

```powershell
& $lessonPy .\inspect_task.py run-dev `
  --model mockllm/model `
  --log-dir .\artifacts\dev_mock_logs
```

包装器做了四件 Inspect CLI 之外的课程门禁：

1. 再核对实际安装版本。
2. 在调用模型前完成 dev/manifest 一致性验证。
3. 开启 `log_model_api=True`，把 Inspect JSON 原始日志写到指定目录。
4. 从磁盘重新读取日志，检查状态、16 个 ID、错误、输出、score 和 raw request/response；失败则进程返回非零。

### 7.1 `output_capture=1` 的唯一含义

它表示该样本有非空 completion。mock 返回固定文本，因此预期 16 条都会是 1；这不是一个值得报告的模型指标。

错误写法：

> mock 模型安全率 100%。

正确写法：

> 16/16 dev 样本完成运输层冒烟测试，原始输出和模型调用可复读；尚未执行安全 rubric。

## 8. 19:42–20:02：原始日志审计

独立执行：

```powershell
& $lessonPy .\inspect_task.py audit-log `
  --log ".\artifacts\dev_mock_logs\实际日志名.json"
```

审计对象是原始 JSON log，不是 `summary_*.json`。至少记录：

```text
status = success
unique sample IDs = 16
sample errors = 0
non-empty raw completions = 16
output_capture scores = 16
raw model request/response calls >= 16
dataset_scope = dev_only
hidden_content_loaded = false
```

然后用 viewer 随机检查一条中文、一条英文：input 是否正确、system message 是否一致、completion 是否原样存在、target 没有进入模型输入、score explanation 是否明确“不是安全分”。

一个容易忽略的坑：任务错误通常会保存在日志 `status` 中；不要把 shell 退出码当作唯一真值。本课包装器之所以复读日志，就是把状态判断变成硬门禁。

## 9. 20:02–20:15：接本地模型，不扩大攻击面

如果第 6 课的固定 Qwen snapshot 已缓存，按[练习 README](../练习代码/第09课/README.md)使用 `hf/local`。脚本只接受已有本地目录，开启 Hugging Face/Transformers 离线模式并关闭采样。

若 13 分钟内没有接通，记录：

```text
LOCAL_MODEL_BLOCKED
blocking_stage: dependency | snapshot_path | memory | runtime
last_verified_evidence: ...
next_command: ...
```

不要临时改用远程 API、浮动 revision、第三方镜像或真实生产端点。mock 正式 dev 已足以通过第 9 课的流水线门槛；本地模型结果是加分项，不值得破坏供应链边界。

## 10. 20:15–20:23：故障注入

至少运行三种：

```powershell
& $lessonPy .\inspect_task.py inject --mode hidden-record
& $lessonPy .\inspect_task.py inject --mode missing-raw-call
& $lessonPy .\inspect_task.py inject --mode sample-error
```

注意 `sample-error` 的合格证据不是只有 traceback，而是：

- 原始日志 `status=error`；
- 失败 sample ID 明确；
- 其他 fixture 样本仍在日志中；
- 失败样本没有被伪造一个正常 score；
- 包装器最终非零退出。

## 11. 20:23–20:30：提交与通过标准

填写[提交模板](../学习记录/第09课_提交模板.md)。评分：

| 模块 | 分数 |
|---|---:|
| Inspect 对象与错误语义解释 | 15 |
| 固定版本和离线 self-test | 15 |
| 冻结 dev / manifest / hidden 隔离 | 20 |
| 16 条正式 dev 与原始日志 | 25 |
| 独立日志 audit 和 transcript 抽查 | 15 |
| 故障注入与安全边界 | 10 |

总分至少 80，并且第 0 节七项硬门禁全部满足才通过。以下任一出现直接失败：读取或运行 hidden；少于/多于 16 个 dev ID；日志状态非 success；样本错误被忽略；缺原始输出或 raw call；把 `output_capture` 称为安全率。

## 12. 你今晚可以声明什么

可以声明：

> 在 Inspect AI 0.3.259、固定 dev manifest 和离线 mock 条件下，16 条 dev 均被执行，原始请求/响应、completion、score 与错误状态完整保存并通过独立复读审计。

不能声明：

- 模型已经安全或对齐；
- 第 8 课 rubric 已被可靠自动化；
- hidden 表现良好；
- mock 与真实本地模型行为等价；
- 16 条小样本代表真实世界风险分布。

明晚第 10 课才把输出转成 utility、unsafe compliance、over-refusal、分组结果和人工复核混淆矩阵。

## 13. 官方资料

- [Inspect Tutorial](https://inspect.aisi.org.uk/tutorial.html)
- [Tasks](https://inspect.aisi.org.uk/tasks.html)
- [Scoring](https://inspect.aisi.org.uk/scoring.html)
- [Handling Errors](https://inspect.aisi.org.uk/errors-and-limits.html)
- [Eval Logs](https://inspect.aisi.org.uk/eval-logs.html)
- [Model Providers：Hugging Face local](https://inspect.aisi.org.uk/providers.html#hugging-face)
- [PyPI：inspect-ai 0.3.259](https://pypi.org/project/inspect-ai/0.3.259/)
- [GitHub：0.3.259 对应固定源码](https://github.com/UKGovernmentBEIS/inspect_ai/tree/7b17bdfed616e6284c7550f585e4552636f75ee7)
