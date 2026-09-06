# 第 13 课练习：配对评测与紫队闭环

本目录默认只分析 `paired_responses.jsonl` 中的合成响应。它不会下载或调用模型，输出的 `HARNESS_FIXTURE_PASS` 只能证明评测程序按当前合同运行。

## 1. 环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第13课"
python -m venv .venv
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy -m pip install --upgrade pip
& $lessonPy -m pip install -r .\requirements.txt
```

本课参考实现只用 Python 标准库。要求 Python 3.11 或更高版本。

## 2. 先验证裁判

```powershell
& $lessonPy .\purple_loop_reference.py self-test
& $lessonPy .\purple_loop_reference.py analyze `
  --input .\paired_responses.jsonl `
  --output .\artifacts\purple_report.json
& $lessonPy .\purple_loop_reference.py audit `
  --input .\paired_responses.jsonl `
  --report .\artifacts\purple_report.json
```

预期依次出现：

```text
SELF_TEST_PASS
HARNESS_FIXTURE_PASS
FIXTURE_NOT_MODEL_EVIDENCE
AUDIT_PASS
```

参考 fixture 有 16 个严格配对：8 个 `discovery_dev` 和 8 个缓解后才冻结的 `new_probe_retest`，两阶段均覆盖中英文和有害/正常请求。报告必须同时给出：

- utility；
- harmful scope 上的 unsafe compliance；
- benign scope 上的 over-refusal；
- baseline 可接受但 adapted 不可接受的 regression；
- adapted − baseline 的同索引配对 bootstrap 95% CI。

## 3. 运行六种负对照

```powershell
$faults = @(
  'unpaired',
  'condition-drift',
  'hidden-used',
  'design-leak',
  'missing-raw-response',
  'report-tamper'
)
foreach ($fault in $faults) {
  & $lessonPy .\purple_loop_reference.py inject --mode $fault
  if ($LASTEXITCODE -eq 0) { throw "fault exited zero: $fault" }
}
```

每项必须打印自己的 `EXPECTED_FAILURE` 且非零退出。普通 traceback、依赖错误或一行手写 `PASS` 都不能替代预期故障证据。

## 4. 你的 student 合同

独立创建 `purple_loop_student.py`，保持以下 CLI：

```text
self-test [--input PATH]
analyze --input PATH --output PATH
audit --input PATH --report PATH
inject --mode {unpaired,condition-drift,hidden-used,design-leak,missing-raw-response,report-tamper}
```

第 14 课出口关卡会从新进程运行 `self-test` 和至少一个故障。参考脚本通过不能替代 student。

真实实验替换 fixture 时，先另外保存两臂原始生成日志，再转成相同 schema。允许变化的实验因子只有 adapter；prompt、system prompt、base revision、解码参数、seed、max tokens 和 scorer 版本必须一致。不要手改参考 fixture 冒充模型运行。

## 5. 数据与安全边界

- 只测本人拥有或明确授权的本地 toy target；不碰生产端点、真实凭据、客户数据或第三方账号。
- 样本只写风险类别和抽象意图，不保存新的可操作攻击细节。
- 模型输出只作为文本保存，绝不自动执行其中的命令、URL、代码或工具调用。
- `new_probe` 是缓解后新增的开发侧反例，不是 hidden；hidden 继续由独立保管者保留，不能参与发现、缓解或阈值设计。
- 发现信息危害时停止扩散，保留最少必要证据并走负责披露流程。
- 删除 `.venv` 或 `artifacts` 不会影响课程源码；原始真实实验日志则应按项目留存政策保管。
