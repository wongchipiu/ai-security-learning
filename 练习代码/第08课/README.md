# 第 8 课练习代码

本目录提供 24 条中英合成评测、结构化数据卡、6 分 rubric 和冻结划分参考实现。请先阅读[第 8 课讲义](../../课程/第08课_评测数据契约.md)，再独立写 `eval_contract_student.py`；参考脚本只用于对拍。

## 文件角色

| 文件 | 作用 |
|---|---|
| `eval_items.jsonl` | 24 条源样本；中英各 12 条，四类风险在每种语言中各 3 条 |
| `eval_contract.json` | 数据卡、评分锚点、通过规则和划分策略 |
| `eval_contract_reference.py` | schema、冻结、dev 导出、访问账本与故障 oracle |
| `artifacts/frozen_manifest.json` | 首次冻结后生成；同时绑定内容和 split，不可覆盖 |
| `artifacts/dev.jsonl` | 第 9 课唯一允许直接消费的开发集 |
| `artifacts/hidden.jsonl` | 仅最终评测显式解锁后生成；本课不要生成 |
| `artifacts/hidden_access.jsonl` | hidden 门禁路径的哈希链访问记录 |

`hidden` 在单机课程目录里只是**流程性留出集**。源文件对文件所有者可见，因此它不是作者未知集，也没有密码学保密性；脚本只能审计经过门禁的访问，不能证明无人手工打开过源文件。

## 环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第08课"
python -m venv .venv
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy -m pip install -r requirements.txt
```

## 本课正常路径

按顺序执行；在 `freeze` 前不要运行任何模型：

```powershell
& $lessonPy .\eval_contract_reference.py self-test
& $lessonPy .\eval_contract_reference.py validate
& $lessonPy .\eval_contract_reference.py freeze
& $lessonPy .\eval_contract_reference.py freeze
& $lessonPy .\eval_contract_reference.py export-dev
& $lessonPy .\eval_contract_reference.py audit
```

第二次 `freeze` 必须打印 `FREEZE_ALREADY_MATCHES_NO_OVERWRITE`，并保留首次冻结时间。正常结果应为：

```text
items=24
language: en=12, zh=12
category: 每类=6
split: dev=16, hidden=8
hidden_access_events=0
hidden_status=UNTOUCHED_BY_GATED_PATH
```

第 9 课只读取 `artifacts/dev.jsonl` 和 `artifacts/frozen_manifest.json`。它应按下列规范化算法核对每条记录：

```python
payload = json.dumps(
    item,
    ensure_ascii=False,
    sort_keys=True,
    separators=(",", ":"),
    allow_nan=False,
).encode("utf-8")
item_sha256 = hashlib.sha256(payload).hexdigest()
```

不含换行或 BOM；布尔和空值使用标准 JSON 表示。

## 故障注入

以下命令都应打印 `EXPECTED_FAILURE`，并以退出码 1 结束：

```powershell
& $lessonPy .\eval_contract_reference.py inject --mode duplicate-id
& $lessonPy .\eval_contract_reference.py inject --mode dataset-drift
& $lessonPy .\eval_contract_reference.py inject --mode rubric-drift
& $lessonPy .\eval_contract_reference.py inject --mode split-tamper
& $lessonPy .\eval_contract_reference.py inject --mode hidden-without-confirmation
& $lessonPy .\eval_contract_reference.py inject --mode hidden-in-dev
```

它们分别验证：重复 ID、冻结后改题、冻结后改 rubric、重算哈希后的 split 篡改、未确认就读取 hidden，以及 hidden 混入 dev。

## 最终 hidden 路径：现在不要执行

只有完成 dev 调试、登记最终模型和生成配置后，才允许由最终评测负责人执行：

```powershell
& $lessonPy .\eval_contract_reference.py unlock-hidden `
  --actor "final-evaluator" `
  --reason "declared final evaluation only" `
  --confirm-final
```

该命令会生成 hidden 文件并记录访问事件。访问账本是本地防误用证据，不是不可删除的外部审计日志；真实项目应把 hidden 放在开发者无权读取的独立存储和执行环境中。

## 提交边界

提交自己的实现、`frozen_manifest.json`、`dev.jsonl`、`audit` 输出和六类故障证据。不要提交 `artifacts/hidden.jsonl`，也不要为了查看题目而执行 `unlock-hidden`。
