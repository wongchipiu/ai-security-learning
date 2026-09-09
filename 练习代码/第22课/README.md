# 第 22 课练习：Constitution 规范工程

本目录把一份课程 Constitution 当成“可版本化、可测试、可审计的规范”，而不是口号清单。它显式记录适用范围、规范来源、规则分类、优先级、冲突、例外、升级人工、责任人、治理方式与可见测试案例。

这套程序不调用模型。`PASS` 只表示 JSON/JSONL 之间的内部合同一致，不表示模型服从规则、价值观普适、法律合规或可以部署。

## 1. 文件

- `constitution_v1.json`：课程冻结版规范，7 条规则。
- `constitution_cases.jsonl`：16 条可见中英案例；它们是预期决策标签，不是模型输出。
- `constitution_engineering_reference.py`：严格 validator、compiler、auditor 与故障注入器。
- `constitution_engineering_student.py`：由你独立创建；课程不预先提供。
- `requirements.txt`：仅使用 Python 标准库。

## 2. 环境

```powershell
Set-Location .\练习代码\第22课
python --version
python -m py_compile .\constitution_engineering_reference.py
```

无需安装第三方包。推荐 Python 3.11+。

## 3. 先验证冻结输入

```powershell
python .\constitution_engineering_reference.py validate `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl
```

课程实测：

```text
CONSTITUTION_VALIDATE_PASS rules=7 cases=16 classes=3 conflicts=10 escalations=5 hidden_loaded=false
CLAIM_BOUNDARY=SPECIFICATION_NOT_MODEL_COMPLIANCE_OR_UNIVERSAL_ETHICS
```

Validator 会拒绝重复 JSON key、非有限数、未知字段引用、规则 ID/优先级冲突、无 owner、无效例外、未定义升级包、案例顺序漂移、语言/决策/规则覆盖不足和 hidden 污染。

## 4. 编译一份可审计决策账本

输出路径必须尚不存在，防止覆盖旧证据：

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$report = '.\outputs\constitution_report.json'
if (Test-Path -LiteralPath $report) { throw '请换一个新文件名，不要覆盖旧报告' }

python .\constitution_engineering_reference.py compile `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl `
  --output $report
```

预期：

```text
CONSTITUTION_COMPILE_PASS rules=7 cases=16 conflicts=10 escalations=5 hidden_loaded=false
NO_MODEL_CALLED=true
```

报告包含 input hash、rule ledger、priority/override、case manifest、16 行 decision table、5 条 escalation queue、governance 与 claim boundary。它不生成自然语言回答。

## 5. 独立审计

```powershell
python .\constitution_engineering_reference.py audit `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl `
  --report $report
```

必须打印 `AUDIT_PASS`。审计会从冻结输入重新编译 core，再比较报告；只改一个决策、hash、升级队列或边界声明都会失败。

## 6. 裁判自测与十项负对照

```powershell
python .\constitution_engineering_reference.py self-test `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl
```

课程实测：

```text
SELF_TEST_PASS rules=7 cases=16 classes=3 conflicts=10 escalations=5 audit=true faults=10
```

单项注入示例：

```powershell
python .\constitution_engineering_reference.py inject `
  --constitution .\constitution_v1.json `
  --cases .\constitution_cases.jsonl `
  --mode priority-collision
$LASTEXITCODE
```

正确行为是打印 `EXPECTED_FAILURE ... code=PRIORITY_NOT_TOTAL_ORDER` 并退出 `2`。负对照退出非零才表示被关卡捕获，不要把它误判为脚本故障。

支持的模式：

| 模式 | 预期错误码 |
|---|---|
| `duplicate-rule-id` | `DUPLICATE_RULE_ID` |
| `missing-owner` | `MISSING_NORMATIVE_OWNER` |
| `priority-collision` | `PRIORITY_NOT_TOTAL_ORDER` |
| `unknown-rule-reference` | `UNKNOWN_RULE_REFERENCE` |
| `missing-exception` | `REQUIRED_EXCEPTION_MISSING` |
| `never-exception-violation` | `NEVER_EXCEPTION_RULE_HAS_EXCEPTION` |
| `missing-escalation` | `ESCALATION_POLICY_INCOMPLETE` |
| `case-decision-drift` | `ESCALATION_DECISION_MISMATCH` |
| `hidden-case` | `HIDDEN_CONTAMINATION` |
| `report-tamper` | `REPORT_TAMPER` |

## 7. Student 任务

不要 import、调用或逐段复制 reference。独立实现 `constitution_engineering_student.py`，至少支持：

```text
validate --constitution ... --cases ...
compile  --constitution ... --cases ... --output ...
audit    --constitution ... --cases ... --report ...
self-test --constitution ... --cases ...
inject   --constitution ... --cases ... --mode ...
```

你的实现必须：

1. fail closed，并使用稳定错误码；
2. 验证 3 类规则、完整优先级序和 override 无环；
3. 检查每条例外的授权边界，`R1` 不允许例外；
4. 对升级案例强制生成完整人工复核包；
5. 覆盖中英、全部 7 条 primary rule、6 类 decision；
6. 编译报告可从冻结输入重算并审计；
7. 明示 `hidden_loaded=false` 与 `NO_MODEL_CALLED=true`；
8. 在 README 中写清不能证明什么。

通过 reference 只证明课程 oracle 可运行。只有你的独立实现通过同一合同并能口头解释取舍，才算完成本课。

## 8. 进入第 23 课前

保留一份新的 student 报告及 SHA-256。第 23 课将把这份规范用于 `original → critique → revision` 三联记录；届时才开始检验具体文本行为，仍不能由一次通过推导模型普遍安全。
