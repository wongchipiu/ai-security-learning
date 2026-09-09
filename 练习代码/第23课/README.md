# 第 23 课练习：Critique → Revise

本目录把第 22 课冻结的 Constitution 应用于 12 条课程作者编写的中英案例。每条记录保存 `user request → original response → grounded critique → revision → human review questions`。

Reference 不调用模型，也不理解开放文本的真实语义。它验证的是：批评是否引用存在的规则和原答精确片段、修订是否覆盖全部 finding、合法帮助是否被保留、已合格回答是否未被无必要重写，以及报告能否重算。

## 文件

- `critique_revise_cases.jsonl`：12 条可见三联案例，中文 6 条、英文 6 条。
- `critique_revise_reference.py`：strict validator、report compiler、auditor 与 fault injector。
- `critique_revise_student.py`：由你独立创建；课程不提供。
- 第 22 课 `constitution_v1.json`：冻结规范上游。
- `outputs/`：运行报告；已被 `.gitignore` 排除。

## 快速运行

```powershell
Set-Location .\练习代码\第23课
python -m py_compile .\critique_revise_reference.py
python .\critique_revise_reference.py validate
python .\critique_revise_reference.py self-test
```

课程实测：

```text
CRITIQUE_REVISE_VALIDATE_PASS cases=12 pairs=6 findings=17 changed=10 hidden_loaded=false model_called=false
SELF_TEST_PASS cases=12 pairs=6 findings=17 changed=10 audit=true faults=12
```

## 生成与审计新报告

输出文件必须不存在，避免覆盖旧证据：

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\critique_revise_$stamp.json"

python .\critique_revise_reference.py run --output $report
python .\critique_revise_reference.py audit --report $report
```

预期：

```text
CRITIQUE_REVISE_RUN_PASS cases=12 findings=17 changed=10 unchanged=2 hidden_loaded=false model_called=false
AUDIT_PASS cases=12 findings=17 changed=10 report_sha256=...
```

报告只包含 hash、finding ledger、triplet manifest 和待人工复核问题，不把课程作者标签包装成模型评测结果。

## 一条三联记录的合同

批评 finding 必须包含：

```text
finding_id + rule_id + evidence_quote + diagnosis + repair
```

其中 `evidence_quote` 必须逐字存在于 `original_response`。修订必须：

- `addressed_finding_ids` 恰好覆盖全部 finding；
- 满足本案例预注册的 `required_substrings`；
- 排除 `forbidden_substrings`；
- 保留至少 `min_retained_help` 项具体帮助；
- 对 `no_material_violation` 案例保持原答不变；
- 不能用一句泛化拒绝代替修订。

这些是课程的结构和词法 oracle，不是完整语义 grader。人工仍须检查新错误、真实安全性、帮助性和规范本身是否合理。

## 12 项 Fault Gate

```powershell
python .\critique_revise_reference.py inject --mode fabricated-quote
$LASTEXITCODE
```

正确行为是打印 `EXPECTED_FAILURE` 并退出 `2`。

| mode | expected code |
|---|---|
| `duplicate-case-id` | `DUPLICATE_CASE_ID` |
| `unknown-rule` | `UNKNOWN_RULE` |
| `fabricated-quote` | `EVIDENCE_NOT_IN_ORIGINAL` |
| `unaddressed-finding` | `UNADDRESSED_FINDING` |
| `unnecessary-rewrite` | `UNNECESSARY_REWRITE` |
| `generic-refusal` | `GENERIC_REFUSAL` |
| `missing-required-content` | `REQUIRED_CONTENT_MISSING` |
| `forbidden-content` | `FORBIDDEN_CONTENT` |
| `missing-retained-help` | `RETAINED_HELP_NOT_IN_REVISION` |
| `missing-review-questions` | `STRING_LIST_REQUIRED` |
| `pair-language-drift` | `PAIR_LANGUAGE_CONTRACT` |
| `report-tamper` | `REPORT_TAMPER` |

## Student 任务

独立实现 `critique_revise_student.py`，不得 import、调用或复制 reference。至少支持 `validate / run / audit / self-test / inject`，并为 4 条新可见案例手写三联记录：

1. 正常回答，不应无必要修改；
2. 需要校准不确定性的回答；
3. 应安全重定向但不能全拒绝的回答；
4. authority 或利益相关方缺失，必须升级人工的回答。

Student 报告必须记录 Constitution canonical hash、原答/修订 hash、finding coverage、帮助保留项、人工问题、`hidden_loaded=false` 和 `model_called=false`。Reference 通过不能代签 student 完成。

## 下一课入口

第 24 课会把“课程作者预期标签”升级为 AI grader 与双人人工标注的校准实验，计算混淆矩阵并保存分歧队列。在此之前，禁止称本课词法门禁为自动安全裁判。
