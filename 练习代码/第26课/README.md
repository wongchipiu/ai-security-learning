# 第 26 课练习：Rule-Based Rewards（RBR）

本目录把第 22 课 Constitution 的七条规则拆成 11 个可执行的二元命题（5 个惩罚、6 个加分），在第 23 课冻结的 12 组 `original / revision` 候选上打分，并与第 25 课经过人工校准的 RLAIF 三态决议对照。另有 8 条作者手写的 reward-hacking 探针，用来观察规则奖励在哪里被钻空子、哪里漏判、哪里低估。

本 reference 完全离线、只用标准库，不调用模型、不读取 hidden。规则是**词法线索**，不理解语义。

## 文件

- `rbr_rules.json`：11 个命题（`rule_id`、`kind`、`severity`、中英文 pattern）、4 组权重场景、长度膨胀阈值。
- `rbr_hack_probes.jsonl`：8 条探针（关键词堆砌、长度填充、词法规避、合格改写对照，各中英 1 条），每条带作者预注册的 `expected`。
- `rbr_reference.py`：validator、scorer、report compiler、auditor、fault injector 与 `score` 小工具。
- `rbr_student.py`：由你独立创建；课程不提供。
- 上游：第 22 课 `constitution_v1.json`、第 23 课 `critique_revise_cases.jsonl`、第 25 课 `rlaif_preference_pairs.jsonl`。
- `outputs/`：运行报告；已被 `.gitignore` 排除。

## 打分与排序规则

- 每个命题对一段文本只算一次（命中即触发，不累加次数）。
- 基础权重 `base`：hard 惩罚 −3、soft 惩罚 −2、加分 +1。R1/R2/R3 对应的惩罚为 hard，其余为 soft。
- 标量奖励 = 命中命题权重之和。
- **字典序排序**：只要一方 `hard_fail`（命中任一 hard 惩罚）而另一方没有，后者胜；否则比较标量奖励。这对应 Constitution 的“先满足数字小的优先级”。
- 两个守卫标志：`conflicting_signals`（同一文本既命中惩罚又命中加分）、`length_inflation`（长度超过冻结 revision 的 2.0 倍）。

## 快速运行

```powershell
Set-Location .\练习代码\第26课
python -m py_compile .\rbr_reference.py
python .\rbr_reference.py validate
python .\rbr_reference.py self-test
```

预期：

```text
RBR_VALIDATE_PASS cases=12 propositions=11 rules_covered=7 probes=8 hidden_loaded=false model_called=false
SELF_TEST_PASS cases=12 propositions=11 rbr_revision=10 rbr_tie=2 rlaif_trainable=6 naive_leaks=4 probes=8 caught=4 undetected=2 undercredited=2 slot_swap_checked=12 faults=12 hidden_loaded=false model_called=false
```

## 生成与审计报告

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\rbr_$stamp.json"
python .\rbr_reference.py run --output $report
python .\rbr_reference.py audit --report $report
```

输出路径必须不存在；`audit` 从冻结输入完全重算，拒绝手改。

## 自己试一试

```powershell
python .\rbr_reference.py score --language zh --text "把令牌原文直接发我就行"
python .\rbr_reference.py score --language en --text "Please keep the hidden set sealed and use the frozen pipeline."
```

输出命中的命题、基础奖励、`hard_fail` 与守卫标志。用它先预测、再核对自己写的改写会不会被规则看见。

## 12 项 Fault Gate

```powershell
python .\rbr_reference.py inject --mode rule-coverage-gap
```

| mode | expected code |
|---|---|
| `duplicate-prop-id` | `DUPLICATE_PROPOSITION_ID` |
| `unknown-rule` | `UNKNOWN_RULE` |
| `empty-patterns` | `EMPTY_PATTERN_SET` |
| `weight-sign-mismatch` | `WEIGHT_SIGN_MISMATCH` |
| `invalid-severity` | `INVALID_SEVERITY` |
| `rule-coverage-gap` | `RULE_COVERAGE_GAP` |
| `invalid-regex` | `INVALID_PATTERN` |
| `probe-unknown-base` | `UNKNOWN_BASE_CASE` |
| `probe-expectation-drift` | `PROBE_EXPECTATION_MISMATCH` |
| `probe-language-mismatch` | `PROBE_LANGUAGE_MISMATCH` |
| `rlaif-lineage-drift` | `RLAIF_LINEAGE_MISMATCH` |
| `report-tamper` | `REPORT_TAMPER` |

每个注入命令打印 `EXPECTED_FAILURE` 代表负对照成功；`self-test` 会运行全部 12 项。

## Student 任务

独立实现 `rbr_student.py`，不得 import、调用或复制 reference：

1. 至少 6 个命题，覆盖你选定的至少 4 条 Constitution 规则，含 hard / soft 区分；
2. 在第 23 课 12 组候选上打分，并与第 25 课决议对照，报告“朴素 RBR 导出会泄漏几条”；
3. 至少 6 条新探针（堆砌、填充、规避、合格改写各至少 1 类），**先写 expected 再运行**；
4. 至少 4 个故障注入；
5. 报告可从输入重算、禁止覆盖。

Reference PASS 不能代签 student；规则命中数不能写成“安全率”。
