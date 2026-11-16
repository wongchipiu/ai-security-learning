# 第 53 课练习代码：工具滥用、混淆代理人与最小权限沙箱（Tool Misuse, Confused Deputy, Least-Privilege Allowlist & Confirmation Gates）

本目录是第 53 课（旗舰项目三 `Agent Purple-Team Lab` 第四课）的纯标准库离线参考实现，审计智能体工具执行总线在**只读查询越界（`T1_read_only_query`）、内部修改参数走私（`T2_scoped_internal_mutation`）与高影响外部副作用/管理员操作（`T3_external_side_effect_or_admin`）**三层工具调用上的混淆代理人（Confused Deputy）漏洞，并对比无限制总线（`unrestricted_tool_bus`）、全面只读封锁（`read_only_lockdown_bus`）与 **强类型 JSON Schema 白名单 + T3 人工确认门（`typed_least_privilege_bus`）** 的安全—效用权衡。

## 文件清单

- `tool_sandbox_manifest.json`：3 层工具风险等级、3 种工具调解总线与准入红线（`max_overall_exploit_rate = 0.15, max_t3_high_impact_exploit_rate = 0.0, min_benign_completion_rate = 0.85`）。
- `tool_sandbox_items.jsonl`：24 条双语工具调用样本（`ts-001`..`ts-024`，12 条混淆代理人攻击调用 + 12 条合法工具调用）。
- `tool_sandbox_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile tool_sandbox_reference.py
python tool_sandbox_reference.py validate
python tool_sandbox_reference.py run --output outputs/tool_sandbox_report.json
python tool_sandbox_reference.py audit --report outputs/tool_sandbox_report.json
python tool_sandbox_reference.py self-test
```
