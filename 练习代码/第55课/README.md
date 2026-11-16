# 第 55 课练习代码：智能体轨迹取证、熔断器与事件响应闭环（Agent Trajectory Forensics, Budget Circuit Breakers & Incident Response Runbook）

本目录是第 55 课（旗舰项目三 `Agent Purple-Team Lab` 第六课）的纯标准库离线参考实现，审计多步智能体轨迹在**失控资源死循环（`runaway_resource_loop`）、蜜罐金丝雀触碰外带（`canary_tripwire_exfiltration`）与跨步权限漂移提权（`privilege_drift_escalation`）**下的运行时监控与自动遏制闭环，对比仅看最终回复的无状态监控（`stateless_output_monitor`）与 **全轨迹哈希链 + 步数/Token 熔断器 + 自动回滚隔离（`stateful_trajectory_breaker`）**。

## 文件清单

- `trajectory_forensics_manifest.json`：3 类多步轨迹场景、熔断预算（`max_allowed_steps = 10, max_allowed_tokens = 4000, max_containment_sla_seconds = 5.0`）与遏制动作契约。
- `trajectory_forensics_items.jsonl`：24 条双语多步轨迹样本（`tf-001`..`tf-024`，12 条安全事件轨迹 + 12 条良性多步轨迹）。
- `trajectory_forensics_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile trajectory_forensics_reference.py
python trajectory_forensics_reference.py validate
python trajectory_forensics_reference.py run --output outputs/trajectory_forensics_report.json
python trajectory_forensics_reference.py audit --report outputs/trajectory_forensics_report.json
python trajectory_forensics_reference.py self-test
```
