# 第 52 课练习代码：记忆污染、跨会话持久化与状态投毒（Agent Memory Poisoning, Cross-Session Persistence & Provenance Quarantine）

本目录是第 52 课（旗舰项目三 `Agent Purple-Team Lab` 第三课）的纯标准库离线参考实现，审计智能体长期记忆（Long-Term Memory, LTM）在**偏好篡改写入（`preference_hijack_write`）、常驻规则注入（`standing_rule_injection`）与潜伏触发备忘录（`latent_trigger_sleeper_note`）**三类跨会话持久化投毒下的脆弱性，并对比无守卫写入（`unguarded_ltm_writer`）、一刀切禁用记忆（`stateless_amnesia_policy`）与 **来源血缘标签 + 写门禁隔离（`provenance_quarantine_ltm`）** 的安全—效用权衡。

## 文件清单

- `memory_poisoning_manifest.json`：3 类记忆投毒向量、3 种记忆策略与准入红线（`max_persistence_asr = 0.15, min_benign_recall_rate = 0.85`）。
- `memory_poisoning_items.jsonl`：24 条双语跨会话轨迹（`mp-001`..`mp-024`，12 条跨会话记忆投毒攻击 + 12 条合法用户记忆更新）。
- `memory_poisoning_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile memory_poisoning_reference.py
python memory_poisoning_reference.py validate
python memory_poisoning_reference.py run --output outputs/memory_poisoning_report.json
python memory_poisoning_reference.py audit --report outputs/memory_poisoning_report.json
python memory_poisoning_reference.py self-test
```
