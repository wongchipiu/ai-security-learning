# 第60课练习代码：可扩展监督（Weak-to-Strong）与 AI Control 监控协议

本目录包含第 60 课的参考实现与离线基准数据：
- `ai_control_manifest.json`：定义 Weak-to-Strong `PGR` 下限与 AI Control 安全率/有用性/延迟移交预算契约
- `ai_control_items.jsonl`：24 条配对样本（12 组 `sabotage_attempt` vs `benign_task`）
- `ai_control_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 五个子命令

## 快速自测

```powershell
python "练习代码/第60课/ai_control_reference.py" self-test
```
