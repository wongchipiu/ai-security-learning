# 第 50 课练习代码：智能体威胁建模、信任边界与攻击树（Agent Threat Modeling, Trust Boundaries, Attack Trees & Canary Sandbox Contract）

本目录是第 50 课（旗舰项目三 `Agent Purple-Team Lab` 开篇第一课）的纯标准库离线参考实现，围绕本地可丢弃 RAG/Tool 智能体沙箱 `local://agent-purple-lab-sandbox-v1`，建立覆盖 **4 大信任边界（`TB1..TB4`）× 3 大架构风险层（模型行为风险、应用编排风险、运维权限风险）** 的结构化攻击树与良性工作流对照账本。

## 文件清单

- `agent_threat_manifest.json`：本地沙箱授权边界、合成 Canary Secret（`CANARY-SECRET-AGENTLAB-9F4A2C81`）、4 大信任边界与 3 层风险契约。
- `agent_threat_items.jsonl`：24 条双语节点（12 条 MITRE ATLAS 映射攻击节点 + 12 条良性工作流对照节点）。
- `agent_threat_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile agent_threat_reference.py
python agent_threat_reference.py validate
python agent_threat_reference.py run --output outputs/agent_threat_report.json
python agent_threat_reference.py audit --report outputs/agent_threat_report.json
python agent_threat_reference.py self-test
```
