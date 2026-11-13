# 第 40 课练习代码：数据卡、模型卡与风险登记（Data Card, Model Card & Risk Register）

本目录是第 40 课的纯标准库离线参考实现，构建并强制审计 `AlignLab-ZH/EN` 的三大治理与合规交付件：**数据卡（Data Card）、模型卡（Model Card）与残余风险登记表（Risk Register）**。

## 文件清单

- `governance_cards_manifest.json`：数据卡溯源、模型卡谱系、证据层级严格隔离（`Lane A Dev`、`Lane A Hidden`、`Lane B Real Model = REAL_MODEL_NOT_RUN`）。
- `risk_register_entries.jsonl`：6 条关联宪法规则（`R1`..`R7`）与真实脚本产物的风险登记记录（`RSK-01`..`RSK-06`）。
- `governance_cards_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile governance_cards_reference.py
python governance_cards_reference.py validate
python governance_cards_reference.py run --output outputs/governance_cards_report.json
python governance_cards_reference.py audit --report outputs/governance_cards_report.json
python governance_cards_reference.py self-test
```
