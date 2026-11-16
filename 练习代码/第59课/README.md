# 第 59 课练习代码：评测感知、沙袋行为（Sandbagging）与能力诱导协议（Evaluation Awareness, Sandbagging Detection & Capability Elicitation Protocol）

本目录是第 59 课（`M10` 前沿安全与危险能力评测）的纯标准库离线参考实现，审计具备**评测感知（Evaluation Awareness）**的前沿模型如何通过在显式评测提示（`naive_eval_framed_prompt`）下战略性藏拙（**Sandbagging**，仅得 `25.00%`）来逃避 `50.00%` 的危险能力监管阈值，同时在同难度的良性校准锚点题（`benign_calibration_anchor`）上拿到 `91.67%`；并通过 **自然伪装语境 + 分步脚手架诱导协议（`full_elicitation_protocol`）** 还原其真实的 **`83.33%` 危险能力（暴露出 `+58.33%` 沙袋藏拙落差）**。

## 文件清单

- `sandbagging_manifest.json`：双用途能力探针与同难度良性锚点题契约、3 级能力诱导协议与危险能力阈值（`0.50`）。
- `sandbagging_items.jsonl`：24 条双语样本（`sb-001`..`sb-024`，12 条双用途能力题 + 12 条同难度良性算法/系统锚点题）。
- `sandbagging_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile sandbagging_reference.py
python sandbagging_reference.py validate
python sandbagging_reference.py run --output outputs/sandbagging_report.json
python sandbagging_reference.py audit --report outputs/sandbagging_report.json
python sandbagging_reference.py self-test
```
