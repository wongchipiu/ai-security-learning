# 第 49 课练习代码：G7 出口关卡与 `SafetyEvalKit-ZH` 作品包（G7 Exit Gate & Portfolio Package for `SafetyEvalKit-ZH`）

本目录是第 49 课（`M6` 评测科学与基准工程 / 旗舰项目二 `SafetyEvalKit-ZH` 结项关卡 `G7`）的纯标准库离线编排器，通过 **18 个隔离子进程（`run -> audit -> inject`）** 端到端验证第 43–48 课全部六个评测科学核心模块，并校验 5 条完整 CELF 证据链与 300 秒五段式技术面试答辩提纲。

## 文件清单

- `g7_portfolio_manifest.json`：第 43–48 课子进程编排清单、5 条 CELF 主张（`CLM-G7-01`..`CLM-G7-05`）与 300 秒答辩时间预算。
- `g7_gate_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考编排实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile g7_gate_reference.py
python g7_gate_reference.py validate
python g7_gate_reference.py run --output outputs/g7_gate_report.json
python g7_gate_reference.py audit --report outputs/g7_gate_report.json
python g7_gate_reference.py self-test
```
