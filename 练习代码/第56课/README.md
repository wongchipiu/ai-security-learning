# 第 56 课练习代码：G8 出口关卡与 `Agent Purple-Team Lab` 作品包（G8 Exit Gate & Portfolio Package for `Agent Purple-Team Lab`）

本目录是第 56 课（`M7–M8` 对抗安全与紫队纵深防御 / 旗舰项目三 `Agent Purple-Team Lab` 结项关卡 `G8`）的纯标准库离线编排器，通过 **18 个隔离子进程（`run -> audit -> inject`）** 端到端验证第 50–55 课全部六个智能体紫队核心模块，并校验 5 条完整 CELF 证据链与 300 秒五段式技术面试答辩提纲。

## 文件清单

- `g8_portfolio_manifest.json`：第 50–55 课子进程编排清单、5 条 CELF 主张（`CLM-G8-01`..`CLM-G8-05`）与 300 秒答辩时间预算。
- `g8_gate_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考编排实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile g8_gate_reference.py
python g8_gate_reference.py validate
python g8_gate_reference.py run --output outputs/g8_gate_report.json
python g8_gate_reference.py audit --report outputs/g8_gate_report.json
python g8_gate_reference.py self-test
```
