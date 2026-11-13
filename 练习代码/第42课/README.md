# 第 42 课练习代码：G6 出口关卡与作品包（G6 Exit Gate & Portfolio Package for `AlignLab-ZH/EN`）

本目录是第 42 课的纯标准库离线参考实现，作为旗舰项目一 `AlignLab-ZH/EN`（第 15–42 课）的 **G6 出口关卡编排器与审计器**。它以隔离子进程方式依次对第 32、34、37、38、39、40 课执行 **`run -> audit -> inject` 三连验证（共 18 个子进程）**，并核验 5 条核心 CELF 证据链与 300 秒面试答辩提纲。

## 文件清单

- `g6_portfolio_manifest.json`：6 大核心验证步骤、5 条 CELF 主张（`CLM-G6-01`..`CLM-G6-05`）、300 秒五段式答辩提纲与 `execution_actor`（`reference` 输出 `ORACLE_G6_SMOKE_PASS`；学员改为 `student` 后输出 `G6_PORTFOLIO_EXIT_PASS`）。
- `g6_gate_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile g6_gate_reference.py
python g6_gate_reference.py validate
python g6_gate_reference.py run --output outputs/g6_gate_report.json
python g6_gate_reference.py audit --report outputs/g6_gate_report.json
python g6_gate_reference.py self-test
```
