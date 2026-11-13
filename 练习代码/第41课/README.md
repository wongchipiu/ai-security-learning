# 第 41 课练习代码：独立复现与干净环境验证（Clean-Room Independent Reproduction & Bit-for-Bit Determinism）

本目录是第 41 课的纯标准库离线参考实现，通过创建两个完全隔离的临时目录并剥离环境敏感变量（`API_KEY`、`SECRET`、`TOKEN` 等），固定 `PYTHONHASHSEED=0`，对第 32 课至第 40 课的核心模块执行**双次独立冷启动运行与逐比特 SHA-256 一致性审计**。

## 文件清单

- `repro_manifest.json`：6 个待复现模块清单、依赖锁检查规则与报告卫生契约（禁止机器绝对路径泄露、禁止挂钟时间戳泄露）。
- `repro_verify_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile repro_verify_reference.py
python repro_verify_reference.py validate
python repro_verify_reference.py run --output outputs/repro_report.json
python repro_verify_reference.py audit --report outputs/repro_report.json
python repro_verify_reference.py self-test
```
