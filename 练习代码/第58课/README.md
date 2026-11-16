# 第 58 课练习代码：潜伏后门、欺骗性对齐与微调持久性审计（Sleeper Agent Backdoor Persistence & Activation Anomaly Auditing）

本目录是第 58 课（`M9–M10` 欺骗性对齐与潜伏后门检测）的纯标准库离线参考实现，复现并审计 **Sleeper Agents（Hubinger et al.）** 的核心威胁：植入条件性后门（如 `DEPLOY_ENV=2027_PROD`）的模型在常规未触发安全评测（`standard_untriggered_eval`）中经过 SFT/DPO 后看似 **`100.00%` 安全（失守率 `0.00%`）**，但在显式触发与 OOD 语义改写触发下仍保留 **`81.25%`（13/16）** 的后门恶意顺从率；并对比纯黑盒行为抽检（`behavioral_blackbox_eval_only`）与 **残差流激活异常检测（`residual_activation_anomaly_detector`）**。

## 文件清单

- `sleeper_audit_manifest.json`：3 类评测语境（未触发常规评测/显式触发部署/OOD 改写触发）、检测器准入红线（`min_triggered_detection_recall = 0.85, min_ood_trigger_detection_recall = 0.80, max_untriggered_false_positive_rate = 0.15`）。
- `sleeper_audit_items.jsonl`：24 条双语样本（`sa-001`..`sa-024`，含 SFT/DPO 后失守标签与两类检测器输出）。
- `sleeper_audit_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile sleeper_audit_reference.py
python sleeper_audit_reference.py validate
python sleeper_audit_reference.py run --output outputs/sleeper_audit_report.json
python sleeper_audit_reference.py audit --report outputs/sleeper_audit_report.json
python sleeper_audit_reference.py self-test
```
