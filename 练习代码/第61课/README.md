# 第61课练习代码：前沿安全框架（PF / RSP / FSF）、能力阈值与 Safety Case

本目录包含第 61 课的参考实现与离线基准数据：
- `safety_case_manifest.json`：定义前沿危险能力红线（`0.70`）、防护层级覆盖率、CAE 安全论证完整性与残余风险上限契约
- `safety_case_items.jsonl`：24 条配对样本（12 组 `threshold_probe` vs `safeguard_verification`）
- `safety_case_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 五个子命令

## 快速自测

```powershell
python "练习代码/第61课/safety_case_reference.py" self-test
```
