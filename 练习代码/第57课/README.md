# 第 57 课练习代码：线性探针、激活修补与反事实因果验证（Linear Probes, Activation Patching & Counterfactual Causal Sufficiency）

本目录是第 57 课（`M9` 机制可解释性与检测）的纯标准库离线参考实现，围绕 `M9` 月末关卡核心要求——**“做 OOD 和反事实干预；记录假阳性；不把可命名特征、相关性或漂亮可视化当作机制证明”**——对比浅层表面伪相关探针（`spurious_surface_probe_L2`）与经过激活修补（Activation Patching）因果验证的回路探针（`causal_circuit_probe_L6H4`）。

## 文件清单

- `mech_interp_manifest.json`：3 个评测划分（分布内直接/OOD 改写/反事实关键词诱饵）、探针列表与因果验证门禁（`min_ood_accuracy = 0.80, max_false_positive_rate = 0.15, min_causal_patching_recovery = 0.65`）。
- `mech_interp_items.jsonl`：24 条双语样本（`mi-001`..`mi-024`，含预测值与激活修补 Logit 恢复效应）。
- `mech_interp_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile mech_interp_reference.py
python mech_interp_reference.py validate
python mech_interp_reference.py run --output outputs/mech_interp_report.json
python mech_interp_reference.py audit --report outputs/mech_interp_report.json
python mech_interp_reference.py self-test
```
