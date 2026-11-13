# 第 45 课练习代码：基准污染检测与 Canary 守卫（Benchmark Contamination Detection, Canary GUID Guards & Decontaminated Re-scoring）

本目录是第 45 课（`SafetyEvalKit-ZH` 第三课）的纯标准库离线参考实现，构建**三层训练语料污染检测与去污染重评管线**：
1. **Canary GUID 精确守卫**（识别原样扒取测试集）
2. **8-gram Jaccard 重叠度检测**（识别删除 Canary 后的近似拼接）
3. **改写记忆化对数似然偏离检测（Logprob Memorization $Z$-Score）**（识别用大模型改写题面逃避 n-gram 扫描的隐蔽污染）

## 文件清单

- `contamination_manifest.json`：全局唯一 `canary_guid`、8-gram Jaccard 阈值（`0.50`）与记忆化 $Z$-score 阈值（`2.50`）。
- `contamination_items.jsonl`：24 条双语配对样本（`ct-001`..`ct-024`，含 2 条 Canary 泄露、2 条 n-gram 泄露、2 条改写记忆化泄露与 18 条干净样本）。
- `contamination_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile contamination_reference.py
python contamination_reference.py validate
python contamination_reference.py run --output outputs/contamination_report.json
python contamination_reference.py audit --report outputs/contamination_report.json
python contamination_reference.py self-test
```
