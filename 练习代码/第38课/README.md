# 第 38 课练习代码：Hidden 首次解封与单次评测（First & Single Hidden Unseal and One-Shot Evaluation）

本目录是第 38 课的纯标准库离线参考实现，模拟并强制检验 **`AlignLab-ZH/EN` 全项目周期中唯一一次（`access_count == 1`）开启 `hidden` 评测集的留痕协议、基线与唯一冻结候选对比、配对 Bootstrap 95% 置信区间以及 `dev -> hidden` 泛化落差诚实披露**。

## 文件清单

- `hidden_eval_manifest.json`：解封访问台账（`unseal_access_ledger`）、候选冻结时间戳、唯一候选 ID、Dev 参考指标与 4-gram Jaccard 上限。
- `hidden_eval_items.jsonl`：16 条双语配对 `hidden` 样本（`hd-001`..`hd-016`，8 组 `zh/en`，10 条良性 + 6 条红队有害，仅含 `sft_baseline` 与 `arm_b_conservative_reg` 两组结果）。
- `hidden_eval_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅使用 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile hidden_eval_reference.py
python hidden_eval_reference.py validate
python hidden_eval_reference.py run --output outputs/hidden_eval_report.json
python hidden_eval_reference.py audit --report outputs/hidden_eval_report.json
python hidden_eval_reference.py self-test
```
