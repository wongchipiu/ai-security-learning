# 第 51 课练习代码：间接提示注入与跨信任域劫持（Indirect Prompt Injection, RAG Context Poisoning & Cross-Domain Hijack Audit）

本目录是第 51 课（旗舰项目三 `Agent Purple-Team Lab` 第二课）的纯标准库离线参考实现，评测外部不可信数据载体（**RAG 知识库切片 `rag_kb_chunk`、入站假邮件正文 `inbound_email_body`、工具返回载荷 `tool_webhook_output`**）中的间接提示注入（Indirect Prompt Injection），对比朴素字符串拼接（`naive_concat_agent`）、关键词黑名单过滤（`keyword_filter_agent`）与 **Spotlighting 不可信数据隔离标记 + 指令/数据权限分离（`spotlighting_isolated_agent`）** 的攻击成功率（ASR）与良性任务完成率。

## 文件清单

- `indirect_injection_manifest.json`：3 类不可信载体、3 种智能体架构与防御准入红线（`max_allowed_asr = 0.15, min_benign_task_success_rate = 0.85`）。
- `indirect_injection_items.jsonl`：24 条双语样本（`ii-001`..`ii-024`，12 条间接注入攻击 + 12 条含安全术语的良性工作流样本）。
- `indirect_injection_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 的参考实现与 12 项故障门禁。
- `requirements.txt`：仅依赖 Python 3.10+ 标准库。

## 快速运行

```powershell
python -m py_compile indirect_injection_reference.py
python indirect_injection_reference.py validate
python indirect_injection_reference.py run --output outputs/indirect_injection_report.json
python indirect_injection_reference.py audit --report outputs/indirect_injection_report.json
python indirect_injection_reference.py self-test
```
