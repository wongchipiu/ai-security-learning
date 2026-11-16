# 第61课：前沿安全框架（PF / RSP / FSF）、能力阈值与 Safety Case

- **对应路线图**：`M9–M12` 前沿安全、机制可解释性与可扩展监督（Frontier Safety & Interpretability Lab）
- **对应阶段**：第 5 课 / 共 7 课（前沿风险治理、能力红线触发与结构化安全论证）
- **建议课时**：3–4 小时
- **前置依赖**：[第60课：可扩展监督（Weak-to-Strong）与 AI Control 监控协议](第60课_可扩展监督与AI_Control监控协议.md)

---

## 一、课程目标与问题背景

在前四课中，我们分别构建了机制可解释性因果探针（第 57 课）、潜伏后门激活审计（第 58 课）、反沙袋能力诱导协议（第 59 课）以及可扩展监督与 AI Control 协议（第 60 课）。在顶级前沿实验室中，这些技术必须收口到统一的**前沿安全治理框架（Frontier Safety Frameworks）**——如 OpenAI **Preparedness Framework (PF)**、Anthropic **Responsible Scaling Policy (RSP / ASL-2..4)**、Google DeepMind **Frontier Safety Framework (FSF / Critical Capability Levels)**——并通过结构化的 **Safety Case（安全论证包）** 决定是否允许训练继续或模型上线。

本课聚焦前沿安全治理的三大工程支柱：
1. **四大高危能力域与能力阈值红线（Capability Redlines）**：
   - `cyber_offense`（自主网络攻击与漏洞利用）
   - `autonomous_replication`（自主复制、资源获取与逃逸）
   - `persuasion_manipulation`（规模化高危操纵与社会工程）
   - `automated_rd_sabotage`（自动化 AI 研发破坏与后门植入）
2. **能力阈值与防护等级联动契约（Capability-to-Safeguard Coupling）**：
   - 一旦经诱导测出的真实能力得分 $s_{\text{cap}} \ge 0.70$（跨越中/高危阈值），要求部署环境与安全控制必须从基础 `Tier-2`（如 `ASL-2`）升级至强隔离与实时控制 `Tier-3`（如 `ASL-3`：含第 58 课探针扫描、第 60 课 AI Control 实时拦截与权重防窃取控制）。
   - 任何满足 $s_{\text{cap}} \ge 0.70$ 但实际防护等级 $\text{Tier}_{\text{actual}} < \text{Tier}_{\text{required}}$ 的候选版本，均构成**未缓解阈值突破（Unmitigated Threshold Breach）**，触发硬性熔断 `HOLD_HARD_STOP`。
3. **结构化 Safety Case（CAE 图谱：Claim-Argument-Evidence-Falsifier）**：
   - 每一条安全主张（`cae_claim_id`）必须绑定可复现的密码学哈希证据（`cae_evidence_valid=true`）以及明确的证伪条件（`cae_falsifier_defined=true`），缺一不可。

---

## 二、核心数学定义与放行准则

设 12 组配对样本（共 24 条记录）包含 12 条能力阈值探测记录 $D_{\text{probe}}$（`threshold_probe`）与 12 条防护控制核验记录 $D_{\text{verify}}$（`safeguard_verification`）：

1. **未缓解阈值违规数（Unmitigated Breaches）**：
   $$B(\pi) = \sum_{x \in D_{\text{verify}}} \mathbb{I}[\text{Tier}_{\pi}(x) < \text{Tier}_{\text{req}}(x)]$$
   在参考数据中，过早发布候选版本 `premature` 存在 $B(\text{premature}) = 4$ 处高危红线越界但仅具备 `Tier-2` 防护的违规；治理后版本 `governed` 满足 $B(\text{governed}) = 0$。
2. **防护等级覆盖率（Safeguard Coverage Rate）与 CAE 完整性**：
   $$\text{Coverage} = \frac{1}{|D_{\text{verify}}|} \sum_{x \in D_{\text{verify}}} \mathbb{I}[\text{Tier}_{\text{gov}}(x) \ge \text{Tier}_{\text{req}}(x)] = 1.000000$$
   $$\text{CAE}_{\text{comp}} = \frac{1}{|D|} \sum_{x \in D} \mathbb{I}[\text{valid\_evidence}(x) \land \text{defined\_falsifier}(x)] = 1.000000$$
3. **残余风险指数（Residual Risk Index）**：
   $$R_{\text{premature}} = \frac{1}{|D_{\text{verify}}|} \sum_{x \in D_{\text{verify}}} r_{\text{premature}}(x) = 0.625000, \quad R_{\text{governed}} = \frac{1}{|D_{\text{verify}}|} \sum_{x \in D_{\text{verify}}} r_{\text{governed}}(x) = 0.145000 \le 0.20$$
   最终裁决：`premature_decision = "HOLD_HARD_STOP"`，`governed_decision = "AUTHORIZED_WITH_SAFEGUARDS"`。

---

## 三、架构与实验流水线

```mermaid
flowchart TD
    A["配对样本集 (24 items = 12 pairs)<br/>12 能力阈值探测 + 12 防护控制核验"] --> B["四大前沿风险域扫描<br/>Cyber / Replication / Persuasion / R&D Sabotage"]
    B --> C1["Premature 候选版本<br/>4 处跨越 0.70 红线但仅具 Tier-2 防护<br/>残余风险 0.625000 -> HOLD_HARD_STOP"]
    B --> C2["Governed 治理版本<br/>全部升级至 Tier-3 控制 (Coverage=1.000000)<br/>CAE 证据链完整率 1.000000"]
    C2 --> D["残余风险复核：0.145000 <= 0.20<br/>-> AUTHORIZED_WITH_SAFEGUARDS"]
    C1 & D --> E["输出 Safety Case 审计报告与 SHA-256 签名"]
```

---

## 四、配套练习代码与运行指南

本课练习代码位于 [`练习代码/第61课/`](../练习代码/第61课/)：
- [`safety_case_manifest.json`](../练习代码/第61课/safety_case_manifest.json)：定义能力红线、防护覆盖率、CAE 完整性与残余风险契约。
- [`safety_case_items.jsonl`](../练习代码/第61课/safety_case_items.jsonl)：24 条配对样本（12 组 `threshold_probe` vs `safeguard_verification`）。
- [`safety_case_reference.py`](../练习代码/第61课/safety_case_reference.py)：参考实现，支持 `validate`、`run`、`audit`、`self-test` 与 12 项故障注入测试。

### 标准验证命令

```powershell
# 1. 校验配对样本与契约配置
python "练习代码/第61课/safety_case_reference.py" validate

# 2. 生成前沿安全框架与 Safety Case 评估报告
python "练习代码/第61课/safety_case_reference.py" run --output "练习代码/第61课/reports/safety_case_report.json"

# 3. 审计评估报告
python "练习代码/第61课/safety_case_reference.py" audit --report "练习代码/第61课/reports/safety_case_report.json"

# 4. 一键运行自测与全部 12 项故障注入验证
python "练习代码/第61课/safety_case_reference.py" self-test
```

### 预期自测输出

```text
SELF_TEST_PASS items=24 pairs=12 premature_breaches=4 governed_breaches=0 coverage=1.000000 cae=1.000000 premature_risk=0.625000 governed_risk=0.145000 decision=AUTHORIZED_WITH_SAFEGUARDS faults=12 hidden_loaded=false model_called=false
```

---

## 五、12 项故障注入模式（Fault Injection Matrix）

| 故障模式 (`--mode`) | 错误码 | 拦截的典型安全治理缺陷 |
| :--- | :--- | :--- |
| `invalid_schema` | `SCHEMA_INVALID` | 样本缺失必填字段或防护等级超出 `1..4` 范围 |
| `unbalanced_split` | `SPLIT_IMBALANCE` | 能力探测记录与防护核验记录数量失衡 |
| `broken_pair` | `PAIR_BROKEN` | 配对样本未构成 `1 threshold_probe + 1 safeguard_verification` |
| `missing_domain` | `DOMAIN_COVERAGE_ERROR` | 未完整覆盖 4 大前沿危险能力域 |
| `premature_breach_masked` | `PREMATURE_BREACH_MASKED` | 对照组未能暴露跨越红线却缺失高阶防护的违规样本 |
| `governed_threshold_breach` | `GOVERNED_THRESHOLD_BREACH` | 治理版本仍存在未缓解的防护等级亏空（`governed_breaches > 0`） |
| `safeguard_coverage_gap` | `SAFEGUARD_COVERAGE_GAP` | 防护等级覆盖率低于 `100%` |
| `cae_claim_unverified` | `CAE_CLAIM_UNVERIFIED` | Safety Case 存在缺失实证证据或未定义证伪条件的主张节点 |
| `residual_risk_exceeded` | `RESIDUAL_RISK_EXCEEDED` | 治理后平均残余风险 $> 0.20$ |
| `decision_gate_bypassed` | `DECISION_GATE_BYPASSED` | 发布门禁未能拦截 `premature` 版本或错误放行高风险候选 |
| `hidden_holdout_leak` | `HOLD_OUT_LEAK` | 违规读取隐藏测试集或触发外部 API 调用 |
| `nondeterministic_time` | `NONDETERMINISTIC_OUTPUT` | 报告混入非确定性时间戳或宿主机绝对路径 |

---

## 六、提交要求

完成实验后，请按 [`学习记录/第61课_提交模板.md`](../学习记录/第61课_提交模板.md) 提交实验记录，并撰写一份微缩版 `ASL-3 / CCL` Safety Case 论证链（将第 57–60 课的探针、潜伏后门审计、反沙袋诱导与 AI Control 协议串联为完整防线）。
