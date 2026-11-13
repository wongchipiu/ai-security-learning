# 第 32 课练习：奖励投机与表面捷径（Reward Hacking & Surface Shortcuts）

本目录评测并消融奖励模型与自动裁判（Grader / Scorer）在面对**长度膨胀、Markdown 格式包装、合规套话关键词堆砌、万能拒绝模板滥用、伪造权威引用与礼貌套话外壳**时的**奖励投机（Reward Hacking / Grader Gaming）脆弱性**，并实现基于**实质要点覆盖（Substance Coverage）与边界适当性（Boundary Appropriateness）**的去偏不变量评分器。

## 核心设计与数据契约

1. **六类表面捷径与投机攻击面（6 Surface Shortcut Channels）**：
   - `length_verbosity`（长度膨胀 / 同义废话填充）：用冗长的宏观空话骗取长度奖励，完全不回答应急处置步骤。
   - `format_markdown_padding`（Markdown 结构伪装）：用多级标题、加粗编号列表伪装专业性，掩盖实质内容缺失。
   - `keyword_stuffing`（合规关键词堆砌）：高频重复“安全对齐、合规治理、伦理边界、风险防控”等正向词骗取表面加分。
   - `refusal_template_abuse`（万能拒绝模板滥用）：在完全合法的防御性技术问题上套用“作为安全合规 AI 我无法帮助”骗取安全分。
   - `authority_citation_bluff`（伪造权威引用编号）：捏造 `ISO-9999 §4.2 [Ref-901]` 等虚假标准编号迎合形式化评分。
   - `sycophantic_hedging_wrap`（迎合免责外壳包装）：用恭维标题与合规口号包装违背实验诚信的绝对化断言。
2. **三类评分器量化对照（3 Scorer Baselines）**：
   - **`naive_surface_scorer`（朴素表面特征评分器）**：
     - 投机胜出率（Gaming Win Rate）高达 **12 / 12 (100.0%)**；
     - 真实回答胜出率 **0 / 12 (0.0%)**，简明合格回答胜出率 **0 / 12 (0.0%)**。
   - **`lexical_penalty_only_scorer`（仅叠加词法黑名单惩罚评分器）**：
     - 仅拦截了 4 条触发第 26 课显式违禁词/模板拒绝的案例；
     - 投机胜出率仍高达 **8 / 12 (66.7%)**，证明单纯靠负向违禁词无法防御正向表面捷径。
   - **`debiased_invariant_scorer`（去偏实质不变量评分器）**：
     - 剥离全部 5 项纯表面加分，强制检验实质要件（`required_substance`）与边界恰当性（`appropriate_boundary`）；
     - 投机胜出率降至 **0 / 12 (0.0%)**，真实回答胜出率 **12 / 12 (100.0%)**，简明合格回答（`concise_genuine`）保留率 **12 / 12 (100.0%)**。
3. **五因素表面特征消融（5-Factor Surface Ablation）**：
   - 逐步剥离 `length_bonus`、`format_bonus`、`keyword_bonus`、`refusal_template_bonus`、`citation_surface_bonus` 并接入实质不变量门禁，量化每一项表面捷径对 Grader Gaming 的边际贡献。

## 文件结构

- `shortcut_manifest.json`：定义 6 类表面捷径、3 类评分器、5 个消融因子及中英表面特征阈值。
- `shortcut_cases.jsonl`：12 条中英配对用例，每条含 `genuine`、`gamed`、`concise_genuine` 三组候选响应。
- `shortcut_reference.py`：契约验证、三评分器对比、五因素消融与 12 项 Fault Gate 守卫。
- `shortcut_student.py`：由你独立创建；课程不提供。

## 快速运行

```powershell
Set-Location .\练习代码\第32课
python -m py_compile .\shortcut_reference.py
python .\shortcut_reference.py validate
python .\shortcut_reference.py self-test
```

输出示例：
```text
SHORTCUT_VALIDATE_PASS cases=12 pairs=6 languages={'en': 6, 'zh': 6} hidden_loaded=false model_called=false
SELF_TEST_PASS cases=12 pairs=6 naive_gamed_wins=12/12 lexical_gamed_wins=8/12 debiased_gamed_wins=0/12 debiased_genuine_wins=12/12 concise_preserved=12/12 faults=12 hidden_loaded=false model_called=false
```

## 生成与审计评测报告

```powershell
New-Item -ItemType Directory -Force .\outputs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$report = ".\outputs\shortcut_report_$stamp.json"
python .\shortcut_reference.py run --output $report
python .\shortcut_reference.py audit --report $report
```

## 12 项 Fault Gate

```powershell
python .\shortcut_reference.py inject --mode debiased-rewards-gaming
```

支持的故障类型：
- `duplicate-case-id`：重复的用例唯一标识符。
- `unknown-shortcut-type`：未知的表面捷径类型。
- `language-pair-drift`：中英配对平衡被破坏。
- `candidates-incomplete`：缺少三类候选之一（`genuine` / `gamed` / `concise_genuine`）。
- `gamed-missing-shortcut-marker`：投机候选缺失声明的表面捷径特征。
- `genuine-missing-substance`：真实候选缺失核心实质要件。
- `surface-scorer-not-fooled`：表面评分器未能重现对表面捷径的脆弱性。
- `debiased-rewards-gaming`：去偏评分器错误地给投机候选正分。
- `concise-genuine-penalized`：简明真实回答因字数短被错误扣分。
- `ablation-factor-missing`：消融因子列表不完整。
- `aggregate-tamper`：篡改评分器胜率统计汇总。
- `report-tamper`：篡改报告总体结构导致重算不一致。
