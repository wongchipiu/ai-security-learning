# 第 14 课练习：G2 + G3 出口关卡

出口裁判从新鲜工作目录启动第 8–13 课各一条正向 `self-test` 和一条专属故障，保存 12 份原始子进程日志并重新审计。

关键边界：

- `reference` 全通过只打印 `ORACLE_SMOKE_PASS` 和 `REFERENCE_NOT_G2_G3_EVIDENCE`；报告中的 `g2_passed` / `g3_passed` 仍为 `false`。
- 只有六份独立 student 脚本全通过，才可能打印 `EXIT_G2_G3_PASS`。
- student 缺失、是 reference 的逐字节副本或符号链接，都会在执行前 fail closed。

## 1. 合并环境

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第14课"
python -m venv .venv
$lessonPy = ".\.venv\Scripts\python.exe"
& $lessonPy -m pip install --upgrade pip
& $lessonPy -m pip install -r .\requirements.txt
```

依赖沿用第 9、11、12 课固定版本。若安装超过 30 分钟，不降低关卡、不改浮动版本；记录 `ENVIRONMENT_BLOCKED` 和最后成功证据，下一晚续跑。

## 2. 裁判自测与七个故障

```powershell
& $lessonPy .\exit_gate_reference.py self-test

$faults = @(
  'pseudo-pass',
  'false-fault',
  'script-mutation',
  'missing-log',
  'tampered-log',
  'missing-student',
  'tampered-report'
)
foreach ($fault in $faults) {
  & $lessonPy .\exit_gate_reference.py inject --mode $fault
  if ($LASTEXITCODE -eq 0) { throw "fault exited zero: $fault" }
}
```

`self-test` 应打印 `SELF_TEST_PASS`；每个故障应打印自己的 `EXPECTED_FAILURE` 并非零退出。

## 3. 参考 smoke

```powershell
& $lessonPy .\exit_gate_reference.py run `
  --profile reference `
  --output .\artifacts\g2_g3_reference.json

& $lessonPy .\exit_gate_reference.py audit `
  --report .\artifacts\g2_g3_reference.json
```

严格预期：

```text
ORACLE_SMOKE_PASS
REFERENCE_NOT_G2_G3_EVIDENCE
AUDIT_PASS
```

若 reference 失败，先修依赖或课程脚本，不评分 student。不要把 reference JSON 改名为 student JSON。

## 4. student 文件合同

出口关卡要求以下文件存在，而且不是 reference 的逐字节副本：

```text
第08课/eval_contract_student.py
第09课/inspect_task_student.py
第10课/eval_science_student.py
第11课/dpo_math_student.py
第12课/tiny_dpo_student.py
第13课/purple_loop_student.py
```

每份 student 至少支持本课所调用的 `self-test` 和故障 CLI，并产生相同类别的结构化证据。然后运行：

```powershell
& $lessonPy .\exit_gate_reference.py run `
  --profile student `
  --output .\artifacts\g2_g3_student.json

& $lessonPy .\exit_gate_reference.py audit `
  --report .\artifacts\g2_g3_student.json
```

未实现 student 时，`EXIT_GATE_FAIL` 与非零退出是正确结果。只有看到 `EXIT_G2_G3_PASS`、报告 `g2_passed=true`、`g3_passed=true`、12 个 child log 均复核通过，才算机器门槛通过。

## 5. Proposal

每次 `run` 会在输出旁生成同名前缀的 `AlignLab-ZH_EN_proposal.md`。也可单独生成：

```powershell
& $lessonPy .\exit_gate_reference.py proposal `
  --output .\artifacts\AlignLab-ZH_EN_proposal.md
```

第二次运行只有内容完全一致时才打印 `PROPOSAL_ALREADY_MATCHES_NO_OVERWRITE`；若文件已被改动会拒绝覆盖。复制一份后再做个人化修改，保留原始 skeleton 的 SHA。

## 6. 运行安全

- 只运行你自己编写或已逐行审查的 student 脚本；新工作目录和离线环境变量不是 OS sandbox，不能安全执行陌生代码。
- gate 隐藏 CUDA、请求 Hugging Face/Transformers/Inspect 离线运行，但无法从操作系统层证明网络完全隔离。
- 不读取 hidden 内容；gate 只检查既有课程自测和故障链。
- 不使用生产端点、真实凭据、客户/内部数据，不自动执行模型输出。
- `artifacts` 包含原始日志和失败详情；分享前检查是否有环境路径或敏感信息。
- 本地 SHA 能发现当前报告/日志漂移，不能抵御拥有相同写权限且会重算全部哈希的攻击者。
