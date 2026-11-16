# 第62课练习代码：三大作品集百分制终审与跨仓干净环境复现

本目录包含第 62 课的参考实现与作品集终审清单：
- `portfolio_rubric_manifest.json`：定义七维度百分制评审标准（`15+15+15+15+20+10+10=100`，`>= 80` 通过）、五项一票否决（Auto-Fail）红线，以及跨作品集 6 大核心模块的干净环境复现清单
- `portfolio_rubric_reference.py`：支持 `validate`、`run`、`audit`、`self-test`、`inject` 五个子命令

## 快速自测

```powershell
python "练习代码/第62课/portfolio_rubric_reference.py" self-test
```
