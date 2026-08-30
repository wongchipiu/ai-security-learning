# 第 2 课练习代码

本目录只使用本地合成数据。先按[第 2 课讲义](../../课程/第02课_PyTorch训练循环与Checkpoint.md)独立写一版；卡住 20 分钟后，再按函数查看 `train_mlp_reference.py`。

## 一次性准备

```powershell
cd "D:\Users\bruce01.huang\Documents\AI安全\练习代码\第02课"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_environment.py
```

## 参考实现验收命令

```powershell
.\.venv\Scripts\python.exe train_mlp_reference.py train --steps 80 --checkpoint artifacts\step80.pt
.\.venv\Scripts\python.exe train_mlp_reference.py verify --checkpoint artifacts\step80.pt
.\.venv\Scripts\python.exe train_mlp_reference.py resume --checkpoint-in artifacts\step80.pt --additional-steps 40 --checkpoint-out artifacts\step120.pt
.\.venv\Scripts\python.exe train_mlp_reference.py verify --checkpoint artifacts\step120.pt
.\.venv\Scripts\python.exe train_mlp_reference.py audit --checkpoint artifacts\step120.pt
```

预期失败：

```powershell
.\.venv\Scripts\python.exe train_mlp_reference.py train --steps 5 --checkpoint artifacts\should_not_exist.pt --inject-failure skip-zero-grad
```

只加载本目录中由你自己运行代码生成的 checkpoint。不要把来源不明的 `.pt` 文件传给练习脚本。

