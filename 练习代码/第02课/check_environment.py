"""第 2 课环境检查；除 PyTorch 外不依赖第三方包。"""

from __future__ import annotations

import os
import platform
import sys


def main() -> int:
    print(f"PYTHON_VERSION={platform.python_version()}")
    print(f"PYTHON_EXECUTABLE={sys.executable}")
    print(f"PLATFORM={platform.platform()}")
    print(f"PYTHONHOME={os.environ.get('PYTHONHOME', '<unset>')}")

    try:
        import torch
    except Exception as exc:  # 保留原始异常类型，方便排查环境。
        print(f"PYTORCH_STATUS=NOT_READY")
        print(f"PYTORCH_ERROR={type(exc).__name__}: {exc}")
        print("NEXT_STEP=Install requirements.txt in an isolated virtual environment.")
        return 2

    version_core = torch.__version__.split("+", maxsplit=1)[0]
    version_parts = tuple(int(part) for part in version_core.split(".")[:2])
    print(f"TORCH_VERSION={torch.__version__}")
    print(f"CUDA_AVAILABLE={torch.cuda.is_available()}")
    print("LESSON_DEVICE=cpu")

    if version_parts < (2, 10):
        print("PYTORCH_STATUS=VERSION_TOO_OLD")
        return 3

    probe = torch.tensor([[1.0, 2.0]]) @ torch.tensor([[3.0], [4.0]])
    if probe.item() != 11.0:
        print("PYTORCH_STATUS=TENSOR_CHECK_FAILED")
        return 4

    print("PYTORCH_STATUS=READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

