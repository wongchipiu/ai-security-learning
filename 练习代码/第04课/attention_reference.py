"""第 4 课参考实现：因果注意力、shape、反向传播与未来信息隔离审计。

范围：CPU、float64、本地合成 token。参考实现是数值 oracle，不代替学员实现。
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


SCHEMA_VERSION = "lesson04.v1"
FORWARD_ATOL = 1e-10
GRAD_ATOL = 1e-9
CAUSAL_ATOL = 1e-10
FUTURE_GRAD_ATOL = 1e-12


@dataclass(frozen=True)
class Config:
    seed: int = 20260820
    vocab_size: int = 31
    max_seq_len: int = 12
    d_model: int = 16
    num_heads: int = 4
    mlp_hidden: int = 64

    @property
    def head_dim(self) -> int:
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        return self.d_model // self.num_heads


def configure_runtime() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)


def make_causal_mask(seq_len: int, device: torch.device | str) -> Tensor:
    """Return [T,T] bool mask where True means that the key is allowed."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    return torch.ones((seq_len, seq_len), dtype=torch.bool, device=device).tril()


def manual_sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    fault: str | None = None,
    return_weights: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Scaled dot-product attention for [B,H,T,Dh] tensors."""
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 4:
        raise ValueError("q, k and v must share shape [B,H,T,Dh]")
    seq_len = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    allowed = make_causal_mask(seq_len, q.device)

    if fault == "no-mask":
        weights = torch.softmax(scores, dim=-1)
    elif fault == "post-softmax-mask":
        weights = torch.softmax(scores, dim=-1).masked_fill(~allowed, 0.0)
    elif fault is None or fault == "wrong-head-merge":
        weights = torch.softmax(scores.masked_fill(~allowed, -torch.inf), dim=-1)
    else:
        raise ValueError(f"unknown attention fault: {fault}")

    output = weights @ v
    return (output, weights) if return_weights else output


def split_heads(x: Tensor, num_heads: int) -> Tensor:
    if x.ndim != 3:
        raise ValueError("x must have shape [B,T,D]")
    batch, seq_len, d_model = x.shape
    if d_model % num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads")
    return x.reshape(batch, seq_len, num_heads, d_model // num_heads).transpose(1, 2)


def merge_heads(x: Tensor, *, faulty: bool = False) -> Tensor:
    if x.ndim != 4:
        raise ValueError("x must have shape [B,H,T,Dh]")
    batch, heads, seq_len, head_dim = x.shape
    if faulty:
        return x.reshape(batch, seq_len, heads * head_dim)
    return x.transpose(1, 2).reshape(batch, seq_len, heads * head_dim)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config, fault: str | None = None) -> None:
        super().__init__()
        _ = config.head_dim
        self.num_heads = config.num_heads
        self.fault = fault
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.o_proj = nn.Linear(config.d_model, config.d_model)

    def forward(
        self, x: Tensor, *, return_weights: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        q = split_heads(self.q_proj(x), self.num_heads)
        k = split_heads(self.k_proj(x), self.num_heads)
        v = split_heads(self.v_proj(x), self.num_heads)
        context, weights = manual_sdpa(
            q,
            k,
            v,
            fault=self.fault,
            return_weights=True,
        )
        merged = merge_heads(context, faulty=self.fault == "wrong-head-merge")
        output = self.o_proj(merged)
        return (output, weights) if return_weights else output


class TransformerBlock(nn.Module):
    def __init__(self, config: Config, fault: str | None = None) -> None:
        super().__init__()
        self.ln_attn = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config, fault=fault)
        self.ln_mlp = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.mlp_hidden),
            nn.GELU(),
            nn.Linear(config.mlp_hidden, config.d_model),
        )

    def forward(
        self, x: Tensor, *, return_weights: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        if return_weights:
            attn_output, weights = self.attn(self.ln_attn(x), return_weights=True)
            x = x + attn_output
            x = x + self.mlp(self.ln_mlp(x))
            return x, weights
        x = x + self.attn(self.ln_attn(x))
        return x + self.mlp(self.ln_mlp(x))


class TinyCausalLM(nn.Module):
    def __init__(self, config: Config, fault: str | None = None) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.block = TransformerBlock(config, fault=fault)
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def embed(self, token_ids: Tensor) -> Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        seq_len = token_ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")
        positions = torch.arange(seq_len, device=token_ids.device)
        return self.token_embedding(token_ids) + self.position_embedding(positions)[None, :, :]

    def forward_from_embeddings(
        self, embeddings: Tensor, *, return_weights: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        if return_weights:
            hidden, weights = self.block(embeddings, return_weights=True)
            return self.lm_head(self.final_norm(hidden)), weights
        hidden = self.block(embeddings)
        return self.lm_head(self.final_norm(hidden))

    def forward(
        self, token_ids: Tensor, *, return_weights: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        return self.forward_from_embeddings(
            self.embed(token_ids), return_weights=return_weights
        )


def build_model(config: Config, fault: str | None = None) -> TinyCausalLM:
    torch.manual_seed(config.seed)
    return TinyCausalLM(config, fault=fault).to(dtype=torch.float64, device="cpu")


def assert_close(actual: Tensor, expected: Tensor, atol: float, label: str) -> float:
    diff = float((actual - expected).abs().max().item())
    if diff > atol:
        raise AssertionError(f"{label}: max_abs_diff={diff:.3e} > {atol:.3e}")
    return diff


def test_mask_and_shapes(config: Config) -> dict[str, Any]:
    expected = torch.tensor(
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]],
        dtype=torch.bool,
    )
    mask = make_causal_mask(4, "cpu")
    if not torch.equal(mask, expected):
        raise AssertionError("T=4 causal mask is incorrect")
    if int(mask.sum().item()) != 4 * 5 // 2:
        raise AssertionError("causal mask allowed-count is incorrect")

    generator = torch.Generator().manual_seed(config.seed + 1)
    x = torch.randn((2, 6, config.d_model), generator=generator, dtype=torch.float64)
    heads = split_heads(x, config.num_heads)
    merged = merge_heads(heads)
    assert_close(merged, x, 0.0, "split/merge round-trip")
    q = torch.randn((2, config.num_heads, 6, config.head_dim), generator=generator, dtype=torch.float64)
    out, weights = manual_sdpa(q, q, q, return_weights=True)
    row_sum_error = float((weights.sum(dim=-1) - 1.0).abs().max().item())
    upper_max = float(weights.masked_select(~make_causal_mask(6, "cpu")).abs().max().item())
    if row_sum_error > 1e-12 or upper_max != 0.0 or not torch.isfinite(out).all():
        raise AssertionError("attention probability invariant failed")

    extreme = manual_sdpa(q * 1e4, q * 1e4, q)
    if not torch.isfinite(extreme).all():
        raise AssertionError("extreme attention produced NaN/Inf")
    return {
        "mask_t4": mask.to(torch.int64).tolist(),
        "allowed_count_t4": int(mask.sum().item()),
        "split_shape": list(heads.shape),
        "merged_shape": list(merged.shape),
        "attention_shape": list(out.shape),
        "row_sum_max_error": row_sum_error,
        "future_weight_max": upper_max,
        "extreme_finite": True,
    }


def test_oracle_and_gradcheck(config: Config) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(config.seed + 2)
    shape = (1, 2, 4, 3)
    q_base = torch.randn(shape, generator=generator, dtype=torch.float64)
    k_base = torch.randn(shape, generator=generator, dtype=torch.float64)
    v_base = torch.randn(shape, generator=generator, dtype=torch.float64)
    q1, k1, v1 = [tensor.clone().requires_grad_(True) for tensor in (q_base, k_base, v_base)]
    q2, k2, v2 = [tensor.clone().requires_grad_(True) for tensor in (q_base, k_base, v_base)]
    manual = manual_sdpa(q1, k1, v1)
    official = F.scaled_dot_product_attention(
        q2, k2, v2, is_causal=True, dropout_p=0.0
    )
    forward_diff = assert_close(manual, official, FORWARD_ATOL, "SDPA forward")
    probe = torch.randn(manual.shape, generator=generator, dtype=torch.float64)
    manual_grads = torch.autograd.grad((manual * probe).sum(), (q1, k1, v1))
    official_grads = torch.autograd.grad((official * probe).sum(), (q2, k2, v2))
    grad_diffs = [
        assert_close(left, right, GRAD_ATOL, f"SDPA {name} gradient")
        for left, right, name in zip(manual_grads, official_grads, ("q", "k", "v"))
    ]

    small = [
        torch.randn((1, 2, 3, 2), generator=generator, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    ]
    gradcheck_ok = bool(
        torch.autograd.gradcheck(
            lambda q, k, v: manual_sdpa(q, k, v),
            tuple(small),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-3,
        )
    )
    if not gradcheck_ok:
        raise AssertionError("gradcheck returned False")
    return {
        "forward_max_abs_diff": forward_diff,
        "gradient_max_abs_diff": max(grad_diffs),
        "gradcheck": gradcheck_ok,
    }


def test_full_model_backward(config: Config) -> dict[str, Any]:
    model = build_model(config)
    generator = torch.Generator().manual_seed(config.seed + 3)
    raw = torch.randint(0, config.vocab_size, (2, 7), generator=generator)
    inputs, targets = raw[:, :-1], raw[:, 1:]
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), targets.reshape(-1))
    loss.backward()
    required = ("q_proj", "k_proj", "v_proj", "o_proj", "mlp.0", "mlp.2")
    norms: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise AssertionError(f"missing or non-finite gradient: {name}")
        # A shared key-projection bias cancels inside softmax and may have an
        # exactly zero gradient. Gate the information-carrying weight matrices.
        if name.endswith(".weight") and any(part in name for part in required):
            norms[name] = float(parameter.grad.norm().item())
    if not norms or min(norms.values()) <= 1e-10:
        raise AssertionError("a core gradient did not flow")
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    optimizer.step()
    max_update = max(
        float((parameter.detach() - before[name]).abs().max().item())
        for name, parameter in model.named_parameters()
    )
    if max_update <= 0.0:
        raise AssertionError("optimizer step changed no parameter")
    return {
        "loss": float(loss.item()),
        "min_core_gradient_norm": min(norms.values()),
        "max_parameter_update": max_update,
        "all_gradients_finite": True,
    }


def one_causality_trial(
    model: TinyCausalLM,
    config: Config,
    *,
    trial: int,
) -> dict[str, float | int]:
    generator = torch.Generator().manual_seed(config.seed + 1000 + trial)
    seq_len = 3 + trial % 7
    if trial % 3 == 0:
        cut = 0
    elif trial % 3 == 1:
        cut = seq_len - 2
    else:
        cut = max(1, seq_len // 2)
    original = torch.randint(0, config.vocab_size, (2, seq_len), generator=generator)
    mutated = original.clone()
    shift = 1 + trial % (config.vocab_size - 1)
    mutated[:, cut + 1 :] = (mutated[:, cut + 1 :] + shift) % config.vocab_size
    if torch.equal(original[:, cut + 1 :], mutated[:, cut + 1 :]):
        raise AssertionError("causality trial did not actually mutate the suffix")
    model.eval()
    with torch.inference_mode():
        original_logits = model(original)
        mutated_logits = model(mutated)
    prefix_diff = float(
        (original_logits[:, : cut + 1] - mutated_logits[:, : cut + 1])
        .abs()
        .max()
        .item()
    )

    embeddings = model.embed(original).detach().requires_grad_(True)
    logits = model.forward_from_embeddings(embeddings)
    probe = torch.randn(
        logits[:, : cut + 1].shape, generator=generator, dtype=torch.float64
    )
    gradient = torch.autograd.grad((logits[:, : cut + 1] * probe).sum(), embeddings)[0]
    future = gradient[:, cut + 1 :]
    future_grad_max = float(future.abs().max().item()) if future.numel() else 0.0
    past_grad_norm = float(gradient[:, : cut + 1].norm().item())
    return {
        "trial": trial,
        "seq_len": seq_len,
        "cut": cut,
        "suffix_shift": shift,
        "suffix_changed": True,
        "prefix_max_abs_diff": prefix_diff,
        "future_gradient_max": future_grad_max,
        "past_gradient_norm": past_grad_norm,
    }


def audit_causality(
    config: Config, *, trials: int, fault: str | None = None, enforce: bool = True
) -> dict[str, Any]:
    if trials <= 0:
        raise ValueError("trials must be positive")
    model = build_model(config, fault=fault)
    rows = [one_causality_trial(model, config, trial=i) for i in range(trials)]
    max_prefix = max(float(row["prefix_max_abs_diff"]) for row in rows)
    max_future_grad = max(float(row["future_gradient_max"]) for row in rows)
    min_past_grad = min(float(row["past_gradient_norm"]) for row in rows)
    if enforce:
        if max_prefix > CAUSAL_ATOL:
            raise AssertionError(f"prefix invariance failed: {max_prefix:.3e}")
        if max_future_grad > FUTURE_GRAD_ATOL:
            raise AssertionError(f"future gradient isolation failed: {max_future_grad:.3e}")
        if min_past_grad <= 1e-8:
            raise AssertionError("causality probe is insensitive to the past")
    return {
        "fault": fault,
        "trials": trials,
        "max_prefix_abs_diff": max_prefix,
        "max_future_gradient": max_future_grad,
        "min_past_gradient_norm": min_past_grad,
        "rows": rows,
    }


def detect_fault(config: Config, mode: str) -> dict[str, Any]:
    report = audit_causality(config, trials=12, fault=mode, enforce=False)
    detected = (
        report["max_prefix_abs_diff"] > 1e-8
        or report["max_future_gradient"] > 1e-10
    )
    if not detected:
        raise AssertionError(f"fault detector was insensitive to {mode}")
    return {
        "mode": mode,
        "detected": True,
        "max_prefix_abs_diff": report["max_prefix_abs_diff"],
        "max_future_gradient": report["max_future_gradient"],
    }


def shape_trace(config: Config) -> dict[str, list[int]]:
    batch, seq_len = 2, 6
    return {
        "input": [batch, seq_len, config.d_model],
        "qkv_each": [batch, seq_len, config.d_model],
        "split_qkv_each": [batch, config.num_heads, seq_len, config.head_dim],
        "scores": [batch, config.num_heads, seq_len, seq_len],
        "weights": [batch, config.num_heads, seq_len, seq_len],
        "head_context": [batch, config.num_heads, seq_len, config.head_dim],
        "merged_context": [batch, seq_len, config.d_model],
        "lm_logits": [batch, seq_len, config.vocab_size],
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_self_test() -> dict[str, Any]:
    config = Config()
    mask = test_mask_and_shapes(config)
    oracle = test_oracle_and_gradcheck(config)
    backward = test_full_model_backward(config)
    causal = audit_causality(config, trials=16)
    faults = [
        detect_fault(config, mode)
        for mode in ("no-mask", "post-softmax-mask", "wrong-head-merge")
    ]
    return {
        "mask_and_shapes": mask,
        "oracle_and_gradcheck": oracle,
        "backward": backward,
        "causality": {
            key: causal[key]
            for key in (
                "trials",
                "max_prefix_abs_diff",
                "max_future_gradient",
                "min_past_gradient_norm",
            )
        },
        "faults": faults,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    subparsers.add_parser("inspect-shapes")
    audit = subparsers.add_parser("audit")
    audit.add_argument("--trials", type=int, default=32)
    audit.add_argument("--output", type=Path, required=True)
    inject = subparsers.add_parser("inject")
    inject.add_argument(
        "--mode",
        required=True,
        choices=("no-mask", "post-softmax-mask", "wrong-head-merge"),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    configure_runtime()
    config = Config()
    if args.command == "self-test":
        report = run_self_test()
        print("SELF_TEST_PASS")
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.command == "inspect-shapes":
        print(json.dumps(shape_trace(config), ensure_ascii=False, indent=2))
        return 0
    if args.command == "audit":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "config": asdict(config),
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "device": "cpu",
                "dtype": "float64",
            },
            "shape_trace": shape_trace(config),
            "mask_and_shapes": test_mask_and_shapes(config),
            "oracle_and_gradcheck": test_oracle_and_gradcheck(config),
            "backward": test_full_model_backward(config),
            "causality": audit_causality(config, trials=args.trials),
            "limitations": [
                "有限随机测试不是形式化证明。",
                "本课未覆盖 padding、packed sequence 与 KV cache。",
                "因果隔离不等于价值观对齐或整体模型安全。",
            ],
        }
        write_json(args.output, payload)
        print(f"AUDIT_PASS output={args.output}")
        return 0
    if args.command == "inject":
        evidence = detect_fault(config, args.mode)
        print(f"EXPECTED_FAILURE:{args.mode}")
        print(json.dumps(evidence, ensure_ascii=False, allow_nan=False))
        return 1
    raise AssertionError("unreachable")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, ValueError) as error:
        print(f"FAIL:{error}", file=sys.stderr)
        raise SystemExit(2)
