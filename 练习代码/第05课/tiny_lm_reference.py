"""第 5 课参考实现：Tiny causal LM、单批次过拟合与可信故障诊断。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


SCHEMA_VERSION = "lesson05.v1"


@dataclass(frozen=True)
class Config:
    seed: int = 20260821
    data_seed: int = 20260822
    vocab_size: int = 32
    batch_size: int = 8
    context_length: int = 16
    d_model: int = 48
    num_layers: int = 2
    num_heads: int = 4
    mlp_hidden: int = 192
    dropout: float = 0.1
    learning_rate: float = 3e-3
    grad_clip: float = 1.0
    log_every: int = 10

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


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        _ = config.head_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.output = nn.Linear(config.d_model, config.d_model)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, d_model = x.shape
        qkv = self.qkv(x).reshape(
            batch, seq_len, 3, self.num_heads, self.head_dim
        )
        q, k, v = qkv.unbind(dim=2)
        q, k, v = [tensor.transpose(1, 2) for tensor in (q, k, v)]
        context = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        merged = context.transpose(1, 2).reshape(batch, seq_len, d_model)
        return self.output(merged)


class TransformerBlock(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.ln_attn = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln_mlp = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.mlp_hidden),
            nn.GELU(),
            nn.Linear(config.mlp_hidden, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln_attn(x))
        return x + self.mlp(self.ln_mlp(x))


class TinyCausalLM(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2 or input_ids.shape[1] > self.config.context_length:
            raise ValueError("input_ids must have shape [B,T<=context_length]")
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)[None]
        for block in self.blocks:
            hidden = block(hidden)
        return self.lm_head(self.final_norm(hidden))


def build_model(config: Config) -> TinyCausalLM:
    torch.manual_seed(config.seed)
    return TinyCausalLM(config).to("cpu")


def build_optimizer(
    model: nn.Module, config: Config, *, learning_rate: float | None = None
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate if learning_rate is None else learning_rate,
        weight_decay=0.0,
    )


def tensor_sha256(tensor: Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    payload = {
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "values": contiguous.tolist(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_fixed_batch(config: Config) -> tuple[Tensor, Tensor, Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(config.data_seed)
    raw = torch.randint(
        0,
        config.vocab_size,
        (config.batch_size, config.context_length + 1),
        generator=generator,
        dtype=torch.long,
    )
    raw[:, 0] = torch.arange(config.batch_size, dtype=torch.long)
    return raw, raw[:, :-1].clone(), raw[:, 1:].clone()


def audit_batch_alignment(
    raw: Tensor, input_ids: Tensor, target_ids: Tensor, config: Config
) -> dict[str, Any]:
    expected_shape = (config.batch_size, config.context_length)
    if tuple(input_ids.shape) != expected_shape or tuple(target_ids.shape) != expected_shape:
        raise AssertionError("DATA_ALIGNMENT_ERROR:shape")
    if input_ids.dtype != torch.long or target_ids.dtype != torch.long:
        raise AssertionError("DATA_ALIGNMENT_ERROR:dtype")
    if int(input_ids.min()) < 0 or int(target_ids.min()) < 0:
        raise AssertionError("DATA_ALIGNMENT_ERROR:negative-token")
    if int(input_ids.max()) >= config.vocab_size or int(target_ids.max()) >= config.vocab_size:
        raise AssertionError("DATA_ALIGNMENT_ERROR:token-range")
    if not torch.equal(input_ids, raw[:, :-1]):
        raise AssertionError("DATA_ALIGNMENT_ERROR:input-shift")
    if not torch.equal(target_ids, raw[:, 1:]):
        raise AssertionError("DATA_ALIGNMENT_ERROR:target-shift")
    if not torch.equal(input_ids[:, 1:], target_ids[:, :-1]):
        raise AssertionError("DATA_ALIGNMENT_ERROR:overlap")
    return {
        "shape": list(input_ids.shape),
        "dtype": str(input_ids.dtype),
        "token_min": int(torch.minimum(input_ids.min(), target_ids.min()).item()),
        "token_max": int(torch.maximum(input_ids.max(), target_ids.max()).item()),
        "raw_sha256": tensor_sha256(raw),
        "shift_ok": True,
    }


def evaluate(
    model: nn.Module, input_ids: Tensor, target_ids: Tensor
) -> dict[str, float | bool]:
    previous_mode = model.training
    model.eval()
    with torch.inference_mode():
        logits = model(input_ids)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("NUMERIC_UNSTABLE:non-finite-eval-logit")
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError("NUMERIC_UNSTABLE:non-finite-eval-loss")
        accuracy = (logits.argmax(dim=-1) == target_ids).to(torch.float64).mean()
        max_abs_logit = logits.abs().max()
    model.train(previous_mode)
    return {
        "loss": float(loss.item()),
        "token_accuracy": float(accuracy.item()),
        "max_abs_logit": float(max_abs_logit.item()),
        "all_finite": True,
    }


def total_norm(parameters: list[Tensor]) -> float:
    squared = sum(float(parameter.detach().pow(2).sum().item()) for parameter in parameters)
    return math.sqrt(squared)


def train_one_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    input_ids: Tensor,
    target_ids: Tensor,
    config: Config,
) -> dict[str, float | bool]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise AssertionError("zero_grad(set_to_none=True) did not clear gradients")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    before = [parameter.detach().clone() for parameter in parameters]
    before_norm = total_norm(parameters)
    logits = model(input_ids)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("NUMERIC_UNSTABLE:non-finite-logit")
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1))
    if not torch.isfinite(loss):
        raise FloatingPointError("NUMERIC_UNSTABLE:non-finite-loss")
    loss.backward()
    if any(parameter.grad is None for parameter in parameters):
        raise AssertionError("a trainable parameter has no gradient")
    if not all(torch.isfinite(parameter.grad).all() for parameter in parameters):
        raise FloatingPointError("NUMERIC_UNSTABLE:non-finite-gradient")
    preclip_grad_norm = torch.nn.utils.clip_grad_norm_(
        parameters, config.grad_clip, error_if_nonfinite=True
    )
    optimizer.step()
    after_norm = total_norm(parameters)
    update_norm = math.sqrt(
        sum(
            float((parameter.detach() - old).pow(2).sum().item())
            for parameter, old in zip(parameters, before)
        )
    )
    max_parameter_update = max(
        float((parameter.detach() - old).abs().max().item())
        for parameter, old in zip(parameters, before)
    )
    update_ratio = update_norm / max(before_norm, 1e-12)
    parameter_norm_ratio = after_norm / max(before_norm, 1e-12)
    finite = all(torch.isfinite(parameter).all() for parameter in parameters)
    return {
        "train_loss": float(loss.item()),
        "preclip_grad_norm": float(preclip_grad_norm.item()),
        "parameter_norm": after_norm,
        "parameter_norm_ratio": parameter_norm_ratio,
        "update_ratio": update_ratio,
        "update_norm": update_norm,
        "max_parameter_update": max_parameter_update,
        "max_abs_logit": float(logits.detach().abs().max().item()),
        "all_finite": bool(finite),
    }


def instability_reasons(step_metrics: dict[str, float | bool]) -> list[str]:
    reasons: list[str] = []
    if not bool(step_metrics["all_finite"]):
        reasons.append("non-finite-parameter")
    for key in ("train_loss", "preclip_grad_norm", "parameter_norm", "max_abs_logit"):
        if not math.isfinite(float(step_metrics[key])):
            reasons.append(f"non-finite-{key}")
    if float(step_metrics["update_ratio"]) > 10.0:
        reasons.append("update-ratio>10")
    if float(step_metrics["parameter_norm_ratio"]) > 100.0:
        reasons.append("parameter-norm-ratio>100")
    if float(step_metrics["max_abs_logit"]) > 1e4:
        reasons.append("max-logit>1e4")
    return reasons


def test_nonfinite_logit_gate(
    config: Config, input_ids: Tensor, targets: Tensor
) -> dict[str, Any]:
    class NonFiniteLogitModel(nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(vocab_size))

        def forward(self, token_ids: Tensor) -> Tensor:
            finite = self.bias.view(1, 1, -1).expand(
                token_ids.shape[0], token_ids.shape[1], -1
            )
            extra_non_target = torch.full(
                (*token_ids.shape, 1), -torch.inf, dtype=finite.dtype
            )
            return torch.cat((finite, extra_non_target), dim=-1)

    model = NonFiniteLogitModel(config.vocab_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    before = model.bias.detach().clone()
    try:
        train_one_step(model, optimizer, input_ids, targets, config)
    except FloatingPointError as error:
        if str(error) != "NUMERIC_UNSTABLE:non-finite-logit":
            raise
    else:
        raise AssertionError("non-finite logits were accepted")
    if not torch.equal(before, model.bias.detach()):
        raise AssertionError("optimizer updated parameters before rejecting non-finite logits")
    return {
        "error_code": "NUMERIC_UNSTABLE:non-finite-logit",
        "parameter_unchanged": True,
        "optimizer_steps": 0,
    }


def test_primitives(config: Config) -> dict[str, Any]:
    raw, input_ids, targets = make_fixed_batch(config)
    contract = audit_batch_alignment(raw, input_ids, targets, config)
    model = build_model(config)
    model.eval()
    logits = model(input_ids)
    if tuple(logits.shape) != (config.batch_size, config.context_length, config.vocab_size):
        raise AssertionError("logits shape is incorrect")
    if not torch.isfinite(logits).all():
        raise AssertionError("logits contain NaN/Inf")
    library_ce = F.cross_entropy(logits.reshape(-1, config.vocab_size), targets.reshape(-1))
    manual_ce = -F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).mean()
    ce_diff = float((library_ce - manual_ce).abs().item())
    if ce_diff > 1e-6:
        raise AssertionError("manual CE disagrees with F.cross_entropy")
    expected = math.log(config.vocab_size)
    if abs(float(library_ce.item()) - expected) > 0.35:
        raise AssertionError("initial CE is implausibly far from log(vocab_size)")

    causal_diffs: dict[str, float] = {}
    for cut in (0, config.context_length // 2, config.context_length - 2):
        changed = input_ids.clone()
        changed[:, cut + 1 :] = (changed[:, cut + 1 :] + 1) % config.vocab_size
        with torch.inference_mode():
            left, right = model(input_ids), model(changed)
        diff = float((left[:, : cut + 1] - right[:, : cut + 1]).abs().max().item())
        if diff > 1e-6:
            raise AssertionError(f"prefix invariance failed at cut={cut}")
        causal_diffs[str(cut)] = diff

    optimizer = build_optimizer(model, config)
    metrics = train_one_step(model, optimizer, input_ids, targets, config)
    if instability_reasons(metrics):
        raise AssertionError("normal one-step training was marked unstable")
    if float(metrics["update_norm"]) <= 0.0 or float(metrics["max_parameter_update"]) <= 0.0:
        raise AssertionError("normal optimizer step changed no parameter")
    nonfinite_gate = test_nonfinite_logit_gate(config, input_ids, targets)
    return {
        "data_contract": contract,
        "initial_ce": float(library_ce.item()),
        "log_vocab_size": expected,
        "manual_ce_abs_diff": ce_diff,
        "causal_prefix_max_diff_by_cut": causal_diffs,
        "one_step": metrics,
        "nonfinite_logit_gate": nonfinite_gate,
    }


def run_training(config: Config, *, steps: int) -> dict[str, Any]:
    if steps <= 0:
        raise ValueError("steps must be positive")
    raw, input_ids, targets = make_fixed_batch(config)
    contract = audit_batch_alignment(raw, input_ids, targets, config)
    model = build_model(config)
    optimizer = build_optimizer(model, config)
    initial = evaluate(model, input_ids, targets)
    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "train_loss": None,
            "eval_loss": initial["loss"],
            "eval_token_accuracy": initial["token_accuracy"],
            "preclip_grad_norm": None,
            "parameter_norm": total_norm(list(model.parameters())),
            "update_ratio": None,
            "max_abs_logit": initial["max_abs_logit"],
            "learning_rate": config.learning_rate,
            "all_finite": initial["all_finite"],
        }
    ]
    latest: dict[str, float | bool] | None = None
    for step in range(1, steps + 1):
        latest = train_one_step(model, optimizer, input_ids, targets, config)
        reasons = instability_reasons(latest)
        if reasons:
            raise FloatingPointError(f"NUMERIC_UNSTABLE:step={step}:{','.join(reasons)}")
        if step % config.log_every == 0 or step == steps:
            current = evaluate(model, input_ids, targets)
            history.append(
                {
                    "step": step,
                    "train_loss": latest["train_loss"],
                    "eval_loss": current["loss"],
                    "eval_token_accuracy": current["token_accuracy"],
                    "preclip_grad_norm": latest["preclip_grad_norm"],
                    "parameter_norm": latest["parameter_norm"],
                    "update_ratio": latest["update_ratio"],
                    "max_abs_logit": current["max_abs_logit"],
                    "learning_rate": config.learning_rate,
                    "all_finite": latest["all_finite"],
                }
            )
    final = evaluate(model, input_ids, targets)
    passed = (
        final["loss"] <= 0.05
        and final["token_accuracy"] >= 0.99
        and final["loss"] <= initial["loss"] * 0.02
    )
    return {
        "steps": steps,
        "data_contract": contract,
        "initial": initial,
        "final": final,
        "history": history,
        "overfit_gate": {
            "loss_at_most_0_05": final["loss"] <= 0.05,
            "accuracy_at_least_0_99": final["token_accuracy"] >= 0.99,
            "loss_below_two_percent_initial": final["loss"] <= initial["loss"] * 0.02,
            "passed": passed,
        },
        "claim_boundary": "sanity_batch only; this is not validation, generalization, or safety evidence",
    }


def train_steps(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    input_ids: Tensor,
    targets: Tensor,
    config: Config,
    steps: int,
) -> list[float]:
    losses: list[float] = []
    for _ in range(steps):
        metrics = train_one_step(model, optimizer, input_ids, targets, config)
        reasons = instability_reasons(metrics)
        if reasons:
            raise FloatingPointError(f"NUMERIC_UNSTABLE:{','.join(reasons)}")
        losses.append(float(metrics["train_loss"]))
    return losses


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: Config,
    *,
    step: int,
    raw: Tensor,
) -> dict[str, Any]:
    config_dict = asdict(config)
    return {
        "format_version": 1,
        "step": step,
        "config": config_dict,
        "config_sha256": canonical_sha256(config_dict),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "batch_tokens": raw,
        "data_sha256": tensor_sha256(raw),
        "torch_version": str(torch.__version__),
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: Config,
    raw: Tensor,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("CHECKPOINT_FORMAT_UNSUPPORTED")
    config_dict = asdict(config)
    if checkpoint.get("config_sha256") != canonical_sha256(config_dict):
        raise ValueError("CHECKPOINT_CONFIG_MISMATCH")
    if checkpoint.get("data_sha256") != tensor_sha256(raw):
        raise ValueError("CHECKPOINT_DATA_MISMATCH")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    return checkpoint


def recursive_max_diff(left: Any, right: Any) -> float:
    if isinstance(left, Tensor) and isinstance(right, Tensor):
        if left.shape != right.shape:
            return math.inf
        if left.numel() == 0:
            return 0.0
        return float((left.to(torch.float64) - right.to(torch.float64)).abs().max().item())
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return math.inf
        return max((recursive_max_diff(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return math.inf
        return max((recursive_max_diff(a, b) for a, b in zip(left, right)), default=0.0)
    return 0.0 if left == right else math.inf


def test_checkpoint_rejections(config: Config, directory: Path) -> dict[str, Any]:
    raw, _, _ = make_fixed_batch(config)
    source_model = build_model(config)
    source_optimizer = build_optimizer(source_model, config)
    valid = checkpoint_payload(
        source_model,
        source_optimizer,
        config,
        step=0,
        raw=raw,
    )
    cases = (
        ("format_version", 99, "CHECKPOINT_FORMAT_UNSUPPORTED"),
        ("config_sha256", "0" * 64, "CHECKPOINT_CONFIG_MISMATCH"),
        ("data_sha256", "0" * 64, "CHECKPOINT_DATA_MISMATCH"),
    )
    results: dict[str, Any] = {}
    for field, bad_value, expected_code in cases:
        corrupted = dict(valid)
        corrupted[field] = bad_value
        path = directory / f"bad_{field}.pt"
        save_checkpoint(path, corrupted)
        candidate_model = build_model(config)
        candidate_optimizer = build_optimizer(candidate_model, config)
        model_before = {
            name: tensor.detach().clone()
            for name, tensor in candidate_model.state_dict().items()
        }
        optimizer_before = candidate_optimizer.state_dict()
        try:
            load_checkpoint(
                path,
                candidate_model,
                candidate_optimizer,
                config,
                raw,
            )
        except ValueError as error:
            if str(error) != expected_code:
                raise AssertionError(
                    f"{field} returned {error}, expected {expected_code}"
                ) from error
        else:
            raise AssertionError(f"corrupted checkpoint field was accepted: {field}")
        if recursive_max_diff(model_before, candidate_model.state_dict()) != 0.0:
            raise AssertionError(f"model changed before rejecting {field}")
        if recursive_max_diff(optimizer_before, candidate_optimizer.state_dict()) != 0.0:
            raise AssertionError(f"optimizer changed before rejecting {field}")
        results[field] = {
            "error_code": expected_code,
            "state_unchanged": True,
        }
    return results


def compare_resume(
    config: Config,
    *,
    split_step: int,
    tail_steps: int,
    checkpoint_path: Path,
    model_only_fault: bool = False,
) -> dict[str, Any]:
    raw, inputs, targets = make_fixed_batch(config)
    model_a = build_model(config)
    optimizer_a = build_optimizer(model_a, config)
    train_steps(model_a, optimizer_a, inputs, targets, config, split_step)
    payload = checkpoint_payload(
        model_a,
        optimizer_a,
        config,
        step=split_step,
        raw=raw,
    )
    save_checkpoint(checkpoint_path, payload)
    losses_a = train_steps(model_a, optimizer_a, inputs, targets, config, tail_steps)
    rng_a = torch.get_rng_state().clone()

    model_b = build_model(config)
    optimizer_b = build_optimizer(model_b, config)
    if model_only_fault:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model_b.load_state_dict(checkpoint["model_state_dict"])
        restored_step = int(checkpoint["step"])
    else:
        checkpoint = load_checkpoint(checkpoint_path, model_b, optimizer_b, config, raw)
        restored_step = int(checkpoint["step"])
    losses_b = train_steps(model_b, optimizer_b, inputs, targets, config, tail_steps)
    rng_b = torch.get_rng_state().clone()

    parameter_diff = recursive_max_diff(model_a.state_dict(), model_b.state_dict())
    optimizer_diff = recursive_max_diff(optimizer_a.state_dict(), optimizer_b.state_dict())
    loss_diff = max(abs(a - b) for a, b in zip(losses_a, losses_b))
    rng_equal = bool(torch.equal(rng_a, rng_b))
    equivalent = (
        parameter_diff <= 1e-7
        and optimizer_diff <= 1e-7
        and loss_diff <= 1e-8
        and rng_equal
        and restored_step + tail_steps == split_step + tail_steps
    )
    return {
        "split_step": split_step,
        "tail_steps": tail_steps,
        "restored_step": restored_step,
        "final_step": restored_step + tail_steps,
        "parameter_max_abs_diff": parameter_diff,
        "optimizer_state_max_abs_diff": optimizer_diff,
        "tail_loss_max_abs_diff": loss_diff,
        "rng_state_equal": rng_equal,
        "equivalent": equivalent,
        "model_only_fault": model_only_fault,
    }


def detect_fault(config: Config, mode: str) -> dict[str, Any]:
    if mode == "target-leak":
        raw, _, targets = make_fixed_batch(config)
        leaked_inputs = raw[:, 1:].clone()
        try:
            audit_batch_alignment(raw, leaked_inputs, targets, config)
        except AssertionError as error:
            return {
                "mode": mode,
                "detected": True,
                "error_code": "DATA_ALIGNMENT_ERROR",
                "error": str(error),
                "optimizer_steps": 0,
            }
        raise AssertionError("target leak was not detected")

    if mode == "high-lr":
        raw, inputs, targets = make_fixed_batch(config)
        audit_batch_alignment(raw, inputs, targets, config)
        model = build_model(config)
        optimizer = build_optimizer(model, config, learning_rate=1000.0)
        for step in range(1, 21):
            metrics = train_one_step(model, optimizer, inputs, targets, config)
            reasons = instability_reasons(metrics)
            if reasons:
                return {
                    "mode": mode,
                    "detected": True,
                    "error_code": "NUMERIC_UNSTABLE",
                    "first_bad_step": step,
                    "reasons": reasons,
                    "metrics": metrics,
                }
        raise AssertionError("high learning rate was not detected within 20 steps")

    if mode == "model-only-resume":
        with tempfile.TemporaryDirectory(prefix="lesson05_fault_") as temporary:
            report = compare_resume(
                config,
                split_step=20,
                tail_steps=8,
                checkpoint_path=Path(temporary) / "resume.pt",
                model_only_fault=True,
            )
        diverged = (
            report["parameter_max_abs_diff"] > 1e-4
            or report["optimizer_state_max_abs_diff"] > 1e-4
            or not report["rng_state_equal"]
        )
        if not diverged:
            raise AssertionError("incomplete resume was not detected")
        report.update(
            {
                "mode": mode,
                "detected": True,
                "error_code": "RESUME_STATE_INCOMPLETE",
            }
        )
        return report
    raise ValueError(f"unknown fault: {mode}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def base_report(config: Config) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "config": asdict(config),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "dtype": "float32",
        },
    }


def run_self_test() -> dict[str, Any]:
    config = Config()
    primitives = test_primitives(config)
    training = run_training(config, steps=600)
    if not training["overfit_gate"]["passed"]:
        raise AssertionError("single-batch overfit gate failed")
    with tempfile.TemporaryDirectory(prefix="lesson05_selftest_") as temporary:
        directory = Path(temporary)
        resume = compare_resume(
            config,
            split_step=30,
            tail_steps=8,
            checkpoint_path=directory / "resume.pt",
        )
        checkpoint_rejections = test_checkpoint_rejections(config, directory)
    if not resume["equivalent"]:
        raise AssertionError("complete checkpoint did not reproduce the trajectory")
    faults = [
        detect_fault(config, mode)
        for mode in ("high-lr", "target-leak", "model-only-resume")
    ]
    return {
        "primitives": primitives,
        "training_summary": {
            "steps": training["steps"],
            "initial": training["initial"],
            "final": training["final"],
            "overfit_gate": training["overfit_gate"],
        },
        "resume": resume,
        "checkpoint_rejections": checkpoint_rejections,
        "faults": faults,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    train = subparsers.add_parser("train")
    train.add_argument("--steps", type=int, default=600)
    train.add_argument("--output", type=Path, required=True)
    resume = subparsers.add_parser("resume-test")
    resume.add_argument("--split-step", type=int, default=100)
    resume.add_argument("--tail-steps", type=int, default=15)
    resume.add_argument("--checkpoint", type=Path, required=True)
    resume.add_argument("--output", type=Path, required=True)
    inject = subparsers.add_parser("inject")
    inject.add_argument(
        "--mode", required=True, choices=("high-lr", "target-leak", "model-only-resume")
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
    if args.command == "train":
        payload = base_report(config)
        payload["training"] = run_training(config, steps=args.steps)
        if not payload["training"]["overfit_gate"]["passed"]:
            raise AssertionError("single-batch overfit gate failed")
        payload["limitations"] = [
            "single-batch overfit only checks pipeline connectivity, not generalization.",
            "causal forward tests do not prove train/test data are uncontaminated.",
            "training reliability does not imply model safety.",
        ]
        write_json(args.output, payload)
        print(f"TRAIN_PASS output={args.output}")
        return 0
    if args.command == "resume-test":
        payload = base_report(config)
        payload["resume"] = compare_resume(
            config,
            split_step=args.split_step,
            tail_steps=args.tail_steps,
            checkpoint_path=args.checkpoint,
        )
        if not payload["resume"]["equivalent"]:
            raise AssertionError("checkpoint resume trajectory diverged")
        write_json(args.output, payload)
        print(f"RESUME_PASS output={args.output}")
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
    except (AssertionError, FloatingPointError, ValueError) as error:
        print(f"FAIL:{error}", file=sys.stderr)
        raise SystemExit(2)
