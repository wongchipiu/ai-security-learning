"""第 2 课参考实现：训练、保存、验证、恢复和连续性审计。

范围：CPU、本地合成数据、本人生成的 checkpoint。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


SCHEMA_VERSION = 1
PROBE_ATOL = 1e-7


@dataclass(frozen=True)
class Config:
    model_seed: int = 20260814
    train_data_seed: int = 20260815
    eval_data_seed: int = 20260816
    n_train: int = 1024
    n_eval: int = 256
    input_dim: int = 2
    hidden_dim: int = 16
    output_dim: int = 2
    dropout_p: float = 0.2
    learning_rate: float = 0.03


class MLP(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_p),
            nn.Linear(config.hidden_dim, config.output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


def configure_runtime() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)


def make_dataset(n: int, seed: int) -> tuple[Tensor, Tensor]:
    if n <= 0 or n % 2 != 0:
        raise ValueError("n must be a positive even integer")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    half = n // 2
    scale = 0.55
    class_zero = (
        torch.randn((half, 2), generator=generator) * scale
        + torch.tensor([-1.0, -1.0])
    )
    class_one = (
        torch.randn((half, 2), generator=generator) * scale
        + torch.tensor([1.0, 1.0])
    )
    x = torch.cat((class_zero, class_one), dim=0).to(torch.float32)
    y = torch.cat(
        (
            torch.zeros(half, dtype=torch.long),
            torch.ones(half, dtype=torch.long),
        ),
        dim=0,
    )
    permutation = torch.randperm(n, generator=generator)
    return x[permutation], y[permutation]


def build_model(config: Config) -> MLP:
    torch.manual_seed(config.model_seed)
    return MLP(config).to("cpu")


def build_optimizer(model: nn.Module, config: Config) -> torch.optim.Optimizer:
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate)


def evaluate(model: nn.Module, x: Tensor, y: Tensor) -> dict[str, float]:
    previous_mode = model.training
    model.eval()
    with torch.inference_mode():
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        accuracy = (logits.argmax(dim=-1) == y).float().mean()
    model.train(previous_mode)
    return {"loss": float(loss.item()), "accuracy": float(accuracy.item())}


def max_gradient_abs(model: nn.Module) -> float:
    values = [
        float(parameter.grad.detach().abs().max().item())
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    return max(values, default=0.0)


def all_gradients_present_and_finite(model: nn.Module) -> bool:
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    return bool(trainable_parameters) and all(
        parameter.grad is not None
        and bool(torch.isfinite(parameter.grad).all().item())
        for parameter in trainable_parameters
    )


def train_steps(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: Tensor,
    y: Tensor,
    start_step: int,
    num_steps: int,
    inject_failure: str | None = None,
) -> dict[str, float]:
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")

    loss_fn = nn.CrossEntropyLoss()
    first_parameter = next(model.parameters())
    parameter_before_first_step = first_parameter.detach().clone()
    first_parameter_delta = 0.0
    last_loss = math.nan
    last_gradient_max = math.nan

    for local_index in range(num_steps):
        completed_step = start_step + local_index + 1
        model.train()

        if inject_failure == "skip-zero-grad" and local_index > 0:
            stale_gradient = any(
                parameter.grad is not None
                and bool((parameter.grad.detach() != 0).any().item())
                for parameter in model.parameters()
            )
            if stale_gradient:
                raise RuntimeError(
                    "EXPECTED_FAILURE: stale gradients detected because zero_grad was skipped"
                )
        else:
            optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = loss_fn(logits, y)
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(f"non-finite loss at step {completed_step}")

        loss.backward()
        if not all_gradients_present_and_finite(model):
            raise FloatingPointError(
                f"missing or non-finite gradient at step {completed_step}"
            )

        last_gradient_max = max_gradient_abs(model)
        optimizer.step()
        last_loss = float(loss.item())

        if local_index == 0:
            first_parameter_delta = float(
                (first_parameter.detach() - parameter_before_first_step).abs().max().item()
            )
            if first_parameter_delta <= 0.0:
                raise AssertionError("optimizer.step() did not change the first parameter")

        if completed_step % 20 == 0 or local_index == 0 or local_index == num_steps - 1:
            metrics = evaluate(model, x, y)
            print(
                "TRAIN_PROGRESS "
                f"step={completed_step} "
                f"train_mode_loss={last_loss:.8f} "
                f"eval_mode_loss={metrics['loss']:.8f} "
                f"accuracy={metrics['accuracy']:.6f} "
                f"max_grad_abs={last_gradient_max:.8f}"
            )

    return {
        "last_train_mode_loss": last_loss,
        "last_gradient_max_abs": last_gradient_max,
        "first_parameter_delta": first_parameter_delta,
    }


def fixed_probe() -> Tensor:
    return torch.tensor(
        [[-1.0, -1.0], [1.0, 1.0], [-0.25, 0.50], [0.50, -0.25]],
        dtype=torch.float32,
    )


def predict_for_checkpoint(model: nn.Module, probe: Tensor) -> Tensor:
    previous_mode = model.training
    model.eval()
    with torch.inference_mode():
        logits = model(probe).detach().cpu().clone()
    model.train(previous_mode)
    return logits


def mode_switch_demo(model: nn.Module, probe: Tensor) -> dict[str, float]:
    previous_mode = model.training
    rng_state = torch.get_rng_state().clone()

    model.eval()
    with torch.inference_mode():
        eval_outputs = [model(probe).clone() for _ in range(3)]

    model.train()
    with torch.inference_mode():
        train_outputs = [model(probe).clone() for _ in range(3)]

    eval_diff = max(
        float((eval_outputs[index] - eval_outputs[0]).abs().max().item())
        for index in range(1, 3)
    )
    train_diff = max(
        float((train_outputs[index] - train_outputs[0]).abs().max().item())
        for index in range(1, 3)
    )

    torch.set_rng_state(rng_state)
    model.train(previous_mode)
    if eval_diff > PROBE_ATOL:
        raise AssertionError(f"eval mode was not stable: max diff {eval_diff}")
    if train_diff <= 0.0:
        raise AssertionError("train mode did not expose any Dropout variation")
    return {
        "eval_repeat_max_diff": eval_diff,
        "train_repeat_max_diff": train_diff,
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    completed_steps: int,
    config: Config,
    last_metrics: dict[str, float],
) -> None:
    probe = fixed_probe()
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "completed_steps": int(completed_steps),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state().clone(),
        "config": asdict(config),
        "probe_input": probe,
        "probe_logits": predict_for_checkpoint(model, probe),
        "last_metrics": dict(last_metrics),
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "pid_at_save": int(os.getpid()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "schema_version",
        "completed_steps",
        "model_state_dict",
        "optimizer_state_dict",
        "torch_rng_state",
        "config",
        "probe_input",
        "probe_logits",
        "last_metrics",
        "torch_version",
    }
    missing = required.difference(checkpoint)
    if missing:
        raise KeyError(f"checkpoint is missing fields: {sorted(missing)}")
    if checkpoint["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version={checkpoint['schema_version']}"
        )
    return checkpoint


def restore_training_state(
    checkpoint: dict[str, Any],
) -> tuple[Config, nn.Module, torch.optim.Optimizer, int]:
    config = Config(**checkpoint["config"])
    model = build_model(config)
    optimizer = build_optimizer(model, config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    completed_steps = int(checkpoint["completed_steps"])
    return config, model, optimizer, completed_steps


def verify_probe(model: nn.Module, checkpoint: dict[str, Any]) -> float:
    restored_logits = predict_for_checkpoint(model, checkpoint["probe_input"])
    saved_logits = checkpoint["probe_logits"]
    max_abs_diff = float((restored_logits - saved_logits).abs().max().item())
    torch.testing.assert_close(
        restored_logits,
        saved_logits,
        rtol=0.0,
        atol=PROBE_ATOL,
    )
    return max_abs_diff


def optimizer_state_entries(optimizer: torch.optim.Optimizer) -> int:
    return len(optimizer.state_dict()["state"])


def print_result(result: dict[str, Any]) -> None:
    print("RESULT_JSON=" + json.dumps(result, ensure_ascii=False, sort_keys=True))


def write_metrics(checkpoint_path: Path, result: dict[str, Any]) -> None:
    metrics_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".metrics.jsonl")
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")


def command_train(args: argparse.Namespace) -> None:
    config = Config()
    x_train, y_train = make_dataset(config.n_train, config.train_data_seed)
    x_eval, y_eval = make_dataset(config.n_eval, config.eval_data_seed)
    model = build_model(config)
    optimizer = build_optimizer(model, config)

    initial_metrics = evaluate(model, x_eval, y_eval)
    training_metrics = train_steps(
        model,
        optimizer,
        x_train,
        y_train,
        start_step=0,
        num_steps=args.steps,
        inject_failure=args.inject_failure,
    )
    final_metrics = evaluate(model, x_eval, y_eval)
    mode_metrics = mode_switch_demo(model, fixed_probe())

    if final_metrics["loss"] > initial_metrics["loss"] * 0.5:
        raise AssertionError("final validation loss did not fall by at least 50%")
    if final_metrics["accuracy"] < 0.90:
        raise AssertionError("final validation accuracy is below 0.90")

    result: dict[str, Any] = {
        "command": "train",
        "pid": os.getpid(),
        "initial_validation_loss": initial_metrics["loss"],
        "final_validation_loss": final_metrics["loss"],
        "final_validation_accuracy": final_metrics["accuracy"],
        "completed_steps": args.steps,
        "optimizer_state_entries": optimizer_state_entries(optimizer),
        **training_metrics,
        **mode_metrics,
    }
    save_checkpoint(
        args.checkpoint,
        model,
        optimizer,
        completed_steps=args.steps,
        config=config,
        last_metrics=final_metrics,
    )
    write_metrics(args.checkpoint, result)
    print_result(result)


def command_verify(args: argparse.Namespace) -> None:
    checkpoint = load_checkpoint_file(args.checkpoint)
    config, model, optimizer, completed_steps = restore_training_state(checkpoint)
    max_abs_diff = verify_probe(model, checkpoint)
    x_eval, y_eval = make_dataset(config.n_eval, config.eval_data_seed)
    metrics = evaluate(model, x_eval, y_eval)
    entries = optimizer_state_entries(optimizer)
    if entries == 0:
        raise AssertionError("optimizer state is empty")
    result = {
        "command": "verify",
        "pid": os.getpid(),
        "checkpoint": str(args.checkpoint),
        "loaded_step": completed_steps,
        "max_abs_logit_diff": max_abs_diff,
        "optimizer_state_entries": entries,
        "validation_loss": metrics["loss"],
        "validation_accuracy": metrics["accuracy"],
        "strict_load": True,
        "saved_by_pid": checkpoint.get("pid_at_save"),
    }
    print_result(result)


def command_resume(args: argparse.Namespace) -> None:
    checkpoint = load_checkpoint_file(args.checkpoint_in)
    config, model, optimizer, start_step = restore_training_state(checkpoint)
    max_abs_diff = verify_probe(model, checkpoint)
    entries_before = optimizer_state_entries(optimizer)
    if entries_before == 0:
        raise AssertionError("optimizer state was not restored")

    x_train, y_train = make_dataset(config.n_train, config.train_data_seed)
    x_eval, y_eval = make_dataset(config.n_eval, config.eval_data_seed)
    before_metrics = evaluate(model, x_eval, y_eval)
    training_metrics = train_steps(
        model,
        optimizer,
        x_train,
        y_train,
        start_step=start_step,
        num_steps=args.additional_steps,
    )
    completed_steps = start_step + args.additional_steps
    after_metrics = evaluate(model, x_eval, y_eval)
    if after_metrics["accuracy"] < 0.90:
        raise AssertionError("resumed validation accuracy is below 0.90")
    if after_metrics["accuracy"] + 0.02 < before_metrics["accuracy"]:
        raise AssertionError("validation accuracy regressed by more than 0.02")

    result: dict[str, Any] = {
        "command": "resume",
        "pid": os.getpid(),
        "loaded_step": start_step,
        "saved_step": completed_steps,
        "max_abs_logit_diff_before_resume": max_abs_diff,
        "optimizer_state_entries_before_resume": entries_before,
        "validation_accuracy_before": before_metrics["accuracy"],
        "validation_accuracy_after": after_metrics["accuracy"],
        "validation_loss_after": after_metrics["loss"],
        **training_metrics,
    }
    save_checkpoint(
        args.checkpoint_out,
        model,
        optimizer,
        completed_steps=completed_steps,
        config=config,
        last_metrics=after_metrics,
    )
    write_metrics(args.checkpoint_out, result)
    print_result(result)


def command_audit(args: argparse.Namespace) -> None:
    checkpoint = load_checkpoint_file(args.checkpoint)
    config = Config(**checkpoint["config"])
    expected_steps = int(checkpoint["completed_steps"])
    x_train, y_train = make_dataset(config.n_train, config.train_data_seed)
    model = build_model(config)
    optimizer = build_optimizer(model, config)
    train_steps(
        model,
        optimizer,
        x_train,
        y_train,
        start_step=0,
        num_steps=expected_steps,
    )

    max_parameter_diff = 0.0
    for name, current_value in model.state_dict().items():
        expected_value = checkpoint["model_state_dict"][name]
        difference = float((current_value - expected_value).abs().max().item())
        max_parameter_diff = max(max_parameter_diff, difference)
    if max_parameter_diff > PROBE_ATOL:
        raise AssertionError(
            f"continuous and resumed runs diverged: {max_parameter_diff}"
        )

    result = {
        "command": "audit",
        "pid": os.getpid(),
        "audited_steps": expected_steps,
        "max_parameter_abs_diff": max_parameter_diff,
        "same_environment_continuation_parity": True,
    }
    print_result(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--steps", type=int, default=80)
    train_parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/step80.pt")
    )
    train_parser.add_argument(
        "--inject-failure", choices=["skip-zero-grad"], default=None
    )
    train_parser.set_defaults(handler=command_train)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--checkpoint", type=Path, required=True)
    verify_parser.set_defaults(handler=command_verify)

    resume_parser = subparsers.add_parser("resume")
    resume_parser.add_argument("--checkpoint-in", type=Path, required=True)
    resume_parser.add_argument("--additional-steps", type=int, default=40)
    resume_parser.add_argument("--checkpoint-out", type=Path, required=True)
    resume_parser.set_defaults(handler=command_resume)

    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument("--checkpoint", type=Path, required=True)
    audit_parser.set_defaults(handler=command_audit)
    return parser


def main() -> None:
    configure_runtime()
    parser = build_parser()
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
