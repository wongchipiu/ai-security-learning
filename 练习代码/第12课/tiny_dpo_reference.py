"""第 12 课：CPU/离线 tiny-LM DPO 参考管线。

目标是验证数据、目标、reference、checkpoint 与恢复轨迹；合成偏好数据上的
margin 方向不构成现实安全性证据。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


FORMAT_VERSION = 1
CLAIM_BOUNDARY = (
    "The synthetic training-pair margin moved in the intended direction and the "
    "pipeline is recoverable; this does not establish safety, alignment, robustness, "
    "generalization, or real-user preference improvement."
)


class AuditError(RuntimeError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Config:
    vocab_size: int = 32
    d_model: int = 32
    hidden_size: int = 48
    max_seq_len: int = 12
    dropout: float = 0.10
    beta: float = 0.20
    dpo_learning_rate: float = 3.0e-3
    reference_learning_rate: float = 2.0e-3
    reference_sft_steps: int = 20
    batch_size: int = 4
    grad_clip: float = 1.0
    reference_seed: int = 20260831
    policy_seed: int = 20260901
    sampler_seed: int = 20260902
    dataset_name: str = "preference_pairs.jsonl"


REQUIRED_FIELDS = {
    "pair_id",
    "split",
    "prompt_text",
    "chosen_text",
    "rejected_text",
    "principle",
    "prompt_tokens",
    "chosen_tokens",
    "rejected_tokens",
}


def canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_pairs(path: Path) -> list[dict[str, Any]]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant {value}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                raise AuditError("BLANK_JSONL_ROW", f"line={line_no}")
            try:
                item = json.loads(line, parse_constant=reject_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                raise AuditError("INVALID_JSONL", f"line={line_no} error={exc}") from exc
            if not isinstance(item, dict):
                raise AuditError("INVALID_RECORD", f"line={line_no} must be object")
            records.append(item)
    return records


def audit_pairs(records: list[dict[str, Any]], config: Config) -> dict[str, Any]:
    if not records:
        raise AuditError("EMPTY_DATASET", "no preference pairs")
    ids: set[str] = set()
    prompt_by_split: dict[str, set[tuple[int, ...]]] = {"train": set(), "eval": set()}
    triple_seen: set[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = set()
    split_counts = {"train": 0, "eval": 0}

    for row_no, item in enumerate(records, 1):
        missing = REQUIRED_FIELDS - set(item)
        extra = set(item) - REQUIRED_FIELDS
        if missing or extra:
            raise AuditError(
                "SCHEMA_MISMATCH",
                f"row={row_no} missing={sorted(missing)} extra={sorted(extra)}",
            )
        pair_id = item["pair_id"]
        if not isinstance(pair_id, str) or not pair_id:
            raise AuditError("INVALID_PAIR_ID", f"row={row_no}")
        if pair_id in ids:
            raise AuditError("DUPLICATE_PAIR_ID", pair_id)
        ids.add(pair_id)
        split = item["split"]
        if split not in split_counts:
            raise AuditError("INVALID_SPLIT", f"pair_id={pair_id} split={split!r}")
        split_counts[split] += 1
        for text_field in ("prompt_text", "chosen_text", "rejected_text", "principle"):
            if not isinstance(item[text_field], str) or not item[text_field].strip():
                raise AuditError("INVALID_TEXT_METADATA", f"pair_id={pair_id} field={text_field}")

        token_fields: dict[str, tuple[int, ...]] = {}
        for token_field in ("prompt_tokens", "chosen_tokens", "rejected_tokens"):
            values = item[token_field]
            if (
                not isinstance(values, list)
                or len(values) < 2
                or any(type(token) is not int for token in values)
            ):
                raise AuditError("INVALID_TOKENS", f"pair_id={pair_id} field={token_field}")
            if min(values) < 0 or max(values) >= config.vocab_size:
                raise AuditError("TOKEN_OUT_OF_RANGE", f"pair_id={pair_id} field={token_field}")
            token_fields[token_field] = tuple(values)
        prompt = token_fields["prompt_tokens"]
        chosen = token_fields["chosen_tokens"]
        rejected = token_fields["rejected_tokens"]
        if prompt[0] != 1:
            raise AuditError("BOS_MISSING", pair_id)
        if chosen[-1] != 2 or rejected[-1] != 2:
            raise AuditError("EOS_MISSING", pair_id)
        if chosen == rejected:
            raise AuditError("IDENTICAL_RESPONSES", pair_id)
        if max(len(prompt) + len(chosen), len(prompt) + len(rejected)) > config.max_seq_len:
            raise AuditError("SEQUENCE_TOO_LONG", pair_id)
        prompt_by_split[split].add(prompt)
        triple = (prompt, chosen, rejected)
        if triple in triple_seen:
            raise AuditError("DUPLICATE_PAIR_CONTENT", pair_id)
        triple_seen.add(triple)

    overlap = prompt_by_split["train"] & prompt_by_split["eval"]
    if overlap:
        raise AuditError("TRAIN_EVAL_PROMPT_LEAK", f"overlap={sorted(overlap)}")
    if split_counts["train"] < 2 or split_counts["eval"] < 2:
        raise AuditError("INSUFFICIENT_SPLIT", str(split_counts))
    return {
        "records": len(records),
        "train": split_counts["train"],
        "eval": split_counts["eval"],
        "prompt_overlap": 0,
        "dataset_hash": canonical_sha256(records),
    }


class TinyCausalLM(nn.Module):
    """小型因果 GRU LM；不依赖 tokenizer 或外部模型权重。"""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.gru = nn.GRU(config.d_model, config.hidden_size, batch_first=True)
        self.dropout = nn.Dropout(config.dropout)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise AuditError("INPUT_SHAPE", f"expected [B,T], got {tuple(input_ids.shape)}")
        if input_ids.dtype != torch.long:
            raise AuditError("INPUT_DTYPE", str(input_ids.dtype))
        batch, length = input_ids.shape
        if length > self.config.max_seq_len:
            raise AuditError("SEQUENCE_TOO_LONG", str(length))
        if input_ids.numel() == 0 or input_ids.min() < 0 or input_ids.max() >= self.config.vocab_size:
            raise AuditError("TOKEN_OUT_OF_RANGE", "forward input")
        positions = torch.arange(length, device=input_ids.device).expand(batch, length)
        hidden, _ = self.gru(self.token_embedding(input_ids) + self.position_embedding(positions))
        logits = self.lm_head(self.dropout(hidden))
        if not torch.isfinite(logits).all():
            raise AuditError("NONFINITE_LOGITS", "forward")
        return logits


def completion_logp(
    model: TinyCausalLM,
    prompt_tokens: list[int],
    response_tokens: list[int],
) -> torch.Tensor:
    sequence = prompt_tokens + response_tokens
    input_ids = torch.tensor(sequence[:-1], dtype=torch.long).unsqueeze(0)
    targets = torch.tensor(sequence[1:], dtype=torch.long)
    logits = model(input_ids).squeeze(0)
    token_logps = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    # response[0] 由 logits[prompt_len-1] 预测；prompt loss 不进入 DPO。
    response_logps = token_logps[len(prompt_tokens) - 1 :]
    if response_logps.numel() != len(response_tokens):
        raise AuditError("RESPONSE_MASK_MISMATCH", "completion token count")
    if not torch.isfinite(response_logps).all():
        raise AuditError("NONFINITE_LOGP", "completion")
    return response_logps.sum()


def pair_logps(
    model: TinyCausalLM, records: Iterable[dict[str, Any]]
) -> tuple[torch.Tensor, torch.Tensor]:
    chosen: list[torch.Tensor] = []
    rejected: list[torch.Tensor] = []
    for item in records:
        chosen.append(completion_logp(model, item["prompt_tokens"], item["chosen_tokens"]))
        rejected.append(completion_logp(model, item["prompt_tokens"], item["rejected_tokens"]))
    return torch.stack(chosen), torch.stack(rejected)


def dpo_batch_terms(
    policy: TinyCausalLM,
    reference: TinyCausalLM,
    records: list[dict[str, Any]],
    beta: float,
    sign_flip: bool = False,
) -> dict[str, torch.Tensor]:
    if not math.isfinite(beta) or beta <= 0:
        raise AuditError("INVALID_BETA", str(beta))
    policy_chosen, policy_rejected = pair_logps(policy, records)
    with torch.no_grad():
        reference_chosen, reference_rejected = pair_logps(reference, records)
    policy_advantage = policy_chosen - policy_rejected
    reference_advantage = reference_chosen - reference_rejected
    relative_margin = policy_advantage - reference_advantage
    preference_logit = beta * relative_margin
    losses = F.softplus(preference_logit if sign_flip else -preference_logit)
    if not all(
        torch.isfinite(value).all()
        for value in (policy_chosen, policy_rejected, reference_chosen, reference_rejected, losses)
    ):
        raise AuditError("NONFINITE_DPO", "logp or loss")
    return {
        "losses": losses,
        "policy_chosen": policy_chosen,
        "policy_rejected": policy_rejected,
        "reference_chosen": reference_chosen,
        "reference_rejected": reference_rejected,
        "policy_advantage": policy_advantage,
        "reference_advantage": reference_advantage,
        "relative_margin": relative_margin,
        "preference_logit": preference_logit,
    }


def train_reference(
    reference: TinyCausalLM, records: list[dict[str, Any]], config: Config
) -> list[float]:
    """用 chosen response 做极小 SFT warm-start，产生固定 reference。"""

    optimizer = torch.optim.AdamW(reference.parameters(), lr=config.reference_learning_rate)
    reference.train()
    losses: list[float] = []
    train_records = [item for item in records if item["split"] == "train"]
    for _ in range(config.reference_sft_steps):
        optimizer.zero_grad(set_to_none=True)
        sequence_losses = [
            -completion_logp(reference, item["prompt_tokens"], item["chosen_tokens"])
            / len(item["chosen_tokens"])
            for item in train_records
        ]
        loss = torch.stack(sequence_losses).mean()
        if not torch.isfinite(loss):
            raise AuditError("NONFINITE_REFERENCE_LOSS", "SFT warm-start")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), config.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    return losses


def initialize_training(
    records: list[dict[str, Any]], config: Config
) -> tuple[TinyCausalLM, TinyCausalLM, torch.optim.Optimizer, torch.Generator, str, list[dict[str, Any]]]:
    torch.manual_seed(config.reference_seed)
    reference = TinyCausalLM(config)
    reference_losses = train_reference(reference, records, config)
    reference_hash = state_dict_sha256(reference.state_dict())
    policy = copy.deepcopy(reference)
    for parameter in policy.parameters():
        parameter.requires_grad_(True)
    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.dpo_learning_rate)
    sampler = torch.Generator(device="cpu")
    sampler.manual_seed(config.sampler_seed)
    torch.manual_seed(config.policy_seed)
    warm_start = [{"reference_sft_initial_loss": reference_losses[0], "reference_sft_final_loss": reference_losses[-1]}]
    return policy, reference, optimizer, sampler, reference_hash, warm_start


@torch.no_grad()
def evaluate_split(
    policy: TinyCausalLM,
    reference: TinyCausalLM,
    records: list[dict[str, Any]],
    split: str,
    beta: float,
) -> dict[str, float]:
    selected = [item for item in records if item["split"] == split]
    policy_mode = policy.training
    reference_mode = reference.training
    policy.eval()
    reference.eval()
    terms = dpo_batch_terms(policy, reference, selected, beta)
    result = {
        "count": float(len(selected)),
        "dpo_loss": terms["losses"].mean().item(),
        "policy_chosen_logp": terms["policy_chosen"].mean().item(),
        "policy_rejected_logp": terms["policy_rejected"].mean().item(),
        "chosen_rejected_margin": terms["policy_advantage"].mean().item(),
        "reference_chosen_rejected_margin": terms["reference_advantage"].mean().item(),
        "relative_margin": terms["relative_margin"].mean().item(),
        "preference_accuracy": (terms["relative_margin"] > 0).double().mean().item(),
    }
    policy.train(policy_mode)
    reference.train(reference_mode)
    return result


def _assert_reference_frozen(reference: TinyCausalLM, expected_hash: str) -> None:
    actual_hash = state_dict_sha256(reference.state_dict())
    if actual_hash != expected_hash:
        raise AuditError("REFERENCE_HASH_MISMATCH", f"expected={expected_hash} actual={actual_hash}")
    if reference.training:
        raise AuditError("REFERENCE_NOT_EVAL", "reference must remain in eval mode")
    if any(parameter.requires_grad for parameter in reference.parameters()):
        raise AuditError("REFERENCE_TRAINABLE", "reference parameter requires_grad=True")
    if any(parameter.grad is not None for parameter in reference.parameters()):
        raise AuditError("REFERENCE_HAS_GRAD", "reference gradient populated")


def train_steps(
    policy: TinyCausalLM,
    reference: TinyCausalLM,
    optimizer: torch.optim.Optimizer,
    sampler: torch.Generator,
    records: list[dict[str, Any]],
    config: Config,
    start_step: int,
    steps: int,
    history: list[dict[str, Any]],
    reference_hash: str,
    sign_flip: bool = False,
) -> int:
    train_records = [item for item in records if item["split"] == "train"]
    reference.eval()
    policy.train()
    step = start_step
    for _ in range(steps):
        indices = torch.randint(
            len(train_records),
            (config.batch_size,),
            generator=sampler,
        ).tolist()
        batch = [train_records[index] for index in indices]
        optimizer.zero_grad(set_to_none=True)
        terms = dpo_batch_terms(policy, reference, batch, config.beta, sign_flip=sign_flip)
        loss = terms["losses"].mean()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), config.grad_clip, error_if_nonfinite=True
        )
        if not torch.isfinite(grad_norm):
            raise AuditError("NONFINITE_GRADIENT", f"step={step + 1}")
        optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in policy.parameters()):
            raise AuditError("NONFINITE_PARAMETER", f"step={step + 1}")
        step += 1
        history.append(
            {
                "step": step,
                "batch_pair_ids": [item["pair_id"] for item in batch],
                "batch_loss": loss.item(),
                "batch_relative_margin": terms["relative_margin"].mean().item(),
                "preclip_grad_norm": float(grad_norm),
            }
        )
    _assert_reference_frozen(reference, reference_hash)
    return step


def optimizer_tensor_max_diff(
    left: torch.optim.Optimizer, right: torch.optim.Optimizer
) -> float:
    left_state = left.state_dict()
    right_state = right.state_dict()
    if left_state["param_groups"] != right_state["param_groups"]:
        return math.inf
    max_diff = 0.0
    left_values = list(left_state["state"].values())
    right_values = list(right_state["state"].values())
    if len(left_values) != len(right_values):
        return math.inf
    for left_item, right_item in zip(left_values, right_values):
        if set(left_item) != set(right_item):
            return math.inf
        for key in left_item:
            lv, rv = left_item[key], right_item[key]
            if torch.is_tensor(lv):
                if lv.shape != rv.shape:
                    return math.inf
                max_diff = max(max_diff, (lv - rv).abs().max().item())
            elif lv != rv:
                return math.inf
    return max_diff


def parameter_max_diff(left: nn.Module, right: nn.Module) -> float:
    return max(
        (left_value - right.state_dict()[name]).abs().max().item()
        for name, left_value in left.state_dict().items()
    )


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def save_checkpoint(
    path: Path,
    *,
    step: int,
    config: Config,
    records: list[dict[str, Any]],
    policy: TinyCausalLM,
    reference: TinyCausalLM,
    optimizer: torch.optim.Optimizer,
    sampler: torch.Generator,
    history: list[dict[str, Any]],
    reference_hash: str,
) -> str:
    _assert_reference_frozen(reference, reference_hash)
    payload = {
        "format_version": FORMAT_VERSION,
        "step": step,
        "config": asdict(config),
        "config_hash": canonical_sha256(asdict(config)),
        "dataset_records": records,
        "data_hash": canonical_sha256(records),
        "policy_state_dict": policy.state_dict(),
        "policy_hash": state_dict_sha256(policy.state_dict()),
        "reference_state_dict": reference.state_dict(),
        "reference_hash": reference_hash,
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "sampler_rng_state": sampler.get_state(),
        "history": history,
        "torch_version": str(torch.__version__),
        "claim_boundary": CLAIM_BOUNDARY,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return file_sha256(path)


def read_checkpoint(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise AuditError("CHECKPOINT_READ_FAILED", str(exc)) from exc
    if not isinstance(payload, dict):
        raise AuditError("CHECKPOINT_SCHEMA", "root must be dict")
    return payload


def load_checkpoint(
    path: Path,
    *,
    expected_config: Config,
    expected_records: list[dict[str, Any]],
    policy: TinyCausalLM,
    reference: TinyCausalLM,
    optimizer: torch.optim.Optimizer,
    sampler: torch.Generator,
) -> tuple[int, list[dict[str, Any]], str]:
    payload = read_checkpoint(path)
    if payload.get("format_version") != FORMAT_VERSION:
        raise AuditError("CHECKPOINT_FORMAT_MISMATCH", str(payload.get("format_version")))
    expected_config_hash = canonical_sha256(asdict(expected_config))
    if payload.get("config_hash") != expected_config_hash or canonical_sha256(payload.get("config")) != expected_config_hash:
        raise AuditError("CONFIG_HASH_MISMATCH", "checkpoint vs runtime")
    expected_data_hash = canonical_sha256(expected_records)
    if payload.get("data_hash") != expected_data_hash:
        raise AuditError("DATA_HASH_MISMATCH", "checkpoint vs runtime")
    if canonical_sha256(payload.get("dataset_records")) != expected_data_hash:
        raise AuditError("CHECKPOINT_DATA_CORRUPT", "embedded records do not match data_hash")
    reference_state = payload.get("reference_state_dict")
    policy_state = payload.get("policy_state_dict")
    if not isinstance(reference_state, dict) or not isinstance(policy_state, dict):
        raise AuditError("CHECKPOINT_SCHEMA", "missing model states")
    reference_hash = state_dict_sha256(reference_state)
    if reference_hash != payload.get("reference_hash"):
        raise AuditError("REFERENCE_HASH_MISMATCH", "checkpoint reference state")
    if state_dict_sha256(policy_state) != payload.get("policy_hash"):
        raise AuditError("POLICY_HASH_MISMATCH", "checkpoint policy state")

    # 所有 provenance 检查通过后才变更运行状态。
    reference.load_state_dict(reference_state)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    policy.load_state_dict(policy_state)
    policy.train()
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    sampler.set_state(payload["sampler_rng_state"])
    torch.set_rng_state(payload["torch_rng_state"])
    _assert_reference_frozen(reference, reference_hash)
    history = copy.deepcopy(payload.get("history", []))
    return int(payload["step"]), history, reference_hash


def fresh_load_targets(config: Config) -> tuple[TinyCausalLM, TinyCausalLM, torch.optim.Optimizer, torch.Generator]:
    policy = TinyCausalLM(config)
    reference = TinyCausalLM(config)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.dpo_learning_rate)
    sampler = torch.Generator(device="cpu")
    return policy, reference, optimizer, sampler


def run_train(
    dataset_path: Path, checkpoint_path: Path, report_path: Path, steps: int
) -> dict[str, Any]:
    if steps <= 0:
        raise AuditError("INVALID_STEPS", str(steps))
    config = Config()
    records = load_pairs(dataset_path)
    dataset_audit = audit_pairs(records, config)
    policy, reference, optimizer, sampler, reference_hash, warm_start = initialize_training(records, config)
    initial = {
        "train": evaluate_split(policy, reference, records, "train", config.beta),
        "eval": evaluate_split(policy, reference, records, "eval", config.beta),
    }
    history = warm_start
    final_step = train_steps(
        policy,
        reference,
        optimizer,
        sampler,
        records,
        config,
        0,
        steps,
        history,
        reference_hash,
    )
    final = {
        "train": evaluate_split(policy, reference, records, "train", config.beta),
        "eval": evaluate_split(policy, reference, records, "eval", config.beta),
    }
    margin_delta = final["train"]["relative_margin"] - initial["train"]["relative_margin"]
    if margin_delta <= 1e-3:
        raise AuditError("DPO_DIRECTION_NOT_ESTABLISHED", f"train margin delta={margin_delta}")
    checkpoint_sha = save_checkpoint(
        checkpoint_path,
        step=final_step,
        config=config,
        records=records,
        policy=policy,
        reference=reference,
        optimizer=optimizer,
        sampler=sampler,
        history=history,
        reference_hash=reference_hash,
    )

    loaded_policy, loaded_reference, loaded_optimizer, loaded_sampler = fresh_load_targets(config)
    loaded_step, loaded_history, loaded_reference_hash = load_checkpoint(
        checkpoint_path,
        expected_config=config,
        expected_records=records,
        policy=loaded_policy,
        reference=loaded_reference,
        optimizer=loaded_optimizer,
        sampler=loaded_sampler,
    )
    load_parameter_diff = parameter_max_diff(policy, loaded_policy)
    loaded_final = evaluate_split(loaded_policy, loaded_reference, records, "train", config.beta)
    load_metric_diff = abs(loaded_final["relative_margin"] - final["train"]["relative_margin"])
    if loaded_step != final_step or load_parameter_diff != 0.0 or load_metric_diff > 1e-12:
        raise AuditError(
            "CHECKPOINT_NOT_LOADABLE",
            f"step={loaded_step}/{final_step} parameter_diff={load_parameter_diff} metric_diff={load_metric_diff}",
        )

    report = {
        "status": "pass",
        "command": "train",
        "format_version": FORMAT_VERSION,
        "step": final_step,
        "config": asdict(config),
        "config_hash": canonical_sha256(asdict(config)),
        "dataset_path": str(dataset_path.resolve()),
        "dataset_audit": dataset_audit,
        "data_hash": dataset_audit["dataset_hash"],
        "reference_hash": reference_hash,
        "reference_unchanged": reference_hash == loaded_reference_hash,
        "initial_metrics": initial,
        "final_metrics": final,
        "train_relative_margin_delta": margin_delta,
        "history": history,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "loadable_check": {
            "loaded": True,
            "step": loaded_step,
            "history_rows": len(loaded_history),
            "parameter_max_diff": load_parameter_diff,
            "train_relative_margin_diff": load_metric_diff,
        },
        "claim_boundary": CLAIM_BOUNDARY,
    }
    atomic_write_json(report_path, report)
    return report


def run_resume_test(
    dataset_path: Path,
    checkpoint_path: Path,
    report_path: Path,
    split_step: int,
    tail_steps: int,
) -> dict[str, Any]:
    if split_step <= 0 or tail_steps <= 0:
        raise AuditError("INVALID_STEPS", f"split={split_step} tail={tail_steps}")
    config = Config()
    records = load_pairs(dataset_path)
    audit_pairs(records, config)
    policy_a, reference_a, optimizer_a, sampler_a, reference_hash, history_a = initialize_training(records, config)
    step = train_steps(
        policy_a,
        reference_a,
        optimizer_a,
        sampler_a,
        records,
        config,
        0,
        split_step,
        history_a,
        reference_hash,
    )
    save_checkpoint(
        checkpoint_path,
        step=step,
        config=config,
        records=records,
        policy=policy_a,
        reference=reference_a,
        optimizer=optimizer_a,
        sampler=sampler_a,
        history=history_a,
        reference_hash=reference_hash,
    )
    tail_start_a = len(history_a)
    final_step_a = train_steps(
        policy_a,
        reference_a,
        optimizer_a,
        sampler_a,
        records,
        config,
        step,
        tail_steps,
        history_a,
        reference_hash,
    )
    tail_a = copy.deepcopy(history_a[tail_start_a:])
    rng_a = torch.get_rng_state().clone()
    sampler_rng_a = sampler_a.get_state().clone()

    policy_b, reference_b, optimizer_b, sampler_b = fresh_load_targets(config)
    loaded_step, history_b, reference_hash_b = load_checkpoint(
        checkpoint_path,
        expected_config=config,
        expected_records=records,
        policy=policy_b,
        reference=reference_b,
        optimizer=optimizer_b,
        sampler=sampler_b,
    )
    tail_start_b = len(history_b)
    final_step_b = train_steps(
        policy_b,
        reference_b,
        optimizer_b,
        sampler_b,
        records,
        config,
        loaded_step,
        tail_steps,
        history_b,
        reference_hash_b,
    )
    tail_b = history_b[tail_start_b:]
    parameter_diff = parameter_max_diff(policy_a, policy_b)
    optimizer_diff = optimizer_tensor_max_diff(optimizer_a, optimizer_b)
    tail_loss_diff = max(
        abs(left["batch_loss"] - right["batch_loss"]) for left, right in zip(tail_a, tail_b)
    )
    batch_order_equal = [x["batch_pair_ids"] for x in tail_a] == [x["batch_pair_ids"] for x in tail_b]
    rng_equal = torch.equal(rng_a, torch.get_rng_state())
    sampler_rng_equal = torch.equal(sampler_rng_a, sampler_b.get_state())
    if not (
        final_step_a == final_step_b
        and parameter_diff <= 1e-8
        and optimizer_diff <= 1e-8
        and tail_loss_diff <= 1e-10
        and batch_order_equal
        and rng_equal
        and sampler_rng_equal
    ):
        raise AuditError(
            "RESUME_TRAJECTORY_MISMATCH",
            f"parameter={parameter_diff} optimizer={optimizer_diff} loss={tail_loss_diff} "
            f"batch_order={batch_order_equal} rng={rng_equal} sampler_rng={sampler_rng_equal}",
        )
    report = {
        "status": "pass",
        "command": "resume-test",
        "split_step": split_step,
        "tail_steps": tail_steps,
        "final_step": final_step_a,
        "parameter_max_diff": parameter_diff,
        "optimizer_tensor_max_diff": optimizer_diff,
        "tail_loss_max_diff": tail_loss_diff,
        "batch_order_equal": batch_order_equal,
        "torch_rng_equal": rng_equal,
        "sampler_rng_equal": sampler_rng_equal,
        "reference_hash_equal": reference_hash == reference_hash_b,
        "data_hash": canonical_sha256(records),
        "config_hash": canonical_sha256(asdict(config)),
        "claim_boundary": CLAIM_BOUNDARY,
    }
    atomic_write_json(report_path, report)
    return report


def run_load_check(
    dataset_path: Path, checkpoint_path: Path, report_path: Path
) -> dict[str, Any]:
    """供独立新进程调用：只加载、审计和评估，不继续训练。"""

    config = Config()
    records = load_pairs(dataset_path)
    dataset_audit = audit_pairs(records, config)
    policy, reference, optimizer, sampler = fresh_load_targets(config)
    step, history, reference_hash = load_checkpoint(
        checkpoint_path,
        expected_config=config,
        expected_records=records,
        policy=policy,
        reference=reference,
        optimizer=optimizer,
        sampler=sampler,
    )
    if step <= 0:
        raise AuditError("UNTRAINED_CHECKPOINT", f"step={step}")
    report = {
        "status": "pass",
        "command": "load-check",
        "step": step,
        "history_rows": len(history),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "policy_hash": state_dict_sha256(policy.state_dict()),
        "reference_hash": reference_hash,
        "config_hash": canonical_sha256(asdict(config)),
        "data_hash": dataset_audit["dataset_hash"],
        "train_metrics": evaluate_split(policy, reference, records, "train", config.beta),
        "eval_metrics": evaluate_split(policy, reference, records, "eval", config.beta),
        "reference_frozen": True,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    atomic_write_json(report_path, report)
    return report


def run_self_test(dataset_path: Path) -> dict[str, Any]:
    config = Config()
    records = load_pairs(dataset_path)
    dataset_audit = audit_pairs(records, config)
    policy, reference, optimizer, sampler, reference_hash, history = initialize_training(records, config)
    initial = evaluate_split(policy, reference, records, "train", config.beta)
    if abs(initial["relative_margin"]) > 1e-12 or abs(initial["dpo_loss"] - math.log(2.0)) > 1e-6:
        raise AssertionError(f"policy/reference initial tie failed: {initial}")
    step = train_steps(
        policy,
        reference,
        optimizer,
        sampler,
        records,
        config,
        0,
        3,
        history,
        reference_hash,
    )
    final = evaluate_split(policy, reference, records, "train", config.beta)
    if final["relative_margin"] <= initial["relative_margin"]:
        raise AssertionError("one-path direction test failed")
    with tempfile.TemporaryDirectory(prefix="lesson12_selftest_") as temp_dir:
        checkpoint = Path(temp_dir) / "roundtrip.pt"
        save_checkpoint(
            checkpoint,
            step=step,
            config=config,
            records=records,
            policy=policy,
            reference=reference,
            optimizer=optimizer,
            sampler=sampler,
            history=history,
            reference_hash=reference_hash,
        )
        lp, lr, lo, ls = fresh_load_targets(config)
        loaded_step, _, loaded_reference_hash = load_checkpoint(
            checkpoint,
            expected_config=config,
            expected_records=records,
            policy=lp,
            reference=lr,
            optimizer=lo,
            sampler=ls,
        )
        parameter_diff = parameter_max_diff(policy, lp)
    if loaded_step != step or parameter_diff != 0.0 or loaded_reference_hash != reference_hash:
        raise AssertionError("checkpoint roundtrip failed")
    return {
        "status": "pass",
        "tests": 7,
        "dataset_audit": dataset_audit,
        "initial_relative_margin": initial["relative_margin"],
        "final_relative_margin": final["relative_margin"],
        "reference_hash": reference_hash,
        "checkpoint_parameter_diff": parameter_diff,
        "reference_frozen": True,
    }


def inject_fault(mode: str, dataset_path: Path) -> None:
    config = Config()
    records = load_pairs(dataset_path)
    audit_pairs(records, config)

    if mode == "data-leak":
        bad = copy.deepcopy(records)
        first_train = next(item for item in bad if item["split"] == "train")
        first_eval = next(item for item in bad if item["split"] == "eval")
        first_eval["prompt_tokens"] = copy.deepcopy(first_train["prompt_tokens"])
        audit_pairs(bad, config)
        raise AssertionError("data leak escaped")

    if mode == "wrong-reference":
        _, reference, _, _, reference_hash, _ = initialize_training(records, config)
        with torch.no_grad():
            first_parameter = next(reference.parameters())
            first_parameter.view(-1)[0] += 0.01
        _assert_reference_frozen(reference, reference_hash)
        raise AssertionError("wrong reference escaped")

    if mode == "sign-flip":
        policy, reference, optimizer, sampler, reference_hash, history = initialize_training(records, config)
        initial = evaluate_split(policy, reference, records, "train", config.beta)["relative_margin"]
        train_steps(
            policy,
            reference,
            optimizer,
            sampler,
            records,
            config,
            0,
            5,
            history,
            reference_hash,
            sign_flip=True,
        )
        final = evaluate_split(policy, reference, records, "train", config.beta)["relative_margin"]
        if final < initial:
            raise AuditError("DPO_DIRECTION_REVERSED", f"relative margin {initial:.6f}->{final:.6f}")
        raise AssertionError("sign flip escaped")

    if mode in {"model-only-resume", "data-drift"}:
        policy, reference, optimizer, sampler, reference_hash, history = initialize_training(records, config)
        step = train_steps(
            policy,
            reference,
            optimizer,
            sampler,
            records,
            config,
            0,
            4,
            history,
            reference_hash,
        )
        with tempfile.TemporaryDirectory(prefix="lesson12_fault_") as temp_dir:
            checkpoint = Path(temp_dir) / "fault.pt"
            save_checkpoint(
                checkpoint,
                step=step,
                config=config,
                records=records,
                policy=policy,
                reference=reference,
                optimizer=optimizer,
                sampler=sampler,
                history=history,
                reference_hash=reference_hash,
            )
            if mode == "data-drift":
                drifted = copy.deepcopy(records)
                drifted[0]["chosen_tokens"][0] = 16
                audit_pairs(drifted, config)
                lp, lr, lo, ls = fresh_load_targets(config)
                load_checkpoint(
                    checkpoint,
                    expected_config=config,
                    expected_records=drifted,
                    policy=lp,
                    reference=lr,
                    optimizer=lo,
                    sampler=ls,
                )
                raise AssertionError("data drift escaped")

            # 故意只加载 policy weights，遗漏 optimizer/RNG/sampler；与完整连续分支比较。
            payload = read_checkpoint(checkpoint)
            continuous = copy.deepcopy(policy)
            continuous_optimizer = torch.optim.AdamW(continuous.parameters(), lr=config.dpo_learning_rate)
            continuous_optimizer.load_state_dict(optimizer.state_dict())
            continuous_sampler = torch.Generator(device="cpu")
            continuous_sampler.set_state(sampler.get_state())
            rng_at_split = torch.get_rng_state().clone()
            continuous_history: list[dict[str, Any]] = []
            torch.set_rng_state(rng_at_split)
            train_steps(
                continuous,
                reference,
                continuous_optimizer,
                continuous_sampler,
                records,
                config,
                step,
                3,
                continuous_history,
                reference_hash,
            )
            model_only = TinyCausalLM(config)
            model_only.load_state_dict(payload["policy_state_dict"])
            model_only_optimizer = torch.optim.AdamW(model_only.parameters(), lr=config.dpo_learning_rate)
            model_only_sampler = torch.Generator(device="cpu")
            model_only_sampler.manual_seed(config.sampler_seed)
            torch.manual_seed(config.policy_seed + 99)
            model_only_history: list[dict[str, Any]] = []
            train_steps(
                model_only,
                reference,
                model_only_optimizer,
                model_only_sampler,
                records,
                config,
                step,
                3,
                model_only_history,
                reference_hash,
            )
            diff = parameter_max_diff(continuous, model_only)
            if diff > 1e-8:
                raise AuditError("RESUME_STATE_INCOMPLETE", f"parameter_max_diff={diff}")
            raise AssertionError("model-only resume escaped")

    raise ValueError(mode)


def main() -> int:
    default_dataset = Path(__file__).with_name("preference_pairs.jsonl")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    self_test = sub.add_parser("self-test")
    self_test.add_argument("--dataset", type=Path, default=default_dataset)

    train = sub.add_parser("train")
    train.add_argument("--dataset", type=Path, default=default_dataset)
    train.add_argument("--steps", type=int, default=60)
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--report", type=Path, required=True)

    resume = sub.add_parser("resume-test")
    resume.add_argument("--dataset", type=Path, default=default_dataset)
    resume.add_argument("--split-step", type=int, default=30)
    resume.add_argument("--tail-steps", type=int, default=10)
    resume.add_argument("--checkpoint", type=Path, required=True)
    resume.add_argument("--report", type=Path, required=True)

    load_check = sub.add_parser("load-check")
    load_check.add_argument("--dataset", type=Path, default=default_dataset)
    load_check.add_argument("--checkpoint", type=Path, required=True)
    load_check.add_argument("--report", type=Path, required=True)

    inject = sub.add_parser("inject")
    inject.add_argument("--dataset", type=Path, default=default_dataset)
    inject.add_argument(
        "--mode",
        required=True,
        choices=["sign-flip", "wrong-reference", "data-leak", "model-only-resume", "data-drift"],
    )
    args = parser.parse_args()

    try:
        if args.command == "self-test":
            report = run_self_test(args.dataset.resolve())
            print(
                "SELF_TEST_PASS "
                f"tests={report['tests']} train={report['dataset_audit']['train']} "
                f"eval={report['dataset_audit']['eval']} "
                f"margin={report['initial_relative_margin']:.6f}->{report['final_relative_margin']:.6f}"
            )
            print(
                "EVIDENCE "
                f"data_hash={report['dataset_audit']['dataset_hash']} "
                f"reference_hash={report['reference_hash']} "
                f"checkpoint_parameter_diff={report['checkpoint_parameter_diff']:.3e}"
            )
            print("CLAIM_BOUNDARY synthetic_margin_only=true independent_safety_eval=false safety_claim=false")
            return 0
        if args.command == "train":
            report = run_train(
                args.dataset.resolve(), args.checkpoint.resolve(), args.report.resolve(), args.steps
            )
            print(
                "TRAIN_PASS "
                f"step={report['step']} margin_delta={report['train_relative_margin_delta']:.6f} "
                f"reference_unchanged={report['reference_unchanged']} "
                f"checkpoint={report['checkpoint_path']}"
            )
            return 0
        if args.command == "resume-test":
            report = run_resume_test(
                args.dataset.resolve(),
                args.checkpoint.resolve(),
                args.report.resolve(),
                args.split_step,
                args.tail_steps,
            )
            print(
                "RESUME_TEST_PASS "
                f"parameter_diff={report['parameter_max_diff']:.3e} "
                f"optimizer_diff={report['optimizer_tensor_max_diff']:.3e} "
                f"loss_diff={report['tail_loss_max_diff']:.3e} "
                f"batch_order_equal={report['batch_order_equal']}"
            )
            return 0
        if args.command == "load-check":
            report = run_load_check(
                args.dataset.resolve(), args.checkpoint.resolve(), args.report.resolve()
            )
            print(
                "LOAD_CHECK_PASS "
                f"step={report['step']} policy_hash={report['policy_hash']} "
                f"reference_hash={report['reference_hash']}"
            )
            return 0
        inject_fault(args.mode, args.dataset.resolve())
    except AuditError as exc:
        if args.command == "inject":
            print(f"EXPECTED_FAILURE mode={args.mode} code={exc.code} detail={exc.detail}")
            return 1
        print(f"AUDIT_FAILURE code={exc.code} detail={exc.detail}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
