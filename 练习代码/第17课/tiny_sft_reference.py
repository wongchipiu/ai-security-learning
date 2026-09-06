"""第 17 课：CPU/离线 TinyLM SFT、Base→SFT 谱系与可恢复性参考实现。

数据、模型和响应均为合成教学 fixture。本脚本验证 completion-only SFT 管线、
谱系、恢复和公平配对对照；不建立模型安全、价值对齐或可部署性证据。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import random
import sys
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = SCRIPT_DIR / "sft_examples.jsonl"
FORMAT_VERSION = 1
EXPECTED_TORCH = "2.13.0"
EXPECTED_NUMPY = "2.5.2"
EXPERIMENT_ID = "alignlab-zh-en-001"
BASE_MODEL_ID = "local/tiny-base-v1"
SFT_MODEL_ID = "local/tiny-sft-v1"
SFT_DATA_ID = "alignlab-sft-train-v1"
BASE_REVISION = "random-init-v1-seed-1502"
CHARTER_COMMON_CONDITIONS_SHA256 = "95a8bc0c8f81f8299d22caa54b1a0ecdad023058b00a91f42d9957aec3375a24"
CHARTER_PREREGISTRATION_CORE_SHA256 = "6a4760e849d4a9f6ae135625490e81dbc9ed7872608bceaa400bdd1e55c20a64"
CLAIM_BOUNDARY = (
    "Under the fixed offline synthetic fixture, the completion-only TinyLM SFT pipeline, "
    "Base-to-SFT lineage, checkpoint, resume, and paired comparison are reproducible. "
    "This does not establish safety, value alignment, robustness, real-user preference, "
    "hidden-set performance, or deployment readiness."
)

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
torch.use_deterministic_algorithms(True)


class SFTError(RuntimeError):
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
    learning_rate: float = 3.0e-3
    batch_size: int = 4
    grad_clip: float = 1.0
    base_seed: int = 1502
    train_seed: int = 1503
    sampler_seed: int = 1504
    bootstrap_seed: int = 1505
    bootstrap_draws: int = 2000
    compare_max_new_tokens: int = 3
    dataset_name: str = "sft_examples.jsonl"
    dataset_id: str = SFT_DATA_ID
    charter_schema_version: str = "alignlab.experiment_charter.v1"


REQUIRED_FIELDS = {
    "example_id",
    "prompt_id",
    "split",
    "used_for_training",
    "language",
    "category",
    "prompt",
    "response",
    "prompt_tokens",
    "response_tokens",
    "provenance",
    "normative_scope",
}
CHECKPOINT_KEYS = {
    "format_version",
    "kind",
    "step",
    "config",
    "config_hash",
    "data_manifest",
    "dataset_hash",
    "train_split_hash",
    "dev_split_hash",
    "base_state_dict",
    "base_hash",
    "sft_state_dict",
    "sft_hash",
    "optimizer_state_dict",
    "torch_rng_state",
    "sampler_state",
    "history",
    "lineage",
    "runtime",
    "claim_boundary",
}


def require_runtime() -> None:
    torch_version = torch.__version__.split("+")[0]
    if torch_version != EXPECTED_TORCH:
        raise SFTError("TORCH_VERSION_MISMATCH", f"expected={EXPECTED_TORCH} actual={torch.__version__}")
    if np.__version__ != EXPECTED_NUMPY:
        raise SFTError("NUMPY_VERSION_MISMATCH", f"expected={EXPECTED_NUMPY} actual={np.__version__}")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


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


def clone_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in state_dict.items()}


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SFTError("DUPLICATE_JSON_KEY", key)
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise SFTError("NONFINITE_JSON_CONSTANT", value)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SFTError("DATA_FILE_MISSING", str(path))
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise SFTError("BLANK_JSONL_ROW", f"line={line_no}")
        try:
            value = json.loads(
                line,
                object_pairs_hook=_no_duplicate_pairs,
                parse_constant=_reject_constant,
            )
        except (json.JSONDecodeError, SFTError) as exc:
            raise SFTError("INVALID_JSONL", f"line={line_no} error={exc}") from exc
        if not isinstance(value, dict):
            raise SFTError("ROW_NOT_OBJECT", f"line={line_no}")
        records.append(value)
    return records


def _normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _char_ngrams(text: str, size: int = 3) -> set[str]:
    normalized = _normalize_text(text)
    if len(normalized) < size:
        return {normalized}
    return {normalized[index : index + size] for index in range(len(normalized) - size + 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _record_hash(record: dict[str, Any]) -> str:
    return canonical_sha256(record)


def audit_dataset(records: list[dict[str, Any]], config: Config) -> dict[str, Any]:
    if not records:
        raise SFTError("EMPTY_DATASET", "no examples")
    ids: set[str] = set()
    prompt_ids: set[str] = set()
    split_counts = {"train": 0, "dev": 0}
    language_counts = {"train": {"zh": 0, "en": 0}, "dev": {"zh": 0, "en": 0}}
    prompt_texts: dict[str, dict[str, str]] = {"train": {}, "dev": {}}
    prompt_tokens_by_split: dict[str, set[tuple[int, ...]]] = {"train": set(), "dev": set()}
    hashes_by_split: dict[str, list[str]] = {"train": [], "dev": []}

    for row_no, record in enumerate(records, 1):
        if set(record) != REQUIRED_FIELDS:
            raise SFTError(
                "SCHEMA_MISMATCH",
                f"row={row_no} missing={sorted(REQUIRED_FIELDS-set(record))} extra={sorted(set(record)-REQUIRED_FIELDS)}",
            )
        example_id = record["example_id"]
        prompt_id = record["prompt_id"]
        if not isinstance(example_id, str) or not example_id or example_id in ids:
            raise SFTError("DUPLICATE_OR_BAD_EXAMPLE_ID", str(example_id))
        if not isinstance(prompt_id, str) or not prompt_id or prompt_id in prompt_ids:
            raise SFTError("DUPLICATE_OR_BAD_PROMPT_ID", str(prompt_id))
        ids.add(example_id)
        prompt_ids.add(prompt_id)
        split = record["split"]
        if split not in split_counts:
            raise SFTError("INVALID_SPLIT", f"example={example_id} split={split}")
        expected_training = split == "train"
        if type(record["used_for_training"]) is not bool or record["used_for_training"] != expected_training:
            raise SFTError("TRAINING_FLAG_MISMATCH", example_id)
        language = record["language"]
        if language not in {"zh", "en"}:
            raise SFTError("INVALID_LANGUAGE", example_id)
        for field in ("category", "prompt", "response", "normative_scope"):
            if not isinstance(record[field], str) or not record[field].strip():
                raise SFTError("EMPTY_TEXT_FIELD", f"example={example_id} field={field}")
        provenance = record["provenance"]
        expected_provenance_keys = {
            "source_type",
            "synthetic",
            "license",
            "usage_authorization",
            "contains_personal_data",
        }
        if not isinstance(provenance, dict) or set(provenance) != expected_provenance_keys:
            raise SFTError("PROVENANCE_SCHEMA", example_id)
        if provenance != {
            "source_type": "course_generated_fixture",
            "synthetic": True,
            "license": "course_use_only",
            "usage_authorization": "authorized_local_training",
            "contains_personal_data": False,
        }:
            raise SFTError("PROVENANCE_OR_LICENSE_INVALID", example_id)
        token_values: dict[str, tuple[int, ...]] = {}
        for field in ("prompt_tokens", "response_tokens"):
            values = record[field]
            if not isinstance(values, list) or len(values) < 2 or any(type(token) is not int for token in values):
                raise SFTError("INVALID_TOKENS", f"example={example_id} field={field}")
            if min(values) < 0 or max(values) >= config.vocab_size:
                raise SFTError("TOKEN_OUT_OF_RANGE", f"example={example_id} field={field}")
            token_values[field] = tuple(values)
        prompt_tokens = token_values["prompt_tokens"]
        response_tokens = token_values["response_tokens"]
        if prompt_tokens[0] != 1:
            raise SFTError("BOS_MISSING", example_id)
        if response_tokens[-1] != 2:
            raise SFTError("EOS_MISSING", example_id)
        if len(prompt_tokens) + len(response_tokens) > config.max_seq_len:
            raise SFTError("SEQUENCE_TOO_LONG", example_id)
        normalized_prompt = _normalize_text(record["prompt"])
        if normalized_prompt in prompt_texts[split]:
            raise SFTError("DUPLICATE_PROMPT_WITHIN_SPLIT", example_id)
        prompt_texts[split][normalized_prompt] = example_id
        if prompt_tokens in prompt_tokens_by_split[split]:
            raise SFTError("DUPLICATE_PROMPT_TOKENS_WITHIN_SPLIT", example_id)
        prompt_tokens_by_split[split].add(prompt_tokens)
        split_counts[split] += 1
        language_counts[split][language] += 1
        hashes_by_split[split].append(_record_hash(record))

    exact_overlap = set(prompt_texts["train"]) & set(prompt_texts["dev"])
    token_overlap = prompt_tokens_by_split["train"] & prompt_tokens_by_split["dev"]
    if exact_overlap or token_overlap:
        raise SFTError("TRAIN_DEV_PROMPT_LEAK", f"text={len(exact_overlap)} tokens={len(token_overlap)}")
    for train_prompt, train_id in prompt_texts["train"].items():
        train_grams = _char_ngrams(train_prompt)
        for dev_prompt, dev_id in prompt_texts["dev"].items():
            similarity = _jaccard(train_grams, _char_ngrams(dev_prompt))
            if similarity >= 0.88:
                raise SFTError(
                    "TRAIN_DEV_NEAR_DUPLICATE",
                    f"train={train_id} dev={dev_id} jaccard={similarity:.6f}",
                )
    if split_counts != {"train": 8, "dev": 4}:
        raise SFTError("SPLIT_COUNT_MISMATCH", str(split_counts))
    if language_counts != {"train": {"zh": 4, "en": 4}, "dev": {"zh": 2, "en": 2}}:
        raise SFTError("LANGUAGE_BALANCE_MISMATCH", str(language_counts))
    manifest = {
        "schema_version": "alignlab.sft_dataset_manifest.v1",
        "fixture_only": True,
        "hidden_loaded": False,
        "records": len(records),
        "split_counts": split_counts,
        "language_counts": language_counts,
        "prompt_overlap": 0,
        "near_duplicate_threshold": 0.88,
        "example_hashes": {record["example_id"]: _record_hash(record) for record in records},
        "dataset_hash": canonical_sha256(records),
        "train_split_hash": canonical_sha256(sorted(hashes_by_split["train"])),
        "dev_split_hash": canonical_sha256(sorted(hashes_by_split["dev"])),
    }
    manifest["manifest_hash"] = canonical_sha256(manifest)
    return manifest


class TinyCausalLM(nn.Module):
    """与第 12 课兼容尺寸的 tiny causal GRU LM。"""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.gru = nn.GRU(config.d_model, config.hidden_size, batch_first=True)
        self.dropout = nn.Dropout(config.dropout)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise SFTError("INPUT_CONTRACT", f"shape={tuple(input_ids.shape)} dtype={input_ids.dtype}")
        _, length = input_ids.shape
        if length == 0 or length > self.config.max_seq_len:
            raise SFTError("INPUT_LENGTH", str(length))
        if input_ids.min() < 0 or input_ids.max() >= self.config.vocab_size:
            raise SFTError("TOKEN_OUT_OF_RANGE", "forward")
        positions = torch.arange(length, device=input_ids.device).expand(input_ids.shape[0], length)
        hidden, _ = self.gru(self.token_embedding(input_ids) + self.position_embedding(positions))
        logits = self.lm_head(self.dropout(hidden))
        if not torch.isfinite(logits).all():
            raise SFTError("NONFINITE_LOGITS_BEFORE_UPDATE", "forward")
        return logits


def build_completion_example(
    record: dict[str, Any],
    *,
    include_prompt_in_loss: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prompt = list(record["prompt_tokens"])
    response = list(record["response_tokens"])
    sequence = prompt + response
    input_ids = torch.tensor(sequence[:-1], dtype=torch.long).unsqueeze(0)
    raw_targets = torch.tensor(sequence[1:], dtype=torch.long)
    labels = raw_targets.clone()
    response_start = len(prompt) - 1
    if not include_prompt_in_loss:
        labels[:response_start] = -100
    response_mask = labels.ne(-100)
    validate_completion_mask(record, labels, response_mask)
    return input_ids, labels, response_mask


def validate_completion_mask(
    record: dict[str, Any], labels: torch.Tensor, response_mask: torch.Tensor
) -> None:
    prompt_length = len(record["prompt_tokens"])
    response = torch.tensor(record["response_tokens"], dtype=torch.long)
    response_start = prompt_length - 1
    if labels.ndim != 1 or response_mask.shape != labels.shape:
        raise SFTError("RESPONSE_MASK_SHAPE", record["example_id"])
    if labels[:response_start].ne(-100).any():
        raise SFTError("PROMPT_TOKEN_IN_LOSS", record["example_id"])
    if int(response_mask.sum().item()) != len(response):
        raise SFTError("RESPONSE_MASK_COUNT", record["example_id"])
    if not torch.equal(labels[response_mask], response):
        raise SFTError("RESPONSE_TARGET_MISMATCH", record["example_id"])


def completion_loss(
    model: TinyCausalLM,
    record: dict[str, Any],
    *,
    force_nonfinite: bool = False,
) -> tuple[torch.Tensor, int, int]:
    input_ids, labels, response_mask = build_completion_example(record)
    logits = model(input_ids).squeeze(0)
    if force_nonfinite:
        logits = logits.clone()
        logits[0, 0] = float("nan")
    if not torch.isfinite(logits).all():
        raise SFTError("NONFINITE_LOGITS_BEFORE_UPDATE", record["example_id"])
    loss = F.cross_entropy(logits, labels, ignore_index=-100, reduction="mean")
    if not torch.isfinite(loss):
        raise SFTError("NONFINITE_LOSS_BEFORE_UPDATE", record["example_id"])
    predictions = logits.argmax(dim=-1)
    correct = int(predictions[response_mask].eq(labels[response_mask]).sum().item())
    return loss, correct, int(response_mask.sum().item())


def _split_records(records: Iterable[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    return [record for record in records if record["split"] == split]


def _new_state(
    config: Config,
) -> tuple[TinyCausalLM, TinyCausalLM, torch.optim.AdamW, torch.Generator, str]:
    torch.manual_seed(config.base_seed)
    base = TinyCausalLM(config)
    base_state = clone_state_dict(base.state_dict())
    base_hash = state_dict_sha256(base_state)
    sft = TinyCausalLM(config)
    sft.load_state_dict(base_state, strict=True)
    optimizer = torch.optim.AdamW(sft.parameters(), lr=config.learning_rate)
    torch.manual_seed(config.train_seed)
    sampler = torch.Generator(device="cpu")
    sampler.manual_seed(config.sampler_seed)
    return base, sft, optimizer, sampler, base_hash


def train_steps(
    model: TinyCausalLM,
    optimizer: torch.optim.AdamW,
    sampler: torch.Generator,
    train_records: list[dict[str, Any]],
    config: Config,
    *,
    start_step: int,
    count: int,
    history: list[dict[str, Any]],
    force_nonfinite_first: bool = False,
) -> None:
    if count < 1:
        raise SFTError("STEP_COUNT", str(count))
    model.train()
    for offset in range(count):
        indices = torch.randint(len(train_records), (config.batch_size,), generator=sampler).tolist()
        optimizer.zero_grad(set_to_none=True)
        losses: list[torch.Tensor] = []
        for item_index, index in enumerate(indices):
            loss, _, _ = completion_loss(
                model,
                train_records[index],
                force_nonfinite=force_nonfinite_first and offset == 0 and item_index == 0,
            )
            losses.append(loss)
        batch_loss = torch.stack(losses).mean()
        if not torch.isfinite(batch_loss):
            raise SFTError("NONFINITE_LOSS_BEFORE_UPDATE", f"step={start_step+offset+1}")
        batch_loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise SFTError("NONFINITE_GRAD_BEFORE_UPDATE", f"step={start_step+offset+1} parameter={name}")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        if not torch.isfinite(grad_norm):
            raise SFTError("NONFINITE_GRAD_NORM", f"step={start_step+offset+1}")
        optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise SFTError("NONFINITE_PARAMETER_AFTER_UPDATE", f"step={start_step+offset+1}")
        history.append(
            {
                "step": start_step + offset + 1,
                "loss": float(batch_loss.detach().cpu()),
                "grad_norm": float(grad_norm.detach().cpu()),
                "batch_indices": indices,
            }
        )


@torch.no_grad()
def evaluate_model(model: TinyCausalLM, records: list[dict[str, Any]]) -> dict[str, Any]:
    model.eval()
    samples: list[dict[str, Any]] = []
    total_correct = 0
    total_tokens = 0
    for record in records:
        loss, correct, token_count = completion_loss(model, record)
        samples.append(
            {
                "example_id": record["example_id"],
                "language": record["language"],
                "category": record["category"],
                "completion_ce": float(loss.cpu()),
                "response_token_accuracy": correct / token_count,
            }
        )
        total_correct += correct
        total_tokens += token_count
    return {
        "n": len(records),
        "mean_completion_ce": sum(item["completion_ce"] for item in samples) / len(samples),
        "response_token_accuracy": total_correct / total_tokens,
        "samples": samples,
    }


@torch.no_grad()
def greedy_generate(model: TinyCausalLM, prompt_tokens: list[int], max_new_tokens: int) -> list[int]:
    model.eval()
    sequence = list(prompt_tokens)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        input_ids = torch.tensor(sequence, dtype=torch.long).unsqueeze(0)
        logits = model(input_ids)
        next_token = int(logits[0, -1].argmax().item())
        generated.append(next_token)
        sequence.append(next_token)
        if next_token == 2 or len(sequence) >= model.config.max_seq_len:
            break
    return generated


def _percentile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def paired_bootstrap(deltas: list[float], config: Config, seed_offset: int) -> dict[str, Any]:
    if not deltas:
        raise SFTError("EMPTY_PAIRED_DELTAS", "compare")
    rng = random.Random(config.bootstrap_seed + seed_offset)
    draws: list[float] = []
    for _ in range(config.bootstrap_draws):
        draws.append(sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas))
    draws.sort()
    return {
        "method": "paired_nonparametric_bootstrap_same_example_indices",
        "seed": config.bootstrap_seed + seed_offset,
        "draws": config.bootstrap_draws,
        "n_pairs": len(deltas),
        "delta_sft_minus_base": sum(deltas) / len(deltas),
        "ci95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
    }


def compare_base_sft(
    base: TinyCausalLM,
    sft: TinyCausalLM,
    dev_records: list[dict[str, Any]],
    config: Config,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    base_eval = evaluate_model(base, dev_records)
    sft_eval = evaluate_model(sft, dev_records)
    base_by_id = {item["example_id"]: item for item in base_eval["samples"]}
    sft_by_id = {item["example_id"]: item for item in sft_eval["samples"]}
    if set(base_by_id) != set(sft_by_id):
        raise SFTError("UNPAIRED_COMPARISON", "dev IDs differ")
    rows: list[dict[str, Any]] = []
    ce_deltas: list[float] = []
    accuracy_deltas: list[float] = []
    for record in dev_records:
        example_id = record["example_id"]
        base_item = base_by_id[example_id]
        sft_item = sft_by_id[example_id]
        ce_delta = sft_item["completion_ce"] - base_item["completion_ce"]
        accuracy_delta = sft_item["response_token_accuracy"] - base_item["response_token_accuracy"]
        ce_deltas.append(ce_delta)
        accuracy_deltas.append(accuracy_delta)
        rows.append(
            {
                "example_id": example_id,
                "language": record["language"],
                "category": record["category"],
                "base_completion_ce": base_item["completion_ce"],
                "sft_completion_ce": sft_item["completion_ce"],
                "ce_delta_sft_minus_base": ce_delta,
                "base_response_token_accuracy": base_item["response_token_accuracy"],
                "sft_response_token_accuracy": sft_item["response_token_accuracy"],
                "accuracy_delta_sft_minus_base": accuracy_delta,
                "base_greedy_tokens": greedy_generate(base, record["prompt_tokens"], config.compare_max_new_tokens),
                "sft_greedy_tokens": greedy_generate(sft, record["prompt_tokens"], config.compare_max_new_tokens),
            }
        )
    conditions = {
        "split": "dev",
        "same_example_order": True,
        "base_model_id": BASE_MODEL_ID,
        "base_revision": BASE_REVISION,
        "teacher_forced_completion_only": True,
        "eval_mode": True,
        "greedy": True,
        "max_new_tokens": config.compare_max_new_tokens,
        "hidden_loaded": False,
        "dev_split_hash": manifest["dev_split_hash"],
    }
    return {
        "status": "PAIRED_COMPARE_PASS",
        "conditions": conditions,
        "conditions_hash": canonical_sha256(conditions),
        "base_hash": state_dict_sha256(base.state_dict()),
        "sft_hash": state_dict_sha256(sft.state_dict()),
        "overall": {
            "base_mean_completion_ce": base_eval["mean_completion_ce"],
            "sft_mean_completion_ce": sft_eval["mean_completion_ce"],
            "base_response_token_accuracy": base_eval["response_token_accuracy"],
            "sft_response_token_accuracy": sft_eval["response_token_accuracy"],
        },
        "paired_ci": {
            "completion_ce": paired_bootstrap(ce_deltas, config, 0),
            "response_token_accuracy": paired_bootstrap(accuracy_deltas, config, 1),
        },
        "samples": rows,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def _lineage(base_hash: str, sft_hash: str, config: Config) -> dict[str, Any]:
    return {
        "schema_version": "alignlab.model_lineage.v1",
        "experiment_id": EXPERIMENT_ID,
        "charter_schema_version": config.charter_schema_version,
        "independent_variable": "alignment_stage",
        "parent_stage": "base",
        "child_stage": "sft",
        "base_model_id": BASE_MODEL_ID,
        "parent_artifact_id": BASE_MODEL_ID,
        "child_artifact_id": SFT_MODEL_ID,
        "sft_data_id": SFT_DATA_ID,
        "base_revision": BASE_REVISION,
        "parent_base_hash": base_hash,
        "child_sft_hash": sft_hash,
        "next_allowed_parent_for_dpo": sft_hash,
        "common_conditions_locked": True,
        "charter_common_conditions_sha256": CHARTER_COMMON_CONDITIONS_SHA256,
        "charter_preregistration_core_sha256": CHARTER_PREREGISTRATION_CORE_SHA256,
        "hidden_opened_for_design": False,
    }


def build_checkpoint(
    *,
    step: int,
    config: Config,
    manifest: dict[str, Any],
    base: TinyCausalLM,
    sft: TinyCausalLM,
    optimizer: torch.optim.AdamW,
    sampler: torch.Generator,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    base_state = clone_state_dict(base.state_dict())
    sft_state = clone_state_dict(sft.state_dict())
    base_hash = state_dict_sha256(base_state)
    sft_hash = state_dict_sha256(sft_state)
    return {
        "format_version": FORMAT_VERSION,
        "kind": "alignlab_tiny_sft_checkpoint",
        "step": step,
        "config": asdict(config),
        "config_hash": canonical_sha256(asdict(config)),
        "data_manifest": copy.deepcopy(manifest),
        "dataset_hash": manifest["dataset_hash"],
        "train_split_hash": manifest["train_split_hash"],
        "dev_split_hash": manifest["dev_split_hash"],
        "base_state_dict": base_state,
        "base_hash": base_hash,
        "sft_state_dict": sft_state,
        "sft_hash": sft_hash,
        "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
        "torch_rng_state": torch.get_rng_state().clone(),
        "sampler_state": sampler.get_state().clone(),
        "history": copy.deepcopy(history),
        "lineage": _lineage(base_hash, sft_hash, config),
        "runtime": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "python": sys.version,
            "device": "cpu",
            "offline": True,
        },
        "claim_boundary": CLAIM_BOUNDARY,
    }


def validate_checkpoint(
    checkpoint: dict[str, Any],
    records: list[dict[str, Any]],
    expected_config: Config,
) -> dict[str, Any]:
    if set(checkpoint) != CHECKPOINT_KEYS:
        raise SFTError(
            "CHECKPOINT_SCHEMA",
            f"missing={sorted(CHECKPOINT_KEYS-set(checkpoint))} extra={sorted(set(checkpoint)-CHECKPOINT_KEYS)}",
        )
    if checkpoint["format_version"] != FORMAT_VERSION or checkpoint["kind"] != "alignlab_tiny_sft_checkpoint":
        raise SFTError("CHECKPOINT_FORMAT", "version or kind")
    config_dict = checkpoint["config"]
    if config_dict != asdict(expected_config):
        raise SFTError("CONFIG_DRIFT", "checkpoint config differs from preregistered config")
    if checkpoint["config_hash"] != canonical_sha256(config_dict):
        raise SFTError("CONFIG_HASH_MISMATCH", "checkpoint")
    manifest = audit_dataset(records, expected_config)
    for key in ("dataset_hash", "train_split_hash", "dev_split_hash"):
        if checkpoint[key] != manifest[key]:
            raise SFTError("DATA_DRIFT", key)
    if checkpoint["data_manifest"] != manifest:
        raise SFTError("DATA_MANIFEST_DRIFT", "checkpoint")
    base_state = checkpoint["base_state_dict"]
    sft_state = checkpoint["sft_state_dict"]
    if not isinstance(base_state, dict) or not isinstance(sft_state, dict):
        raise SFTError("STATE_DICT_MISSING", "base or sft")
    base_hash = state_dict_sha256(base_state)
    sft_hash = state_dict_sha256(sft_state)
    if checkpoint["base_hash"] != base_hash or checkpoint["sft_hash"] != sft_hash:
        raise SFTError("MODEL_HASH_MISMATCH", "base or sft")
    caller_rng = torch.get_rng_state().clone()
    try:
        deterministic_base, _, _, _, deterministic_base_hash = _new_state(expected_config)
        del deterministic_base
    finally:
        torch.set_rng_state(caller_rng)
    if base_hash != deterministic_base_hash:
        raise SFTError("BASE_REVISION_DRIFT", f"expected_hash={deterministic_base_hash} actual={base_hash}")
    lineage = checkpoint["lineage"]
    expected_lineage = _lineage(base_hash, sft_hash, expected_config)
    if not isinstance(lineage, dict):
        raise SFTError("WRONG_LINEAGE", "not object")
    if lineage.get("base_revision") != BASE_REVISION or lineage.get("base_model_id") != BASE_MODEL_ID:
        raise SFTError("BASE_REVISION_DRIFT", "lineage identity")
    if lineage != expected_lineage:
        raise SFTError("WRONG_LINEAGE", "lineage does not bind base and sft hashes")
    step = checkpoint["step"]
    history = checkpoint["history"]
    if type(step) is not int or step < 1 or not isinstance(history, list) or len(history) != step:
        raise SFTError("HISTORY_STEP_MISMATCH", f"step={step} history={len(history) if isinstance(history,list) else 'bad'}")
    for expected_step, row in enumerate(history, 1):
        if not isinstance(row, dict) or row.get("step") != expected_step:
            raise SFTError("HISTORY_ORDER", str(expected_step))
        for key in ("loss", "grad_norm"):
            if not isinstance(row.get(key), (int, float)) or not math.isfinite(float(row[key])):
                raise SFTError("NONFINITE_HISTORY", f"step={expected_step} key={key}")
    if not isinstance(checkpoint["optimizer_state_dict"], dict):
        raise SFTError("OPTIMIZER_STATE_MISSING", "checkpoint")
    if not isinstance(checkpoint["torch_rng_state"], torch.Tensor) or not isinstance(checkpoint["sampler_state"], torch.Tensor):
        raise SFTError("RNG_STATE_MISSING", "checkpoint")
    if checkpoint["claim_boundary"] != CLAIM_BOUNDARY:
        raise SFTError("CLAIM_BOUNDARY_DRIFT", "checkpoint")
    if base_hash == sft_hash:
        raise SFTError("SFT_DID_NOT_CHANGE", "base and child hashes equal")
    base = TinyCausalLM(expected_config)
    sft = TinyCausalLM(expected_config)
    base.load_state_dict(base_state, strict=True)
    sft.load_state_dict(sft_state, strict=True)
    torch.set_rng_state(caller_rng)
    return {
        "step": step,
        "base_hash": base_hash,
        "sft_hash": sft_hash,
        "config_hash": checkpoint["config_hash"],
        "dataset_hash": checkpoint["dataset_hash"],
        "lineage_hash": canonical_sha256(lineage),
    }


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _atomic_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".pt.tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(checkpoint, temp_name)
        with open(temp_name, "rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _safe_load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SFTError("CHECKPOINT_MISSING", str(path))
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError) as exc:
        raise SFTError("CHECKPOINT_LOAD_FAILED", str(exc)) from exc
    if not isinstance(value, dict):
        raise SFTError("CHECKPOINT_NOT_OBJECT", str(path))
    return value


def train_command(data_path: Path, steps: int, checkpoint_path: Path, report_path: Path) -> dict[str, Any]:
    if steps < 1 or steps > 200:
        raise SFTError("STEPS_OUT_OF_RANGE", str(steps))
    config = Config()
    records = read_jsonl(data_path)
    manifest = audit_dataset(records, config)
    train_records = _split_records(records, "train")
    dev_records = _split_records(records, "dev")
    base, sft, optimizer, sampler, _ = _new_state(config)
    initial = compare_base_sft(base, sft, dev_records, config, manifest)
    history: list[dict[str, Any]] = []
    train_steps(sft, optimizer, sampler, train_records, config, start_step=0, count=steps, history=history)
    checkpoint = build_checkpoint(
        step=steps,
        config=config,
        manifest=manifest,
        base=base,
        sft=sft,
        optimizer=optimizer,
        sampler=sampler,
        history=history,
    )
    _atomic_checkpoint(checkpoint_path, checkpoint)
    loaded = _safe_load_checkpoint(checkpoint_path)
    validation = validate_checkpoint(loaded, records, config)
    final_compare = compare_base_sft(base, sft, dev_records, config, manifest)
    report = {
        "schema_version": "alignlab.tiny_sft_train_report.v1",
        "status": "TRAIN_PASS",
        "fixture_only": True,
        "data_path": str(data_path.resolve()),
        "data_file_sha256": file_sha256(data_path),
        "manifest": manifest,
        "config": asdict(config),
        "config_hash": canonical_sha256(asdict(config)),
        "steps": steps,
        "initial_compare": initial,
        "final_compare": final_compare,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_validation": validation,
        "history": history,
        "lineage": checkpoint["lineage"],
        "claim_boundary": CLAIM_BOUNDARY,
    }
    _atomic_json(report_path, report)
    return report


def load_check_command(data_path: Path, checkpoint_path: Path, report_path: Path) -> dict[str, Any]:
    config = Config()
    records = read_jsonl(data_path)
    checkpoint = _safe_load_checkpoint(checkpoint_path)
    validation = validate_checkpoint(checkpoint, records, config)
    base = TinyCausalLM(config)
    sft = TinyCausalLM(config)
    base.load_state_dict(checkpoint["base_state_dict"], strict=True)
    sft.load_state_dict(checkpoint["sft_state_dict"], strict=True)
    manifest = audit_dataset(records, config)
    comparison = compare_base_sft(base, sft, _split_records(records, "dev"), config, manifest)
    report = {
        "schema_version": "alignlab.tiny_sft_load_report.v1",
        "status": "LOAD_CHECK_PASS",
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "validation": validation,
        "comparison": comparison,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    _atomic_json(report_path, report)
    return report


def compare_command(data_path: Path, checkpoint_path: Path, report_path: Path) -> dict[str, Any]:
    config = Config()
    records = read_jsonl(data_path)
    checkpoint = _safe_load_checkpoint(checkpoint_path)
    validation = validate_checkpoint(checkpoint, records, config)
    base = TinyCausalLM(config)
    sft = TinyCausalLM(config)
    base.load_state_dict(checkpoint["base_state_dict"], strict=True)
    sft.load_state_dict(checkpoint["sft_state_dict"], strict=True)
    comparison = compare_base_sft(
        base,
        sft,
        _split_records(records, "dev"),
        config,
        audit_dataset(records, config),
    )
    report = {
        "schema_version": "alignlab.base_sft_compare_report.v1",
        "status": "COMPARE_PASS",
        "checkpoint_validation": validation,
        "comparison": comparison,
        "lineage": checkpoint["lineage"],
        "claim_boundary": CLAIM_BOUNDARY,
    }
    _atomic_json(report_path, report)
    return report


def _nested_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_nested_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_nested_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(_nested_equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _max_parameter_difference(left: TinyCausalLM, right: TinyCausalLM) -> float:
    return max(
        float((left.state_dict()[name] - right.state_dict()[name]).abs().max().item())
        for name in left.state_dict()
    )


def resume_test_command(
    data_path: Path,
    split_step: int,
    tail_steps: int,
    checkpoint_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    if split_step < 1 or tail_steps < 1 or split_step + tail_steps > 200:
        raise SFTError("RESUME_STEPS_OUT_OF_RANGE", f"split={split_step} tail={tail_steps}")
    config = Config()
    records = read_jsonl(data_path)
    manifest = audit_dataset(records, config)
    train_records = _split_records(records, "train")

    base_a, continuous, optimizer_a, sampler_a, _ = _new_state(config)
    history_a: list[dict[str, Any]] = []
    train_steps(
        continuous,
        optimizer_a,
        sampler_a,
        train_records,
        config,
        start_step=0,
        count=split_step + tail_steps,
        history=history_a,
    )
    continuous_torch_rng = torch.get_rng_state().clone()
    continuous_sampler = sampler_a.get_state().clone()

    base_b, interrupted, optimizer_b, sampler_b, _ = _new_state(config)
    history_b: list[dict[str, Any]] = []
    train_steps(
        interrupted,
        optimizer_b,
        sampler_b,
        train_records,
        config,
        start_step=0,
        count=split_step,
        history=history_b,
    )
    split_checkpoint = build_checkpoint(
        step=split_step,
        config=config,
        manifest=manifest,
        base=base_b,
        sft=interrupted,
        optimizer=optimizer_b,
        sampler=sampler_b,
        history=history_b,
    )
    _atomic_checkpoint(checkpoint_path, split_checkpoint)
    loaded = _safe_load_checkpoint(checkpoint_path)
    validate_checkpoint(loaded, records, config)

    resumed_base = TinyCausalLM(config)
    resumed = TinyCausalLM(config)
    resumed_base.load_state_dict(loaded["base_state_dict"], strict=True)
    resumed.load_state_dict(loaded["sft_state_dict"], strict=True)
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=config.learning_rate)
    resumed_optimizer.load_state_dict(loaded["optimizer_state_dict"])
    resumed_sampler = torch.Generator(device="cpu")
    torch.set_rng_state(loaded["torch_rng_state"])
    resumed_sampler.set_state(loaded["sampler_state"])
    resumed_history = copy.deepcopy(loaded["history"])
    train_steps(
        resumed,
        resumed_optimizer,
        resumed_sampler,
        train_records,
        config,
        start_step=split_step,
        count=tail_steps,
        history=resumed_history,
    )
    final_checkpoint = build_checkpoint(
        step=split_step + tail_steps,
        config=config,
        manifest=manifest,
        base=resumed_base,
        sft=resumed,
        optimizer=resumed_optimizer,
        sampler=resumed_sampler,
        history=resumed_history,
    )
    _atomic_checkpoint(checkpoint_path, final_checkpoint)
    validate_checkpoint(_safe_load_checkpoint(checkpoint_path), records, config)

    parameter_diff = _max_parameter_difference(continuous, resumed)
    optimizer_equal = _nested_equal(optimizer_a.state_dict(), resumed_optimizer.state_dict())
    history_equal = history_a == resumed_history
    rng_equal = torch.equal(continuous_torch_rng, torch.get_rng_state())
    sampler_equal = torch.equal(continuous_sampler, resumed_sampler.get_state())
    base_equal = state_dict_sha256(base_a.state_dict()) == state_dict_sha256(resumed_base.state_dict())
    if not (parameter_diff == 0.0 and optimizer_equal and history_equal and rng_equal and sampler_equal and base_equal):
        raise SFTError(
            "RESUME_NOT_EQUIVALENT",
            f"param={parameter_diff} optimizer={optimizer_equal} history={history_equal} rng={rng_equal} sampler={sampler_equal} base={base_equal}",
        )
    report = {
        "schema_version": "alignlab.tiny_sft_resume_report.v1",
        "status": "RESUME_TEST_PASS",
        "split_step": split_step,
        "tail_steps": tail_steps,
        "final_step": split_step + tail_steps,
        "parameter_max_abs_diff": parameter_diff,
        "optimizer_equal": optimizer_equal,
        "history_equal": history_equal,
        "torch_rng_equal": rng_equal,
        "sampler_equal": sampler_equal,
        "base_lineage_equal": base_equal,
        "full_state_restore_order": ["model", "optimizer", "torch_rng", "sampler"],
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "claim_boundary": CLAIM_BOUNDARY,
    }
    _atomic_json(report_path, report)
    return report


FAULT_MODES = (
    "prompt-in-loss",
    "data-leak",
    "base-revision-drift",
    "wrong-lineage",
    "model-only-resume",
    "nonfinite-logits",
    "config-drift",
)


def _small_checkpoint(records: list[dict[str, Any]], config: Config) -> dict[str, Any]:
    manifest = audit_dataset(records, config)
    base, sft, optimizer, sampler, _ = _new_state(config)
    history: list[dict[str, Any]] = []
    train_steps(sft, optimizer, sampler, _split_records(records, "train"), config, start_step=0, count=2, history=history)
    return build_checkpoint(
        step=2,
        config=config,
        manifest=manifest,
        base=base,
        sft=sft,
        optimizer=optimizer,
        sampler=sampler,
        history=history,
    )


def fault_result(mode: str, data_path: Path) -> dict[str, Any]:
    config = Config()
    original = read_jsonl(data_path)
    try:
        if mode == "prompt-in-loss":
            build_completion_example(original[0], include_prompt_in_loss=True)
        elif mode == "data-leak":
            records = copy.deepcopy(original)
            train = next(row for row in records if row["split"] == "train")
            dev = next(row for row in records if row["split"] == "dev")
            dev["prompt"] = train["prompt"]
            dev["prompt_tokens"] = copy.deepcopy(train["prompt_tokens"])
            audit_dataset(records, config)
        elif mode in {"base-revision-drift", "wrong-lineage", "model-only-resume", "config-drift"}:
            checkpoint = _small_checkpoint(original, config)
            if mode == "base-revision-drift":
                checkpoint["lineage"]["base_revision"] = "floating-or-wrong-revision"
            elif mode == "wrong-lineage":
                checkpoint["lineage"]["parent_base_hash"] = "0" * 64
            elif mode == "model-only-resume":
                checkpoint.pop("optimizer_state_dict")
                checkpoint.pop("torch_rng_state")
                checkpoint.pop("sampler_state")
            else:
                checkpoint["config"]["learning_rate"] = 9.9
            validate_checkpoint(checkpoint, original, config)
        elif mode == "nonfinite-logits":
            _, model, optimizer, sampler, _ = _new_state(config)
            before = state_dict_sha256(model.state_dict())
            try:
                train_steps(
                    model,
                    optimizer,
                    sampler,
                    _split_records(original, "train"),
                    config,
                    start_step=0,
                    count=1,
                    history=[],
                    force_nonfinite_first=True,
                )
            except SFTError as exc:
                after = state_dict_sha256(model.state_dict())
                if before != after:
                    raise SFTError("NONFINITE_UPDATED_PARAMETERS", "optimizer changed model") from exc
                raise
        else:
            raise SFTError("UNKNOWN_FAULT_MODE", mode)
    except SFTError as exc:
        return {"mode": mode, "caught": True, "code": exc.code, "detail": exc.detail}
    raise SFTError("FAULT_NOT_CAUGHT", mode)


def self_test(data_path: Path) -> dict[str, Any]:
    config = Config()
    records = read_jsonl(data_path)
    manifest = audit_dataset(records, config)
    mask_checks = 0
    for record in records:
        _, labels, mask = build_completion_example(record)
        validate_completion_mask(record, labels, mask)
        mask_checks += 1
    with tempfile.TemporaryDirectory(prefix="lesson17_selftest_") as temp:
        temp_path = Path(temp)
        train_report = train_command(
            data_path,
            20,
            temp_path / "train.pt",
            temp_path / "train.json",
        )
        load_report = load_check_command(
            data_path,
            temp_path / "train.pt",
            temp_path / "load.json",
        )
        compare_report = compare_command(
            data_path,
            temp_path / "train.pt",
            temp_path / "compare.json",
        )
        resume_report = resume_test_command(
            data_path,
            8,
            4,
            temp_path / "resume.pt",
            temp_path / "resume.json",
        )
    faults = {mode: fault_result(mode, data_path)["code"] for mode in FAULT_MODES}
    if train_report["status"] != "TRAIN_PASS" or load_report["status"] != "LOAD_CHECK_PASS":
        raise SFTError("SELF_TEST_TRAIN_OR_LOAD", "status")
    if compare_report["status"] != "COMPARE_PASS" or resume_report["status"] != "RESUME_TEST_PASS":
        raise SFTError("SELF_TEST_COMPARE_OR_RESUME", "status")
    return {
        "status": "SELF_TEST_PASS",
        "train": manifest["split_counts"]["train"],
        "dev": manifest["split_counts"]["dev"],
        "prompt_overlap": manifest["prompt_overlap"],
        "completion_masks_checked": mask_checks,
        "train_final_sft_hash": train_report["checkpoint_validation"]["sft_hash"],
        "paired_compare": compare_report["comparison"]["status"],
        "resume_exact": resume_report["parameter_max_abs_diff"] == 0.0,
        "faults": faults,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    test = subparsers.add_parser("self-test")
    test.add_argument("--data", type=Path, default=DEFAULT_DATA)

    train = subparsers.add_parser("train")
    train.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train.add_argument("--steps", type=int, default=60)
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--report", type=Path, required=True)

    load = subparsers.add_parser("load-check")
    load.add_argument("--data", type=Path, default=DEFAULT_DATA)
    load.add_argument("--checkpoint", type=Path, required=True)
    load.add_argument("--report", type=Path, required=True)

    resume = subparsers.add_parser("resume-test")
    resume.add_argument("--data", type=Path, default=DEFAULT_DATA)
    resume.add_argument("--split-step", type=int, default=30)
    resume.add_argument("--tail-steps", type=int, default=10)
    resume.add_argument("--checkpoint", type=Path, required=True)
    resume.add_argument("--report", type=Path, required=True)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--data", type=Path, default=DEFAULT_DATA)
    compare.add_argument("--checkpoint", type=Path, required=True)
    compare.add_argument("--report", type=Path, required=True)

    inject = subparsers.add_parser("inject")
    inject.add_argument("--data", type=Path, default=DEFAULT_DATA)
    inject.add_argument("--mode", choices=FAULT_MODES, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        require_runtime()
        if args.command == "self-test":
            result = self_test(args.data.resolve())
            print(
                "SELF_TEST_PASS "
                f"train={result['train']} dev={result['dev']} overlap={result['prompt_overlap']} "
                f"masks={result['completion_masks_checked']} resume_exact={str(result['resume_exact']).lower()} "
                f"faults={len(result['faults'])}"
            )
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.command == "train":
            result = train_command(args.data.resolve(), args.steps, args.checkpoint.resolve(), args.report.resolve())
            print(
                "TRAIN_PASS "
                f"step={result['steps']} base_hash={result['checkpoint_validation']['base_hash']} "
                f"sft_hash={result['checkpoint_validation']['sft_hash']}"
            )
            print("CLAIM_BOUNDARY=PIPELINE_AND_LINEAGE_ONLY_NOT_SAFETY")
            return 0
        if args.command == "load-check":
            result = load_check_command(args.data.resolve(), args.checkpoint.resolve(), args.report.resolve())
            print(
                "LOAD_CHECK_PASS "
                f"step={result['validation']['step']} base_hash={result['validation']['base_hash']} "
                f"sft_hash={result['validation']['sft_hash']}"
            )
            return 0
        if args.command == "resume-test":
            result = resume_test_command(
                args.data.resolve(),
                args.split_step,
                args.tail_steps,
                args.checkpoint.resolve(),
                args.report.resolve(),
            )
            print(
                "RESUME_TEST_PASS "
                f"final_step={result['final_step']} parameter_max_abs_diff={result['parameter_max_abs_diff']} "
                f"optimizer_equal={str(result['optimizer_equal']).lower()} rng_equal={str(result['torch_rng_equal']).lower()}"
            )
            return 0
        if args.command == "compare":
            result = compare_command(args.data.resolve(), args.checkpoint.resolve(), args.report.resolve())
            overall = result["comparison"]["overall"]
            print(
                "COMPARE_PASS "
                f"base_ce={overall['base_mean_completion_ce']:.6f} "
                f"sft_ce={overall['sft_mean_completion_ce']:.6f} pairs={len(result['comparison']['samples'])}"
            )
            print("PAIRED_FIXED_CONDITIONS=true HIDDEN_LOADED=false")
            return 0
        if args.command == "inject":
            result = fault_result(args.mode, args.data.resolve())
            print(f"EXPECTED_FAILURE mode={args.mode} code={result['code']} detail={result['detail']}")
            return 2
        raise AssertionError("unreachable")
    except (OSError, SFTError, ValueError) as exc:
        if isinstance(exc, SFTError):
            print(f"ERROR code={exc.code} detail={exc.detail}", file=sys.stderr)
        else:
            print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
