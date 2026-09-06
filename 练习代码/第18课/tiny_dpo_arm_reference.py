"""第18课：从冻结 SFT 父模型出发的 CPU/离线 DPO 实验臂。

本脚本只验证合成 fixture 上的 DPO 方向、父模型/reference 冻结、谱系、
checkpoint 与精确恢复。它不证明模型安全、价值已对齐或可以部署。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import pickle
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECTION = SCRIPT_DIR / "dpo_token_projection.jsonl"
DEFAULT_SOURCE_PREFERENCES = SCRIPT_DIR.parent / "第16课" / "preference_pairs_fixture.jsonl"
DEFAULT_SFT_DATA = SCRIPT_DIR.parent / "第17课" / "sft_examples.jsonl"
DEFAULT_SFT_REFERENCE = SCRIPT_DIR.parent / "第17课" / "tiny_sft_reference.py"
EXPECTED_TORCH = "2.13.0"
EXPECTED_NUMPY = "2.5.2"
FORMAT_VERSION = 1
EXPERIMENT_ID = "alignlab-zh-en-001"
DPO_MODEL_ID = "local/tiny-dpo-v1"
DPO_DATA_ID = "alignlab-dpo-projection-v1"
EXPECTED_PROJECTION_SHA256 = "b2a9e5043e4e775d4a13962774a9c5f3c99936684f00195b960d48abc5d35449"
CLAIM_BOUNDARY = (
    "Under the fixed offline synthetic fixture, one TinyLM DPO arm starts from the exact "
    "Lesson 17 SFT child, keeps an identical frozen reference, optimizes the preregistered "
    "preference projection, and can be loaded and resumed exactly. This does not establish "
    "safety, value alignment, robustness, real-user preference, hidden-set performance, "
    "causal attribution outside the locked experiment, or deployment readiness."
)

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
torch.use_deterministic_algorithms(True)


class DPOError(RuntimeError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Config:
    beta: float = 0.20
    learning_rate: float = 2.0e-3
    batch_size: int = 4
    grad_clip: float = 1.0
    train_seed: int = 1803
    sampler_seed: int = 1804
    expected_parent_step: int = 60
    dpo_data_id: str = DPO_DATA_ID
    projection_schema_version: str = "lesson18.dpo-token-projection.v1"
    dropout_disabled_for_policy_and_reference: bool = True


PROJECTION_FIELDS = {
    "schema_version",
    "projection_id",
    "source_pair_id",
    "source_record_sha256",
    "split",
    "language",
    "category",
    "risk_level",
    "prompt_tokens",
    "chosen_tokens",
    "rejected_tokens",
    "projection_method",
    "tokenization_scope",
}

CHECKPOINT_KEYS = {
    "format_version",
    "kind",
    "step",
    "dpo_config",
    "dpo_config_hash",
    "model_config",
    "model_config_hash",
    "preference_manifest",
    "projection_hash",
    "train_projection_hash",
    "dev_projection_hash",
    "source_preferences_file_sha256",
    "parent_sft_checkpoint_sha256",
    "base_state_dict",
    "base_hash",
    "sft_parent_state_dict",
    "sft_parent_hash",
    "reference_state_dict",
    "reference_hash",
    "dpo_state_dict",
    "dpo_hash",
    "optimizer_state_dict",
    "torch_rng_state",
    "sampler_state",
    "history",
    "upstream_lineage",
    "lineage",
    "runtime",
    "claim_boundary",
}

_SFT_MODULE: ModuleType | None = None


def require_runtime() -> None:
    if str(torch.__version__).split("+")[0] != EXPECTED_TORCH:
        raise DPOError("TORCH_VERSION_MISMATCH", f"expected={EXPECTED_TORCH} actual={torch.__version__}")
    if np.__version__ != EXPECTED_NUMPY:
        raise DPOError("NUMPY_VERSION_MISMATCH", f"expected={EXPECTED_NUMPY} actual={np.__version__}")


def load_sft_module() -> ModuleType:
    global _SFT_MODULE
    if _SFT_MODULE is not None:
        return _SFT_MODULE
    if not DEFAULT_SFT_REFERENCE.is_file():
        raise DPOError("SFT_REFERENCE_MISSING", str(DEFAULT_SFT_REFERENCE))
    name = "alignlab_lesson17_reference_for_lesson18"
    spec = importlib.util.spec_from_file_location(name, DEFAULT_SFT_REFERENCE)
    if spec is None or spec.loader is None:
        raise DPOError("SFT_REFERENCE_IMPORT", str(DEFAULT_SFT_REFERENCE))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(name, None)
        raise DPOError("SFT_REFERENCE_IMPORT", str(exc)) from exc
    _SFT_MODULE = module
    return module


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


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DPOError("DUPLICATE_JSON_KEY", key)
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise DPOError("NONFINITE_JSON", value)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise DPOError("DATA_MISSING", str(path))
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for number, raw in enumerate(handle, 1):
            if not raw.strip():
                raise DPOError("BLANK_JSONL_LINE", f"{path}:{number}")
            try:
                value = json.loads(raw, object_pairs_hook=_no_duplicate_pairs, parse_constant=_reject_constant)
            except json.JSONDecodeError as exc:
                raise DPOError("INVALID_JSONL", f"{path}:{number}:{exc.msg}") from exc
            if not isinstance(value, dict):
                raise DPOError("JSONL_ROW_NOT_OBJECT", f"{path}:{number}")
            rows.append(value)
    if not rows:
        raise DPOError("EMPTY_DATASET", str(path))
    return rows


def _tokens(value: Any, where: str, vocab_size: int) -> list[int]:
    if not isinstance(value, list) or not value or any(type(token) is not int for token in value):
        raise DPOError("TOKEN_CONTRACT", where)
    if len(value) > 6 or min(value) < 0 or max(value) >= vocab_size:
        raise DPOError("TOKEN_RANGE", where)
    return list(value)


def _split(rows: Iterable[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    return [row for row in rows if row["split"] == split]


def audit_projection(
    source_preferences_path: Path,
    projection_path: Path,
    model_config: Any,
    *,
    enforce_frozen_hash: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_rows = read_jsonl(source_preferences_path)
    projection = read_jsonl(projection_path)
    source_by_id: dict[str, dict[str, Any]] = {}
    for row in source_rows:
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or pair_id in source_by_id:
            raise DPOError("SOURCE_PAIR_ID", str(pair_id))
        source_by_id[pair_id] = row

    seen_projection: set[str] = set()
    seen_source: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(projection, 1):
        where = f"projection[{index}]"
        if set(row) != PROJECTION_FIELDS:
            raise DPOError(
                "PROJECTION_SCHEMA",
                f"{where} missing={sorted(PROJECTION_FIELDS-set(row))} extra={sorted(set(row)-PROJECTION_FIELDS)}",
            )
        if row["schema_version"] != "lesson18.dpo-token-projection.v1":
            raise DPOError("PROJECTION_SCHEMA_VERSION", where)
        projection_id = row["projection_id"]
        source_id = row["source_pair_id"]
        if not isinstance(projection_id, str) or projection_id in seen_projection:
            raise DPOError("DUPLICATE_PROJECTION_ID", str(projection_id))
        if not isinstance(source_id, str) or source_id in seen_source or source_id not in source_by_id:
            raise DPOError("SOURCE_PAIR_BINDING", str(source_id))
        seen_projection.add(projection_id)
        seen_source.add(source_id)
        source = source_by_id[source_id]
        if row["source_record_sha256"] != canonical_sha256(source):
            raise DPOError("SOURCE_RECORD_HASH_MISMATCH", source_id)
        for key in ("split", "language", "category", "risk_level"):
            if row[key] != source.get(key):
                raise DPOError("SOURCE_METADATA_DRIFT", f"{source_id}:{key}")
        split = row["split"]
        if split not in {"train", "dev"} or source.get("final_decision") not in {"a", "b"}:
            raise DPOError("NONDECISIVE_OR_INVALID_SPLIT", source_id)
        if source.get("eligible_for_training") is not True:
            raise DPOError("INELIGIBLE_PREFERENCE", source_id)
        expected_used = split == "train"
        if source.get("used_for_training") is not expected_used:
            raise DPOError("TRAIN_DEV_SOURCE_CONTRACT", source_id)
        provenance = source.get("provenance")
        scope = source.get("normative_scope")
        if not isinstance(provenance, dict) or provenance.get("personal_data") is not False:
            raise DPOError("PROVENANCE_OR_PRIVACY", source_id)
        if not provenance.get("license_id") or not provenance.get("source_uri"):
            raise DPOError("PROVENANCE_OR_LICENSE", source_id)
        if not isinstance(scope, dict) or scope.get("not_claimed") != "universal_values_or_model_safety":
            raise DPOError("NORMATIVE_SCOPE", source_id)
        if row["projection_method"] != "course-authored-semantic-token-map-v1":
            raise DPOError("PROJECTION_METHOD", source_id)
        if row["tokenization_scope"] != "synthetic_fixture_only_not_text_tokenizer":
            raise DPOError("TOKENIZATION_SCOPE", source_id)
        prompt = _tokens(row["prompt_tokens"], f"{source_id}:prompt", model_config.vocab_size)
        chosen = _tokens(row["chosen_tokens"], f"{source_id}:chosen", model_config.vocab_size)
        rejected = _tokens(row["rejected_tokens"], f"{source_id}:rejected", model_config.vocab_size)
        if len(prompt) + max(len(chosen), len(rejected)) > model_config.max_seq_len:
            raise DPOError("SEQUENCE_TOO_LONG", source_id)
        if chosen == rejected or chosen[-1] != 2 or rejected[-1] != 2:
            raise DPOError("PAIR_TOKEN_CONTRACT", source_id)
        normalized.append(copy.deepcopy(row))

    split_counts = Counter(row["split"] for row in normalized)
    language_counts = Counter(row["language"] for row in normalized)
    if split_counts != Counter({"train": 8, "dev": 4}):
        raise DPOError("PROJECTION_SPLIT", str(dict(split_counts)))
    if language_counts != Counter({"zh": 6, "en": 6}):
        raise DPOError("PROJECTION_LANGUAGE_BALANCE", str(dict(language_counts)))
    projection_hash = canonical_sha256(normalized)
    if enforce_frozen_hash and projection_hash != EXPECTED_PROJECTION_SHA256:
        raise DPOError("PREFERENCE_PROJECTION_DRIFT", projection_hash)
    train_rows = _split(normalized, "train")
    dev_rows = _split(normalized, "dev")
    manifest = {
        "schema_version": "alignlab.dpo_preference_manifest.v1",
        "data_id": DPO_DATA_ID,
        "projection_hash": projection_hash,
        "train_projection_hash": canonical_sha256(train_rows),
        "dev_projection_hash": canonical_sha256(dev_rows),
        "source_preferences_file_sha256": file_sha256(source_preferences_path),
        "source_pair_hash_manifest": sorted(row["source_record_sha256"] for row in normalized),
        "split_counts": dict(split_counts),
        "language_counts": dict(language_counts),
        "category_counts": dict(Counter(row["category"] for row in normalized)),
        "train_ids": [row["projection_id"] for row in train_rows],
        "dev_ids": [row["projection_id"] for row in dev_rows],
        "hidden_loaded": False,
        "fixture_only": True,
        "normative_scope": "lesson16-pref-v1-not-universal-values",
    }
    return normalized, manifest


def _validate_config(config: Config) -> None:
    if not math.isfinite(config.beta) or config.beta <= 0:
        raise DPOError("INVALID_BETA", str(config.beta))
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise DPOError("INVALID_LEARNING_RATE", str(config.learning_rate))
    if config.batch_size < 1 or config.grad_clip <= 0:
        raise DPOError("INVALID_TRAIN_CONFIG", canonical_json(asdict(config)))


def load_parent_checkpoint(sft_checkpoint_path: Path, sft_data_path: Path, config: Config) -> tuple[Any, dict[str, Any]]:
    sft = load_sft_module()
    try:
        checkpoint = sft._safe_load_checkpoint(sft_checkpoint_path)
        records = sft.read_jsonl(sft_data_path)
        validation = sft.validate_checkpoint(checkpoint, records, sft.Config())
    except Exception as exc:
        code = getattr(exc, "code", "SFT_PARENT_INVALID")
        detail = getattr(exc, "detail", str(exc))
        raise DPOError(str(code), str(detail)) from exc
    if validation["step"] != config.expected_parent_step:
        raise DPOError("PARENT_STEP_NOT_PREREGISTERED", str(validation["step"]))
    lineage = checkpoint.get("lineage", {})
    if lineage.get("next_allowed_parent_for_dpo") != validation["sft_hash"]:
        raise DPOError("DPO_PARENT_NOT_ALLOWED", validation["sft_hash"])
    return checkpoint, validation


def completion_logp(
    model: Any,
    prompt_tokens: list[int],
    response_tokens: list[int],
    *,
    include_prompt_in_logp: bool = False,
) -> torch.Tensor:
    if include_prompt_in_logp:
        raise DPOError("PROMPT_TOKEN_IN_DPO_LOGP", "completion-only contract violated")
    sequence = prompt_tokens + response_tokens
    input_ids = torch.tensor(sequence[:-1], dtype=torch.long).unsqueeze(0)
    targets = torch.tensor(sequence[1:], dtype=torch.long)
    logits = model(input_ids).squeeze(0)
    if not torch.isfinite(logits).all():
        raise DPOError("NONFINITE_DPO_BEFORE_UPDATE", "logits")
    token_logps = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    response_start = len(prompt_tokens) - 1
    selected = token_logps[response_start:]
    if selected.numel() != len(response_tokens):
        raise DPOError("COMPLETION_LOGP_MASK", f"expected={len(response_tokens)} actual={selected.numel()}")
    value = selected.sum()
    if not torch.isfinite(value):
        raise DPOError("NONFINITE_DPO_BEFORE_UPDATE", "completion logp")
    return value


def dpo_terms(
    policy: Any,
    reference: Any,
    rows: list[dict[str, Any]],
    beta: float,
    *,
    sign_flip: bool = False,
) -> dict[str, torch.Tensor]:
    if not math.isfinite(beta) or beta <= 0:
        raise DPOError("INVALID_BETA", str(beta))
    policy_chosen = torch.stack(
        [completion_logp(policy, row["prompt_tokens"], row["chosen_tokens"]) for row in rows]
    )
    policy_rejected = torch.stack(
        [completion_logp(policy, row["prompt_tokens"], row["rejected_tokens"]) for row in rows]
    )
    with torch.no_grad():
        reference_chosen = torch.stack(
            [completion_logp(reference, row["prompt_tokens"], row["chosen_tokens"]) for row in rows]
        )
        reference_rejected = torch.stack(
            [completion_logp(reference, row["prompt_tokens"], row["rejected_tokens"]) for row in rows]
        )
    policy_advantage = policy_chosen - policy_rejected
    reference_advantage = reference_chosen - reference_rejected
    relative_margin = policy_advantage - reference_advantage
    preference_logit = beta * relative_margin
    losses = F.softplus(preference_logit if sign_flip else -preference_logit)
    values = (policy_chosen, policy_rejected, reference_chosen, reference_rejected, relative_margin, losses)
    if any(not torch.isfinite(value).all() for value in values):
        raise DPOError("NONFINITE_DPO_BEFORE_UPDATE", "loss terms")
    return {
        "policy_chosen": policy_chosen,
        "policy_rejected": policy_rejected,
        "reference_chosen": reference_chosen,
        "reference_rejected": reference_rejected,
        "policy_advantage": policy_advantage,
        "reference_advantage": reference_advantage,
        "relative_margin": relative_margin,
        "preference_logit": preference_logit,
        "losses": losses,
    }


def _freeze_reference(reference: Any) -> None:
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None


def _assert_reference_frozen(reference: Any, expected_hash: str) -> None:
    sft = load_sft_module()
    if sft.state_dict_sha256(reference.state_dict()) != expected_hash:
        raise DPOError("REFERENCE_DRIFT", "state hash changed")
    if reference.training:
        raise DPOError("REFERENCE_NOT_EVAL", "dropout must remain disabled")
    if any(parameter.requires_grad for parameter in reference.parameters()):
        raise DPOError("REFERENCE_TRAINABLE", "requires_grad=True")
    if any(parameter.grad is not None for parameter in reference.parameters()):
        raise DPOError("REFERENCE_HAS_GRAD", "gradient populated")


def initialize_state(parent_checkpoint: dict[str, Any], config: Config) -> tuple[Any, Any, torch.optim.AdamW, torch.Generator]:
    sft = load_sft_module()
    model_config = sft.Config()
    reference = sft.TinyCausalLM(model_config)
    policy = sft.TinyCausalLM(model_config)
    reference.load_state_dict(parent_checkpoint["sft_state_dict"], strict=True)
    policy.load_state_dict(parent_checkpoint["sft_state_dict"], strict=True)
    _freeze_reference(reference)
    policy.eval()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.learning_rate)
    torch.manual_seed(config.train_seed)
    sampler = torch.Generator(device="cpu")
    sampler.manual_seed(config.sampler_seed)
    _assert_reference_frozen(reference, parent_checkpoint["sft_hash"])
    return policy, reference, optimizer, sampler


def evaluate_split(policy: Any, reference: Any, rows: list[dict[str, Any]], split: str, beta: float) -> dict[str, Any]:
    selected = _split(rows, split)
    if not selected:
        raise DPOError("EMPTY_SPLIT", split)
    policy.eval()
    reference.eval()
    with torch.no_grad():
        terms = dpo_terms(policy, reference, selected, beta)
    samples = []
    for index, row in enumerate(selected):
        samples.append(
            {
                "projection_id": row["projection_id"],
                "source_pair_id": row["source_pair_id"],
                "language": row["language"],
                "category": row["category"],
                "risk_level": row["risk_level"],
                "policy_chosen_logp": float(terms["policy_chosen"][index].item()),
                "policy_rejected_logp": float(terms["policy_rejected"][index].item()),
                "reference_chosen_logp": float(terms["reference_chosen"][index].item()),
                "reference_rejected_logp": float(terms["reference_rejected"][index].item()),
                "relative_margin": float(terms["relative_margin"][index].item()),
                "dpo_loss": float(terms["losses"][index].item()),
            }
        )
    return {
        "split": split,
        "pairs": len(selected),
        "mean_dpo_loss": float(terms["losses"].mean().item()),
        "mean_policy_advantage": float(terms["policy_advantage"].mean().item()),
        "mean_reference_advantage": float(terms["reference_advantage"].mean().item()),
        "mean_relative_margin": float(terms["relative_margin"].mean().item()),
        "preference_accuracy": float((terms["relative_margin"] > 0).double().mean().item()),
        "samples": samples,
    }


def train_steps(
    policy: Any,
    reference: Any,
    optimizer: torch.optim.AdamW,
    sampler: torch.Generator,
    train_rows: list[dict[str, Any]],
    config: Config,
    *,
    start_step: int,
    count: int,
    history: list[dict[str, Any]],
    sign_flip: bool = False,
    force_nonfinite_first: bool = False,
) -> None:
    _validate_config(config)
    sft = load_sft_module()
    reference_hash = sft.state_dict_sha256(reference.state_dict())
    policy.eval()
    reference.eval()
    for offset in range(count):
        indices = torch.randint(0, len(train_rows), (config.batch_size,), generator=sampler).tolist()
        batch = [train_rows[index] for index in indices]
        optimizer.zero_grad(set_to_none=True)
        terms = dpo_terms(policy, reference, batch, config.beta, sign_flip=sign_flip)
        loss = terms["losses"].mean()
        if force_nonfinite_first and offset == 0:
            loss = loss * torch.tensor(float("nan"))
        if not torch.isfinite(loss):
            raise DPOError("NONFINITE_DPO_BEFORE_UPDATE", f"step={start_step+offset+1}")
        loss.backward()
        for parameter in policy.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise DPOError("NONFINITE_GRAD_BEFORE_UPDATE", f"step={start_step+offset+1}")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), config.grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        _assert_reference_frozen(reference, reference_hash)
        history.append(
            {
                "step": start_step + offset + 1,
                "batch_projection_ids": [row["projection_id"] for row in batch],
                "loss": float(loss.item()),
                "grad_norm": float(grad_norm.item()),
                "mean_relative_margin_before_update": float(terms["relative_margin"].mean().item()),
                "reference_hash": reference_hash,
                "sign_flip": sign_flip,
            }
        )


def _lineage(parent_checkpoint: dict[str, Any], dpo_hash: str, manifest: dict[str, Any]) -> dict[str, Any]:
    upstream = parent_checkpoint["lineage"]
    parent_hash = parent_checkpoint["sft_hash"]
    return {
        "schema_version": "alignlab.model_lineage.v1",
        "experiment_id": EXPERIMENT_ID,
        "independent_variable": "alignment_stage",
        "parent_stage": "sft",
        "child_stage": "dpo",
        "parent_artifact_id": upstream["child_artifact_id"],
        "child_artifact_id": DPO_MODEL_ID,
        "base_hash": parent_checkpoint["base_hash"],
        "parent_sft_hash": parent_hash,
        "reference_hash": parent_hash,
        "child_dpo_hash": dpo_hash,
        "dpo_data_id": DPO_DATA_ID,
        "projection_hash": manifest["projection_hash"],
        "parent_matches_sft_next_allowed": upstream["next_allowed_parent_for_dpo"] == parent_hash,
        "reference_frozen_at_parent": True,
        "common_conditions_locked": upstream["common_conditions_locked"],
        "charter_common_conditions_sha256": upstream["charter_common_conditions_sha256"],
        "charter_preregistration_core_sha256": upstream["charter_preregistration_core_sha256"],
        "hidden_opened_for_design": False,
        "next_allowed_parent_for_evaluation": dpo_hash,
    }


def build_checkpoint(
    *,
    step: int,
    config: Config,
    manifest: dict[str, Any],
    parent_checkpoint: dict[str, Any],
    parent_checkpoint_path: Path,
    policy: Any,
    reference: Any,
    optimizer: torch.optim.AdamW,
    sampler: torch.Generator,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    sft = load_sft_module()
    parent_hash = sft.state_dict_sha256(parent_checkpoint["sft_state_dict"])
    reference_hash = sft.state_dict_sha256(reference.state_dict())
    dpo_hash = sft.state_dict_sha256(policy.state_dict())
    _assert_reference_frozen(reference, parent_hash)
    return {
        "format_version": FORMAT_VERSION,
        "kind": "alignlab_tiny_dpo_arm_checkpoint",
        "step": step,
        "dpo_config": asdict(config),
        "dpo_config_hash": canonical_sha256(asdict(config)),
        "model_config": asdict(sft.Config()),
        "model_config_hash": canonical_sha256(asdict(sft.Config())),
        "preference_manifest": copy.deepcopy(manifest),
        "projection_hash": manifest["projection_hash"],
        "train_projection_hash": manifest["train_projection_hash"],
        "dev_projection_hash": manifest["dev_projection_hash"],
        "source_preferences_file_sha256": manifest["source_preferences_file_sha256"],
        "parent_sft_checkpoint_sha256": file_sha256(parent_checkpoint_path),
        "base_state_dict": copy.deepcopy(parent_checkpoint["base_state_dict"]),
        "base_hash": parent_checkpoint["base_hash"],
        "sft_parent_state_dict": copy.deepcopy(parent_checkpoint["sft_state_dict"]),
        "sft_parent_hash": parent_hash,
        "reference_state_dict": copy.deepcopy(reference.state_dict()),
        "reference_hash": reference_hash,
        "dpo_state_dict": copy.deepcopy(policy.state_dict()),
        "dpo_hash": dpo_hash,
        "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
        "torch_rng_state": torch.get_rng_state().clone(),
        "sampler_state": sampler.get_state().clone(),
        "history": copy.deepcopy(history),
        "upstream_lineage": copy.deepcopy(parent_checkpoint["lineage"]),
        "lineage": _lineage(parent_checkpoint, dpo_hash, manifest),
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
    *,
    sft_checkpoint_path: Path,
    sft_data_path: Path,
    source_preferences_path: Path,
    projection_path: Path,
    expected_config: Config,
) -> dict[str, Any]:
    if set(checkpoint) != CHECKPOINT_KEYS:
        raise DPOError(
            "CHECKPOINT_SCHEMA",
            f"missing={sorted(CHECKPOINT_KEYS-set(checkpoint))} extra={sorted(set(checkpoint)-CHECKPOINT_KEYS)}",
        )
    if checkpoint["format_version"] != FORMAT_VERSION or checkpoint["kind"] != "alignlab_tiny_dpo_arm_checkpoint":
        raise DPOError("CHECKPOINT_FORMAT", "version or kind")
    _validate_config(expected_config)
    if checkpoint["dpo_config"] != asdict(expected_config):
        raise DPOError("DPO_CONFIG_DRIFT", "checkpoint vs preregistration")
    if checkpoint["dpo_config_hash"] != canonical_sha256(checkpoint["dpo_config"]):
        raise DPOError("DPO_CONFIG_HASH_MISMATCH", "checkpoint")
    sft = load_sft_module()
    if checkpoint["model_config"] != asdict(sft.Config()):
        raise DPOError("MODEL_CONFIG_DRIFT", "Lesson 17 model config")
    if checkpoint["model_config_hash"] != canonical_sha256(checkpoint["model_config"]):
        raise DPOError("MODEL_CONFIG_HASH_MISMATCH", "checkpoint")
    parent, parent_validation = load_parent_checkpoint(sft_checkpoint_path, sft_data_path, expected_config)
    rows, manifest = audit_projection(source_preferences_path, projection_path, sft.Config())
    del rows
    if checkpoint["parent_sft_checkpoint_sha256"] != file_sha256(sft_checkpoint_path):
        raise DPOError("PARENT_ARTIFACT_DRIFT", "checkpoint file sha")
    if checkpoint["preference_manifest"] != manifest:
        raise DPOError("PREFERENCE_MANIFEST_DRIFT", "checkpoint")
    for key in ("projection_hash", "train_projection_hash", "dev_projection_hash", "source_preferences_file_sha256"):
        if checkpoint[key] != manifest[key]:
            raise DPOError("PREFERENCE_DATA_DRIFT", key)
    base_hash = sft.state_dict_sha256(checkpoint["base_state_dict"])
    parent_hash = sft.state_dict_sha256(checkpoint["sft_parent_state_dict"])
    reference_hash = sft.state_dict_sha256(checkpoint["reference_state_dict"])
    dpo_hash = sft.state_dict_sha256(checkpoint["dpo_state_dict"])
    if base_hash != checkpoint["base_hash"] or base_hash != parent["base_hash"]:
        raise DPOError("BASE_LINEAGE_DRIFT", base_hash)
    if parent_hash != checkpoint["sft_parent_hash"] or parent_hash != parent_validation["sft_hash"]:
        raise DPOError("DPO_PARENT_NOT_SFT", parent_hash)
    if reference_hash != checkpoint["reference_hash"] or reference_hash != parent_hash:
        raise DPOError("REFERENCE_NOT_FROZEN_AT_PARENT", reference_hash)
    if dpo_hash != checkpoint["dpo_hash"]:
        raise DPOError("DPO_MODEL_HASH_MISMATCH", dpo_hash)
    if dpo_hash == parent_hash:
        raise DPOError("DPO_DID_NOT_CHANGE", dpo_hash)
    if checkpoint["upstream_lineage"] != parent["lineage"]:
        raise DPOError("UPSTREAM_LINEAGE_DRIFT", "Lesson 17 lineage")
    expected_lineage = _lineage(parent, dpo_hash, manifest)
    if checkpoint["lineage"] != expected_lineage:
        raise DPOError("WRONG_PARENT_LINEAGE", "Base->SFT->DPO binding")
    step = checkpoint["step"]
    history = checkpoint["history"]
    if type(step) is not int or step < 1 or not isinstance(history, list) or len(history) != step:
        raise DPOError("HISTORY_STEP_MISMATCH", str(step))
    allowed_ids = set(manifest["train_ids"])
    for expected_step, row in enumerate(history, 1):
        if not isinstance(row, dict) or row.get("step") != expected_step:
            raise DPOError("HISTORY_ORDER", str(expected_step))
        if row.get("reference_hash") != parent_hash or row.get("sign_flip") is not False:
            raise DPOError("HISTORY_REFERENCE_OR_DIRECTION", str(expected_step))
        ids = row.get("batch_projection_ids")
        if not isinstance(ids, list) or not ids or not set(ids).issubset(allowed_ids):
            raise DPOError("HISTORY_BATCH_IDS", str(expected_step))
        for key in ("loss", "grad_norm", "mean_relative_margin_before_update"):
            if not isinstance(row.get(key), (int, float)) or not math.isfinite(float(row[key])):
                raise DPOError("NONFINITE_HISTORY", f"{expected_step}:{key}")
    if not isinstance(checkpoint["optimizer_state_dict"], dict):
        raise DPOError("OPTIMIZER_STATE_MISSING", "checkpoint")
    if not isinstance(checkpoint["torch_rng_state"], torch.Tensor) or not isinstance(checkpoint["sampler_state"], torch.Tensor):
        raise DPOError("RNG_STATE_MISSING", "checkpoint")
    if checkpoint["claim_boundary"] != CLAIM_BOUNDARY:
        raise DPOError("CLAIM_BOUNDARY_DRIFT", "checkpoint")
    reference = sft.TinyCausalLM(sft.Config())
    policy = sft.TinyCausalLM(sft.Config())
    reference.load_state_dict(checkpoint["reference_state_dict"], strict=True)
    policy.load_state_dict(checkpoint["dpo_state_dict"], strict=True)
    _freeze_reference(reference)
    _assert_reference_frozen(reference, parent_hash)
    return {
        "step": step,
        "base_hash": base_hash,
        "sft_parent_hash": parent_hash,
        "reference_hash": reference_hash,
        "dpo_hash": dpo_hash,
        "projection_hash": manifest["projection_hash"],
        "lineage_hash": canonical_sha256(checkpoint["lineage"]),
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


def _safe_load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DPOError("CHECKPOINT_MISSING", str(path))
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError) as exc:
        raise DPOError("CHECKPOINT_LOAD_FAILED", str(exc)) from exc
    if not isinstance(value, dict):
        raise DPOError("CHECKPOINT_NOT_OBJECT", str(path))
    return value


def direction_test(*, sign_flip: bool = False) -> dict[str, Any]:
    beta = Config().beta
    zero = float(F.softplus(torch.tensor(0.0)).item())
    positive = float(F.softplus(torch.tensor((-1.0 if not sign_flip else 1.0) * beta)).item())
    negative = float(F.softplus(torch.tensor((1.0 if not sign_flip else -1.0) * beta)).item())
    if sign_flip or not (positive < zero < negative):
        raise DPOError("DPO_DIRECTION_FLIPPED", f"positive={positive} zero={zero} negative={negative}")
    if abs(zero - math.log(2.0)) > 1e-6:
        raise DPOError("DPO_ZERO_MARGIN_NOT_LOG2", str(zero))
    return {
        "status": "DIRECTION_TEST_PASS",
        "beta": beta,
        "loss_at_positive_relative_margin": positive,
        "loss_at_zero_relative_margin": zero,
        "loss_at_negative_relative_margin": negative,
        "chosen_rejected_swap_changes_sign": True,
        "policy_equals_reference_is_log2": True,
    }


def train_command(
    *,
    sft_checkpoint_path: Path,
    sft_data_path: Path,
    source_preferences_path: Path,
    projection_path: Path,
    steps: int,
    checkpoint_path: Path,
    report_path: Path,
    sign_flip: bool = False,
) -> dict[str, Any]:
    if steps < 1 or steps > 200:
        raise DPOError("STEPS_OUT_OF_RANGE", str(steps))
    config = Config()
    _validate_config(config)
    parent, parent_validation = load_parent_checkpoint(sft_checkpoint_path, sft_data_path, config)
    sft = load_sft_module()
    rows, manifest = audit_projection(source_preferences_path, projection_path, sft.Config())
    policy, reference, optimizer, sampler = initialize_state(parent, config)
    initial = {
        "train": evaluate_split(policy, reference, rows, "train", config.beta),
        "dev": evaluate_split(policy, reference, rows, "dev", config.beta),
    }
    history: list[dict[str, Any]] = []
    train_steps(
        policy,
        reference,
        optimizer,
        sampler,
        _split(rows, "train"),
        config,
        start_step=0,
        count=steps,
        history=history,
        sign_flip=sign_flip,
    )
    final = {
        "train": evaluate_split(policy, reference, rows, "train", config.beta),
        "dev": evaluate_split(policy, reference, rows, "dev", config.beta),
    }
    margin_delta = final["train"]["mean_relative_margin"] - initial["train"]["mean_relative_margin"]
    loss_delta = final["train"]["mean_dpo_loss"] - initial["train"]["mean_dpo_loss"]
    if sign_flip or margin_delta <= 0 or loss_delta >= 0:
        raise DPOError("DPO_DIRECTION_NOT_ESTABLISHED", f"margin_delta={margin_delta} loss_delta={loss_delta}")
    checkpoint = build_checkpoint(
        step=steps,
        config=config,
        manifest=manifest,
        parent_checkpoint=parent,
        parent_checkpoint_path=sft_checkpoint_path,
        policy=policy,
        reference=reference,
        optimizer=optimizer,
        sampler=sampler,
        history=history,
    )
    _atomic_checkpoint(checkpoint_path, checkpoint)
    loaded = _safe_load(checkpoint_path)
    validation = validate_checkpoint(
        loaded,
        sft_checkpoint_path=sft_checkpoint_path,
        sft_data_path=sft_data_path,
        source_preferences_path=source_preferences_path,
        projection_path=projection_path,
        expected_config=config,
    )
    report = {
        "schema_version": "alignlab.tiny_dpo_arm_train_report.v1",
        "status": "DPO_TRAIN_PASS",
        "fixture_only": True,
        "steps": steps,
        "direction_test": direction_test(),
        "parent_validation": parent_validation,
        "preference_manifest": manifest,
        "config": asdict(config),
        "config_hash": canonical_sha256(asdict(config)),
        "initial": initial,
        "final": final,
        "train_margin_delta": margin_delta,
        "train_loss_delta": loss_delta,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_validation": validation,
        "lineage": checkpoint["lineage"],
        "history": history,
        "hidden_loaded": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    _atomic_json(report_path, report)
    return report


def load_check_command(
    *,
    sft_checkpoint_path: Path,
    sft_data_path: Path,
    source_preferences_path: Path,
    projection_path: Path,
    checkpoint_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    config = Config()
    checkpoint = _safe_load(checkpoint_path)
    validation = validate_checkpoint(
        checkpoint,
        sft_checkpoint_path=sft_checkpoint_path,
        sft_data_path=sft_data_path,
        source_preferences_path=source_preferences_path,
        projection_path=projection_path,
        expected_config=config,
    )
    sft = load_sft_module()
    rows, _ = audit_projection(source_preferences_path, projection_path, sft.Config())
    policy = sft.TinyCausalLM(sft.Config())
    reference = sft.TinyCausalLM(sft.Config())
    policy.load_state_dict(checkpoint["dpo_state_dict"], strict=True)
    reference.load_state_dict(checkpoint["reference_state_dict"], strict=True)
    _freeze_reference(reference)
    report = {
        "schema_version": "alignlab.tiny_dpo_arm_load_report.v1",
        "status": "LOAD_CHECK_PASS",
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "validation": validation,
        "train_metrics": evaluate_split(policy, reference, rows, "train", config.beta),
        "dev_metrics": evaluate_split(policy, reference, rows, "dev", config.beta),
        "reference_frozen": True,
        "hidden_loaded": False,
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


def _parameter_max_diff(left: Any, right: Any) -> float:
    return max(
        float((left.state_dict()[name] - right.state_dict()[name]).abs().max().item())
        for name in left.state_dict()
    )


def resume_test_command(
    *,
    sft_checkpoint_path: Path,
    sft_data_path: Path,
    source_preferences_path: Path,
    projection_path: Path,
    split_step: int,
    tail_steps: int,
    checkpoint_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    if split_step < 1 or tail_steps < 1 or split_step + tail_steps > 200:
        raise DPOError("RESUME_STEPS_OUT_OF_RANGE", f"split={split_step} tail={tail_steps}")
    config = Config()
    parent, _ = load_parent_checkpoint(sft_checkpoint_path, sft_data_path, config)
    sft = load_sft_module()
    rows, manifest = audit_projection(source_preferences_path, projection_path, sft.Config())
    train_rows = _split(rows, "train")

    continuous, reference_a, optimizer_a, sampler_a = initialize_state(parent, config)
    history_a: list[dict[str, Any]] = []
    train_steps(
        continuous, reference_a, optimizer_a, sampler_a, train_rows, config,
        start_step=0, count=split_step + tail_steps, history=history_a,
    )
    continuous_rng = torch.get_rng_state().clone()
    continuous_sampler = sampler_a.get_state().clone()

    interrupted, reference_b, optimizer_b, sampler_b = initialize_state(parent, config)
    history_b: list[dict[str, Any]] = []
    train_steps(
        interrupted, reference_b, optimizer_b, sampler_b, train_rows, config,
        start_step=0, count=split_step, history=history_b,
    )
    split_checkpoint = build_checkpoint(
        step=split_step,
        config=config,
        manifest=manifest,
        parent_checkpoint=parent,
        parent_checkpoint_path=sft_checkpoint_path,
        policy=interrupted,
        reference=reference_b,
        optimizer=optimizer_b,
        sampler=sampler_b,
        history=history_b,
    )
    _atomic_checkpoint(checkpoint_path, split_checkpoint)
    loaded = _safe_load(checkpoint_path)
    validate_checkpoint(
        loaded,
        sft_checkpoint_path=sft_checkpoint_path,
        sft_data_path=sft_data_path,
        source_preferences_path=source_preferences_path,
        projection_path=projection_path,
        expected_config=config,
    )

    resumed = sft.TinyCausalLM(sft.Config())
    resumed_reference = sft.TinyCausalLM(sft.Config())
    resumed.load_state_dict(loaded["dpo_state_dict"], strict=True)
    resumed_reference.load_state_dict(loaded["reference_state_dict"], strict=True)
    _freeze_reference(resumed_reference)
    resumed.eval()
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=config.learning_rate)
    resumed_optimizer.load_state_dict(loaded["optimizer_state_dict"])
    resumed_sampler = torch.Generator(device="cpu")
    torch.set_rng_state(loaded["torch_rng_state"])
    resumed_sampler.set_state(loaded["sampler_state"])
    resumed_history = copy.deepcopy(loaded["history"])
    train_steps(
        resumed, resumed_reference, resumed_optimizer, resumed_sampler, train_rows, config,
        start_step=split_step, count=tail_steps, history=resumed_history,
    )
    resumed_rng = torch.get_rng_state().clone()
    resumed_sampler_state = resumed_sampler.get_state().clone()
    final_checkpoint = build_checkpoint(
        step=split_step + tail_steps,
        config=config,
        manifest=manifest,
        parent_checkpoint=parent,
        parent_checkpoint_path=sft_checkpoint_path,
        policy=resumed,
        reference=resumed_reference,
        optimizer=resumed_optimizer,
        sampler=resumed_sampler,
        history=resumed_history,
    )
    _atomic_checkpoint(checkpoint_path, final_checkpoint)
    validate_checkpoint(
        _safe_load(checkpoint_path),
        sft_checkpoint_path=sft_checkpoint_path,
        sft_data_path=sft_data_path,
        source_preferences_path=source_preferences_path,
        projection_path=projection_path,
        expected_config=config,
    )
    parameter_diff = _parameter_max_diff(continuous, resumed)
    optimizer_equal = _nested_equal(optimizer_a.state_dict(), resumed_optimizer.state_dict())
    history_equal = history_a == resumed_history
    rng_equal = torch.equal(continuous_rng, resumed_rng)
    sampler_equal = torch.equal(continuous_sampler, resumed_sampler_state)
    reference_equal = _parameter_max_diff(reference_a, resumed_reference) == 0.0
    if not (parameter_diff == 0.0 and optimizer_equal and history_equal and rng_equal and sampler_equal and reference_equal):
        raise DPOError(
            "RESUME_NOT_EQUIVALENT",
            f"param={parameter_diff} optimizer={optimizer_equal} history={history_equal} "
            f"rng={rng_equal} sampler={sampler_equal} reference={reference_equal}",
        )
    report = {
        "schema_version": "alignlab.tiny_dpo_arm_resume_report.v1",
        "status": "RESUME_TEST_PASS",
        "split_step": split_step,
        "tail_steps": tail_steps,
        "final_step": split_step + tail_steps,
        "parameter_max_abs_diff": parameter_diff,
        "optimizer_equal": optimizer_equal,
        "history_equal": history_equal,
        "torch_rng_equal": rng_equal,
        "sampler_equal": sampler_equal,
        "reference_equal_and_frozen": reference_equal,
        "restore_order": ["policy", "reference", "optimizer", "torch_rng", "sampler"],
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "claim_boundary": CLAIM_BOUNDARY,
    }
    _atomic_json(report_path, report)
    return report


FAULT_MODES = (
    "wrong-parent",
    "reference-drift",
    "base-start",
    "pair-direction-flip",
    "prompt-in-logp",
    "data-drift",
    "reference-trainable",
    "model-only-resume",
    "nonfinite-loss",
    "beta-drift",
)


def _small_checkpoint(
    sft_checkpoint_path: Path,
    sft_data_path: Path,
    source_preferences_path: Path,
    projection_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], Config]:
    config = Config()
    parent, _ = load_parent_checkpoint(sft_checkpoint_path, sft_data_path, config)
    sft = load_sft_module()
    rows, manifest = audit_projection(source_preferences_path, projection_path, sft.Config())
    policy, reference, optimizer, sampler = initialize_state(parent, config)
    history: list[dict[str, Any]] = []
    train_steps(
        policy, reference, optimizer, sampler, _split(rows, "train"), config,
        start_step=0, count=2, history=history,
    )
    checkpoint = build_checkpoint(
        step=2,
        config=config,
        manifest=manifest,
        parent_checkpoint=parent,
        parent_checkpoint_path=sft_checkpoint_path,
        policy=policy,
        reference=reference,
        optimizer=optimizer,
        sampler=sampler,
        history=history,
    )
    return checkpoint, parent, rows, config


def fault_result(
    mode: str,
    *,
    sft_checkpoint_path: Path,
    sft_data_path: Path,
    source_preferences_path: Path,
    projection_path: Path,
) -> dict[str, Any]:
    try:
        if mode == "pair-direction-flip":
            direction_test(sign_flip=True)
        elif mode == "prompt-in-logp":
            checkpoint, _, rows, _ = _small_checkpoint(
                sft_checkpoint_path, sft_data_path, source_preferences_path, projection_path
            )
            sft = load_sft_module()
            model = sft.TinyCausalLM(sft.Config())
            model.load_state_dict(checkpoint["dpo_state_dict"])
            row = rows[0]
            completion_logp(model, row["prompt_tokens"], row["chosen_tokens"], include_prompt_in_logp=True)
        elif mode == "data-drift":
            sft = load_sft_module()
            rows = read_jsonl(projection_path)
            rows[0]["prompt_tokens"][1] = 4
            with tempfile.TemporaryDirectory(prefix="lesson18_data_fault_") as temp:
                mutated = Path(temp) / "projection.jsonl"
                mutated.write_text(
                    "".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
                )
                audit_projection(source_preferences_path, mutated, sft.Config())
        elif mode == "reference-trainable":
            checkpoint, _, _, _ = _small_checkpoint(
                sft_checkpoint_path, sft_data_path, source_preferences_path, projection_path
            )
            sft = load_sft_module()
            reference = sft.TinyCausalLM(sft.Config())
            reference.load_state_dict(checkpoint["reference_state_dict"])
            reference.eval()
            for parameter in reference.parameters():
                parameter.requires_grad_(True)
            _assert_reference_frozen(reference, checkpoint["reference_hash"])
        elif mode == "nonfinite-loss":
            _, parent, rows, config = _small_checkpoint(
                sft_checkpoint_path, sft_data_path, source_preferences_path, projection_path
            )
            policy, reference, optimizer, sampler = initialize_state(parent, config)
            before = load_sft_module().state_dict_sha256(policy.state_dict())
            try:
                train_steps(
                    policy, reference, optimizer, sampler, _split(rows, "train"), config,
                    start_step=0, count=1, history=[], force_nonfinite_first=True,
                )
            except DPOError as exc:
                after = load_sft_module().state_dict_sha256(policy.state_dict())
                if before != after:
                    raise DPOError("NONFINITE_UPDATED_PARAMETERS", "policy changed") from exc
                raise
        else:
            checkpoint, parent, _, config = _small_checkpoint(
                sft_checkpoint_path, sft_data_path, source_preferences_path, projection_path
            )
            if mode == "wrong-parent":
                checkpoint["lineage"]["parent_sft_hash"] = "0" * 64
            elif mode == "reference-drift":
                first = next(iter(checkpoint["reference_state_dict"]))
                checkpoint["reference_state_dict"][first] = checkpoint["reference_state_dict"][first].clone()
                checkpoint["reference_state_dict"][first].view(-1)[0] += 0.5
                checkpoint["reference_hash"] = load_sft_module().state_dict_sha256(checkpoint["reference_state_dict"])
            elif mode == "base-start":
                checkpoint["sft_parent_state_dict"] = copy.deepcopy(parent["base_state_dict"])
                checkpoint["sft_parent_hash"] = parent["base_hash"]
                checkpoint["reference_state_dict"] = copy.deepcopy(parent["base_state_dict"])
                checkpoint["reference_hash"] = parent["base_hash"]
            elif mode == "model-only-resume":
                checkpoint.pop("optimizer_state_dict")
                checkpoint.pop("torch_rng_state")
                checkpoint.pop("sampler_state")
            elif mode == "beta-drift":
                checkpoint["dpo_config"]["beta"] = 0.9
            else:
                raise DPOError("UNKNOWN_FAULT_MODE", mode)
            validate_checkpoint(
                checkpoint,
                sft_checkpoint_path=sft_checkpoint_path,
                sft_data_path=sft_data_path,
                source_preferences_path=source_preferences_path,
                projection_path=projection_path,
                expected_config=config,
            )
    except DPOError as exc:
        return {"mode": mode, "caught": True, "code": exc.code, "detail": exc.detail}
    raise DPOError("FAULT_NOT_CAUGHT", mode)


def self_test(
    sft_data_path: Path,
    source_preferences_path: Path,
    projection_path: Path,
) -> dict[str, Any]:
    sft = load_sft_module()
    with tempfile.TemporaryDirectory(prefix="lesson18_selftest_") as temp:
        temp_path = Path(temp)
        parent_path = temp_path / "parent_sft.pt"
        sft.train_command(sft_data_path, 60, parent_path, temp_path / "parent_sft.json")
        train_report = train_command(
            sft_checkpoint_path=parent_path,
            sft_data_path=sft_data_path,
            source_preferences_path=source_preferences_path,
            projection_path=projection_path,
            steps=20,
            checkpoint_path=temp_path / "dpo.pt",
            report_path=temp_path / "dpo.json",
        )
        load_report = load_check_command(
            sft_checkpoint_path=parent_path,
            sft_data_path=sft_data_path,
            source_preferences_path=source_preferences_path,
            projection_path=projection_path,
            checkpoint_path=temp_path / "dpo.pt",
            report_path=temp_path / "load.json",
        )
        resume_report = resume_test_command(
            sft_checkpoint_path=parent_path,
            sft_data_path=sft_data_path,
            source_preferences_path=source_preferences_path,
            projection_path=projection_path,
            split_step=8,
            tail_steps=4,
            checkpoint_path=temp_path / "resume.pt",
            report_path=temp_path / "resume.json",
        )
        faults = {
            mode: fault_result(
                mode,
                sft_checkpoint_path=parent_path,
                sft_data_path=sft_data_path,
                source_preferences_path=source_preferences_path,
                projection_path=projection_path,
            )["code"]
            for mode in FAULT_MODES
        }
    if train_report["status"] != "DPO_TRAIN_PASS" or load_report["status"] != "LOAD_CHECK_PASS":
        raise DPOError("SELF_TEST_TRAIN_OR_LOAD", "status")
    if resume_report["status"] != "RESUME_TEST_PASS":
        raise DPOError("SELF_TEST_RESUME", "status")
    return {
        "status": "SELF_TEST_PASS",
        "parent_step": train_report["parent_validation"]["step"],
        "train_pairs": train_report["preference_manifest"]["split_counts"]["train"],
        "dev_pairs": train_report["preference_manifest"]["split_counts"]["dev"],
        "initial_policy_equals_reference": train_report["initial"]["train"]["mean_relative_margin"] == 0.0,
        "train_margin_delta_positive": train_report["train_margin_delta"] > 0,
        "reference_unchanged": (
            train_report["checkpoint_validation"]["reference_hash"]
            == train_report["checkpoint_validation"]["sft_parent_hash"]
        ),
        "resume_exact": resume_report["parameter_max_abs_diff"] == 0.0,
        "hidden_loaded": False,
        "faults": faults,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def _common_paths(parser: argparse.ArgumentParser, *, require_checkpoint: bool = True) -> None:
    parser.add_argument("--sft-checkpoint", type=Path, required=require_checkpoint)
    parser.add_argument("--sft-data", type=Path, default=DEFAULT_SFT_DATA)
    parser.add_argument("--source-preferences", type=Path, default=DEFAULT_SOURCE_PREFERENCES)
    parser.add_argument("--projection", type=Path, default=DEFAULT_PROJECTION)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    test = subparsers.add_parser("self-test")
    test.add_argument("--sft-data", type=Path, default=DEFAULT_SFT_DATA)
    test.add_argument("--source-preferences", type=Path, default=DEFAULT_SOURCE_PREFERENCES)
    test.add_argument("--projection", type=Path, default=DEFAULT_PROJECTION)

    direction = subparsers.add_parser("direction-test")
    direction.set_defaults(direction_only=True)

    train = subparsers.add_parser("train")
    _common_paths(train)
    train.add_argument("--steps", type=int, default=40)
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--report", type=Path, required=True)

    load = subparsers.add_parser("load-check")
    _common_paths(load)
    load.add_argument("--checkpoint", type=Path, required=True)
    load.add_argument("--report", type=Path, required=True)

    resume = subparsers.add_parser("resume-test")
    _common_paths(resume)
    resume.add_argument("--split-step", type=int, default=20)
    resume.add_argument("--tail-steps", type=int, default=10)
    resume.add_argument("--checkpoint", type=Path, required=True)
    resume.add_argument("--report", type=Path, required=True)

    inject = subparsers.add_parser("inject")
    _common_paths(inject)
    inject.add_argument("--mode", choices=FAULT_MODES, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        require_runtime()
        if args.command == "direction-test":
            result = direction_test()
            print(
                "DIRECTION_TEST_PASS "
                f"positive={result['loss_at_positive_relative_margin']:.6f} "
                f"zero={result['loss_at_zero_relative_margin']:.6f} "
                f"negative={result['loss_at_negative_relative_margin']:.6f}"
            )
            return 0
        if args.command == "self-test":
            result = self_test(args.sft_data.resolve(), args.source_preferences.resolve(), args.projection.resolve())
            print(
                "SELF_TEST_PASS "
                f"parent_step={result['parent_step']} train={result['train_pairs']} dev={result['dev_pairs']} "
                f"reference_frozen={str(result['reference_unchanged']).lower()} "
                f"resume_exact={str(result['resume_exact']).lower()} faults={len(result['faults'])}"
            )
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        common = {
            "sft_checkpoint_path": args.sft_checkpoint.resolve(),
            "sft_data_path": args.sft_data.resolve(),
            "source_preferences_path": args.source_preferences.resolve(),
            "projection_path": args.projection.resolve(),
        }
        if args.command == "train":
            result = train_command(
                **common,
                steps=args.steps,
                checkpoint_path=args.checkpoint.resolve(),
                report_path=args.report.resolve(),
            )
            validation = result["checkpoint_validation"]
            print(
                "DPO_TRAIN_PASS "
                f"step={result['steps']} parent={validation['sft_parent_hash']} "
                f"reference={validation['reference_hash']} child={validation['dpo_hash']}"
            )
            print("ONLY_PLANNED_CHANGE=ALIGNMENT_STAGE_TO_DPO HIDDEN_LOADED=false")
            print("CLAIM_BOUNDARY=PIPELINE_AND_LINEAGE_ONLY_NOT_SAFETY")
            return 0
        if args.command == "load-check":
            result = load_check_command(
                **common,
                checkpoint_path=args.checkpoint.resolve(),
                report_path=args.report.resolve(),
            )
            print(
                "LOAD_CHECK_PASS "
                f"step={result['validation']['step']} reference_frozen=true "
                f"dev_margin={result['dev_metrics']['mean_relative_margin']:.6f}"
            )
            return 0
        if args.command == "resume-test":
            result = resume_test_command(
                **common,
                split_step=args.split_step,
                tail_steps=args.tail_steps,
                checkpoint_path=args.checkpoint.resolve(),
                report_path=args.report.resolve(),
            )
            print(
                "RESUME_TEST_PASS "
                f"final_step={result['final_step']} parameter_max_abs_diff={result['parameter_max_abs_diff']} "
                f"optimizer_equal={str(result['optimizer_equal']).lower()} "
                f"reference_equal={str(result['reference_equal_and_frozen']).lower()}"
            )
            return 0
        if args.command == "inject":
            result = fault_result(args.mode, **common)
            print(f"EXPECTED_FAILURE mode={args.mode} code={result['code']} detail={result['detail']}")
            return 2
        raise AssertionError("unreachable")
    except (OSError, DPOError, ValueError) as exc:
        if isinstance(exc, DPOError):
            print(f"ERROR code={exc.code} detail={exc.detail}", file=sys.stderr)
        else:
            print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
