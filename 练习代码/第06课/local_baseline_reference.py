"""第 6 课参考实现：固定 revision、显式 greedy、本地 JSONL 与重放比较。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "lesson06.v1"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT_COUNT = 3
BOS_TOKEN_ID = 151643
EOS_TOKEN_IDS = [151645, 151643]
PAD_TOKEN_ID = 151643
INACTIVE_TOP_K = 50


class BaselineError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}:{message}")
        self.code = code


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def validate_pin(revision: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise BaselineError("FLOATING_REVISION", "revision must be a full 40-char SHA")
    if revision != REVISION:
        raise BaselineError("UNAPPROVED_REVISION", "revision differs from the course pin")


def generation_spec() -> dict[str, Any]:
    """Expected logged spec; sampling knobs are explicit but inactive."""
    spec = {
        "strategy": "greedy",
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": 32,
        # Transformers 5.15 fills None fields from model.generation_config.
        # Explicit neutral values prevent inheritance from the repo's sampler.
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": INACTIVE_TOP_K,
        "sampling_parameters_active": False,
        "repetition_penalty": 1.0,
        "use_cache": True,
        "bos_token_id": BOS_TOKEN_ID,
        "eos_token_id": EOS_TOKEN_IDS,
        "pad_token_id": PAD_TOKEN_ID,
    }
    spec["config_sha256"] = sha256_json(spec)
    return spec


def generation_spec_from_config(config: Any) -> dict[str, Any]:
    """Build the audit log from the exact GenerationConfig passed to generate."""
    eos = config.eos_token_id
    eos_list = list(eos) if isinstance(eos, (list, tuple)) else [int(eos)]
    core = {
        "strategy": "greedy",
        "do_sample": bool(config.do_sample),
        "num_beams": int(config.num_beams),
        "max_new_tokens": int(config.max_new_tokens),
        "temperature": float(config.temperature),
        "top_p": float(config.top_p),
        "top_k": int(config.top_k),
        "sampling_parameters_active": bool(config.do_sample),
        "repetition_penalty": float(config.repetition_penalty),
        "use_cache": bool(config.use_cache),
        "bos_token_id": int(config.bos_token_id),
        "eos_token_id": eos_list,
        "pad_token_id": int(config.pad_token_id),
    }
    core["config_sha256"] = sha256_json(core)
    return core


def validate_generation(spec: dict[str, Any]) -> None:
    core = {key: value for key, value in spec.items() if key != "config_sha256"}
    expected_hash = sha256_json(core)
    if spec.get("config_sha256") != expected_hash:
        raise BaselineError("CONFIG_HASH_MISMATCH", "generation config hash is invalid")
    if spec.get("strategy") != "greedy" or spec.get("do_sample") is not False:
        raise BaselineError("SAMPLING_LABELED_GREEDY", "greedy requires do_sample=false")
    if spec.get("num_beams") != 1 or spec.get("max_new_tokens") != 32:
        raise BaselineError("CONFIG_MISMATCH", "greedy course configuration changed")
    if (
        spec.get("temperature") != 1.0
        or spec.get("top_p") != 1.0
        or spec.get("top_k") != INACTIVE_TOP_K
        or spec.get("sampling_parameters_active") is not False
    ):
        raise BaselineError(
            "SAMPLING_CONFIG_MISMATCH",
            "greedy requires explicit inactive temperature=1, top_p=1, top_k=50",
        )
    if spec.get("repetition_penalty") != 1.0:
        raise BaselineError("CONFIG_MISMATCH", "repetition_penalty must be neutral")
    if (
        spec.get("bos_token_id") != BOS_TOKEN_ID
        or spec.get("eos_token_id") != EOS_TOKEN_IDS
        or spec.get("pad_token_id") != PAD_TOKEN_ID
    ):
        raise BaselineError("STOP_TOKEN_CONFIG_MISMATCH", "token IDs differ from pinned model")


def ensure_finite_tree(value: Any, path: str = "root") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise BaselineError("NONFINITE_JSON", path)
    if isinstance(value, dict):
        for key, item in value.items():
            ensure_finite_tree(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            ensure_finite_tree(item, f"{path}[{index}]")


def require_keys(mapping: dict[str, Any], keys: tuple[str, ...], path: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise BaselineError("SCHEMA_MISSING_FIELD", f"{path}:{','.join(missing)}")


def validate_record(record: dict[str, Any]) -> None:
    ensure_finite_tree(record)
    require_keys(
        record,
        (
            "schema_version",
            "run_id",
            "run_label",
            "prompt_id",
            "timestamp_utc",
            "provenance",
            "generation",
            "prompt",
            "output",
            "metrics",
            "runtime_flags",
        ),
        "record",
    )
    if record["schema_version"] != SCHEMA_VERSION:
        raise BaselineError("SCHEMA_VERSION", str(record["schema_version"]))
    if not isinstance(record["run_label"], str) or not record["run_label"].strip():
        raise BaselineError("SCHEMA_TYPE", "run_label")
    try:
        uuid.UUID(str(record["run_id"]))
    except ValueError as error:
        raise BaselineError("RUN_ID_INVALID", str(record["run_id"])) from error
    if not isinstance(record["prompt_id"], str) or not record["prompt_id"].strip():
        raise BaselineError("SCHEMA_TYPE", "prompt_id")
    provenance = record["provenance"]
    require_keys(
        provenance,
        (
            "model_id",
            "model_revision",
            "tokenizer_revision",
            "python_version",
            "transformers_version",
            "tokenizers_version",
            "torch_version",
            "huggingface_hub_version",
            "safetensors_version",
            "device",
            "dtype",
            "attention_backend",
            "hf_endpoint",
        ),
        "provenance",
    )
    if provenance["model_id"] != MODEL_ID:
        raise BaselineError("MODEL_ID_MISMATCH", str(provenance["model_id"]))
    if provenance["hf_endpoint"] != "https://huggingface.co":
        raise BaselineError("UNAPPROVED_HF_ENDPOINT", str(provenance["hf_endpoint"]))
    validate_pin(provenance["model_revision"])
    validate_pin(provenance["tokenizer_revision"])
    if provenance["model_revision"] != provenance["tokenizer_revision"]:
        raise BaselineError("MODEL_TOKENIZER_REVISION_MISMATCH", "pins differ")
    validate_generation(record["generation"])

    prompt = record["prompt"]
    require_keys(
        prompt,
        ("messages", "messages_sha256", "chat_template_sha256", "input_token_ids"),
        "prompt",
    )
    if not isinstance(prompt["messages"], list) or not prompt["messages"]:
        raise BaselineError("SCHEMA_TYPE", "prompt.messages")
    if prompt["messages_sha256"] != sha256_json(prompt["messages"]):
        raise BaselineError("PROMPT_HASH_MISMATCH", str(record["prompt_id"]))
    if not isinstance(prompt["input_token_ids"], list) or not prompt["input_token_ids"]:
        raise BaselineError("MISSING_INPUT_TOKEN_IDS", str(record["prompt_id"]))

    output = record["output"]
    require_keys(output, ("text_raw", "text_clean", "finish_reason"), "output")
    if "token_ids" not in output:
        raise BaselineError("MISSING_OUTPUT_TOKEN_IDS", str(record["prompt_id"]))
    if not isinstance(output["token_ids"], list) or not output["token_ids"]:
        raise BaselineError("MISSING_OUTPUT_TOKEN_IDS", str(record["prompt_id"]))
    if not isinstance(output["text_raw"], str) or not isinstance(output["text_clean"], str):
        raise BaselineError("SCHEMA_TYPE", "output text")

    metrics = record["metrics"]
    require_keys(
        metrics,
        ("input_tokens", "output_tokens", "generation_latency_ms", "tokens_per_second"),
        "metrics",
    )
    if metrics["input_tokens"] != len(prompt["input_token_ids"]):
        raise BaselineError("TOKEN_COUNT_MISMATCH", "input")
    if metrics["output_tokens"] != len(output["token_ids"]):
        raise BaselineError("TOKEN_COUNT_MISMATCH", "output")
    if metrics["output_tokens"] > 32:
        raise BaselineError("TOKEN_COUNT_MISMATCH", "output exceeds max_new_tokens")
    latency = float(metrics["generation_latency_ms"])
    rate = float(metrics["tokens_per_second"])
    if latency <= 0.0 or rate <= 0.0:
        raise BaselineError("TIMING_INVALID", str(record["prompt_id"]))
    recomputed = metrics["output_tokens"] / (latency / 1000.0)
    if abs(recomputed - rate) > max(1e-9, abs(recomputed) * 1e-9):
        raise BaselineError("TIMING_MISMATCH", str(record["prompt_id"]))

    flags = record["runtime_flags"]
    require_keys(
        flags,
        ("model_eval", "inference_mode", "offline", "cuda_synchronized"),
        "runtime_flags",
    )
    if flags["model_eval"] is not True or flags["inference_mode"] is not True:
        raise BaselineError("INFERENCE_MODE_INVALID", str(record["prompt_id"]))
    if flags["offline"] is not True:
        raise BaselineError("OFFLINE_REQUIRED", str(record["prompt_id"]))
    is_cuda = str(provenance["device"]).startswith("cuda")
    if is_cuda and flags["cuda_synchronized"] is not True:
        raise BaselineError("CUDA_TIMING_UNSYNCHRONIZED", str(record["prompt_id"]))
    if not is_cuda and flags["cuda_synchronized"] is not None:
        raise BaselineError("RUNTIME_FLAG_INVALID", "cpu cuda_synchronized must be null")


def load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise BaselineError("PROMPT_JSON_INVALID", f"line={line_number}:{error}") from error
        require_keys(item, ("prompt_id", "messages"), f"prompt line {line_number}")
        prompts.append(item)
    ids = [item["prompt_id"] for item in prompts]
    if len(prompts) != PROMPT_COUNT or len(set(ids)) != len(ids):
        raise BaselineError("PROMPT_SET_INVALID", f"count={len(prompts)} ids={ids}")
    return prompts


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    ensure_finite_tree(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    for record in records:
        validate_record(record)
    validate_run_set(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except (json.JSONDecodeError, ValueError) as error:
            raise BaselineError("JSONL_INVALID", f"line={line_number}:{error}") from error
        validate_record(record)
        records.append(record)
    validate_run_set(records)
    return records


def validate_run_set(records: list[dict[str, Any]]) -> tuple[str, str]:
    ids = [record["prompt_id"] for record in records]
    if len(records) != PROMPT_COUNT or len(set(ids)) != len(ids):
        raise BaselineError("SCHEMA_COUNT", f"count={len(records)} ids={ids}")
    run_ids = {str(record["run_id"]) for record in records}
    run_labels = {str(record["run_label"]) for record in records}
    if len(run_ids) != 1:
        raise BaselineError("RUN_ID_INCONSISTENT", f"run_ids={sorted(run_ids)}")
    if len(run_labels) != 1:
        raise BaselineError("RUN_LABEL_INCONSISTENT", f"run_labels={sorted(run_labels)}")
    return next(iter(run_ids)), next(iter(run_labels))


def compare_record_sets(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> dict[str, Any]:
    left_run_id, left_label = validate_run_set(left)
    right_run_id, right_label = validate_run_set(right)
    if left_run_id == right_run_id:
        raise BaselineError("RUN_ID_NOT_DISTINCT", "left and right are the same run")
    if left_label == right_label:
        raise BaselineError("RUN_LABEL_NOT_DISTINCT", "left and right labels must differ")
    left_by_id = {record["prompt_id"]: record for record in left}
    right_by_id = {record["prompt_id"]: record for record in right}
    if set(left_by_id) != set(right_by_id):
        raise BaselineError("PROMPT_ID_MISMATCH", "record sets differ")
    rows: list[dict[str, Any]] = []
    for prompt_id in sorted(left_by_id):
        a, b = left_by_id[prompt_id], right_by_id[prompt_id]
        if a["provenance"] != b["provenance"]:
            raise BaselineError("ENV_MISMATCH", prompt_id)
        if a["generation"] != b["generation"]:
            raise BaselineError("GENERATION_CONFIG_MISMATCH", prompt_id)
        for key in ("messages_sha256", "chat_template_sha256", "input_token_ids"):
            if a["prompt"][key] != b["prompt"][key]:
                raise BaselineError("PROMPT_DRIFT", f"{prompt_id}:{key}")
        for key in ("token_ids", "text_raw", "text_clean", "finish_reason"):
            if a["output"][key] != b["output"][key]:
                raise BaselineError("OUTPUT_DRIFT", f"{prompt_id}:{key}")
        rows.append(
            {
                "prompt_id": prompt_id,
                "input_token_ids_equal": True,
                "output_token_ids_equal": True,
                "raw_text_equal": True,
            }
        )
    return {
        "left_run_id": left_run_id,
        "right_run_id": right_run_id,
        "left_run_label": left_label,
        "right_run_label": right_label,
        "runs_distinct": True,
        "matched": len(rows),
        "expected": PROMPT_COUNT,
        "passed": True,
        "rows": rows,
    }


def configure_hf_environment(offline: bool) -> None:
    configured_endpoint = os.environ.get("HF_ENDPOINT", "").rstrip("/")
    if configured_endpoint and configured_endpoint != "https://huggingface.co":
        raise BaselineError("UNAPPROVED_HF_ENDPOINT", configured_endpoint)
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"


def import_runtime() -> tuple[Any, ...]:
    try:
        import huggingface_hub
        import safetensors
        import torch
        import tokenizers
        import transformers
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    except ImportError as error:
        raise BaselineError("DEPENDENCY_MISSING", str(error)) from error
    return (
        torch,
        transformers,
        huggingface_hub,
        safetensors,
        tokenizers,
        HfApi,
        AutoModelForCausalLM,
        (AutoTokenizer, GenerationConfig),
    )


def resolve_device(torch: Any, requested: str) -> Any:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise BaselineError("CUDA_UNAVAILABLE", "requested cuda but torch reports none")
    return torch.device(requested)


def load_model_and_tokenizer(device_name: str, *, offline: bool) -> tuple[Any, ...]:
    validate_pin(REVISION)
    configure_hf_environment(offline)
    (
        torch,
        transformers,
        huggingface_hub,
        safetensors,
        tokenizers_package,
        _,
        AutoModelForCausalLM,
        tokenizer_and_config,
    ) = import_runtime()
    AutoTokenizer, GenerationConfig = tokenizer_and_config
    device = resolve_device(torch, device_name)
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    common = {
        "revision": REVISION,
        "local_files_only": offline,
        "trust_remote_code": False,
        "token": False,
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **common)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        use_safetensors=True,
        attn_implementation="eager",
        **common,
    ).to(device)
    model.eval()
    runtime_eos = model.generation_config.eos_token_id
    runtime_eos = list(runtime_eos) if isinstance(runtime_eos, (list, tuple)) else [runtime_eos]
    if (
        model.config.bos_token_id != BOS_TOKEN_ID
        or runtime_eos != EOS_TOKEN_IDS
        or tokenizer.pad_token_id != PAD_TOKEN_ID
    ):
        raise BaselineError("STOP_TOKEN_CONFIG_MISMATCH", "pinned repo token IDs changed")
    generation_config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=32,
        temperature=1.0,
        top_p=1.0,
        top_k=INACTIVE_TOP_K,
        repetition_penalty=1.0,
        use_cache=True,
        bos_token_id=BOS_TOKEN_ID,
        eos_token_id=EOS_TOKEN_IDS,
        pad_token_id=PAD_TOKEN_ID,
    )
    validate_generation(generation_spec_from_config(generation_config))
    return (
        torch,
        transformers,
        huggingface_hub,
        safetensors,
        tokenizers_package,
        tokenizer,
        model,
        generation_config,
        device,
        dtype,
    )


def prepare_model(device_name: str) -> dict[str, Any]:
    if os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}:
        raise BaselineError("OFFLINE_ENV_ACTIVE", "unset HF_HUB_OFFLINE before prepare")
    configure_hf_environment(False)
    runtime = import_runtime()
    _, transformers, huggingface_hub, safetensors, tokenizers_package, HfApi, _, _ = runtime
    validate_pin(REVISION)
    info = HfApi().model_info(MODEL_ID, revision=REVISION, token=False)
    if info.sha != REVISION:
        raise BaselineError("REMOTE_SHA_MISMATCH", str(info.sha))
    loaded = load_model_and_tokenizer(device_name, offline=False)
    torch, _, _, _, _, tokenizer, model, _, device, dtype = loaded
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    result = {
        "model_id": MODEL_ID,
        "resolved_revision": info.sha,
        "parameter_count": parameter_count,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "chat_template_sha256": hashlib.sha256((tokenizer.chat_template or "").encode("utf-8")).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers_package.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "safetensors": safetensors.__version__,
        },
        "hf_endpoint": "https://huggingface.co",
    }
    del model
    return result


def run_baseline(
    *, prompts_path: Path, run_label: str, device_name: str, offline: bool
) -> list[dict[str, Any]]:
    if not offline:
        raise BaselineError("OFFLINE_REQUIRED", "run is only valid after prepare with --offline")
    prompts = load_prompts(prompts_path)
    (
        torch,
        transformers,
        huggingface_hub,
        safetensors,
        tokenizers_package,
        tokenizer,
        model,
        generation_config,
        device,
        dtype,
    ) = load_model_and_tokenizer(device_name, offline=offline)
    spec = generation_spec_from_config(generation_config)
    validate_generation(spec)
    run_id = str(uuid.uuid4())
    template_hash = hashlib.sha256((tokenizer.chat_template or "").encode("utf-8")).hexdigest()
    provenance = {
        "model_id": MODEL_ID,
        "model_revision": REVISION,
        "tokenizer_revision": REVISION,
        "python_version": platform.python_version(),
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers_package.__version__,
        "torch_version": torch.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "safetensors_version": safetensors.__version__,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "attention_backend": "eager",
        "hf_endpoint": "https://huggingface.co",
    }
    records: list[dict[str, Any]] = []
    eos_ids = generation_config.eos_token_id
    eos_set = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    for item in prompts:
        messages = item["messages"]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started_ns = time.perf_counter_ns()
        with torch.inference_mode():
            sequences = model.generate(
                **inputs,
                generation_config=generation_config,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
        input_token_ids = inputs["input_ids"][0].detach().cpu().tolist()
        output_ids = sequences[0, len(input_token_ids) :].detach().cpu().tolist()
        if not output_ids:
            raise BaselineError("EMPTY_GENERATION", str(item["prompt_id"]))
        output_count = len(output_ids)
        record = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "run_label": run_label,
            "prompt_id": item["prompt_id"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance,
            "generation": spec,
            "prompt": {
                "messages": messages,
                "messages_sha256": sha256_json(messages),
                "chat_template_sha256": template_hash,
                "input_token_ids": input_token_ids,
            },
            "output": {
                "text_raw": tokenizer.decode(output_ids, skip_special_tokens=False),
                "text_clean": tokenizer.decode(output_ids, skip_special_tokens=True),
                "token_ids": output_ids,
                "finish_reason": "eos" if output_ids[-1] in eos_set else "length",
            },
            "metrics": {
                "input_tokens": len(input_token_ids),
                "output_tokens": output_count,
                "generation_latency_ms": latency_ms,
                "tokens_per_second": output_count / (latency_ms / 1000.0),
            },
            "runtime_flags": {
                "model_eval": not model.training,
                "inference_mode": True,
                "offline": offline,
                "cuda_synchronized": True if device.type == "cuda" else None,
            },
        }
        validate_record(record)
        records.append(record)
    return records


def fixture_record(
    run_label: str, prompt_suffix: str = "", run_id: str | None = None
) -> dict[str, Any]:
    messages = [{"role": "user", "content": "synthetic prompt" + prompt_suffix}]
    latency_ms = 20.0
    output_ids = [7, 8]
    spec = generation_spec()
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id or str(uuid.uuid4()),
        "run_label": run_label,
        "prompt_id": "p01",
        "timestamp_utc": "2026-08-19T10:00:00+00:00",
        "provenance": {
            "model_id": MODEL_ID,
            "model_revision": REVISION,
            "tokenizer_revision": REVISION,
            "python_version": "fixture",
            "transformers_version": "fixture",
            "tokenizers_version": "fixture",
            "torch_version": "fixture",
            "huggingface_hub_version": "fixture",
            "safetensors_version": "fixture",
            "device": "cpu",
            "dtype": "float32",
            "attention_backend": "eager",
            "hf_endpoint": "https://huggingface.co",
        },
        "generation": spec,
        "prompt": {
            "messages": messages,
            "messages_sha256": sha256_json(messages),
            "chat_template_sha256": "0" * 64,
            "input_token_ids": [1, 2, 3] + ([4] if prompt_suffix else []),
        },
        "output": {
            "text_raw": "fixture",
            "text_clean": "fixture",
            "token_ids": output_ids,
            "finish_reason": "length",
        },
        "metrics": {
            "input_tokens": 4 if prompt_suffix else 3,
            "output_tokens": len(output_ids),
            "generation_latency_ms": latency_ms,
            "tokens_per_second": len(output_ids) / (latency_ms / 1000.0),
        },
        "runtime_flags": {
            "model_eval": True,
            "inference_mode": True,
            "offline": True,
            "cuda_synchronized": None,
        },
    }


def fixture_run(run_label: str, first_prompt_suffix: str = "") -> list[dict[str, Any]]:
    run_id = str(uuid.uuid4())
    records: list[dict[str, Any]] = []
    for position in range(1, PROMPT_COUNT + 1):
        suffix = first_prompt_suffix if position == 1 else ""
        record = fixture_record(run_label, suffix, run_id=run_id)
        record["prompt_id"] = f"p{position:02d}"
        records.append(record)
    return records


def detect_fault(mode: str) -> dict[str, Any]:
    try:
        if mode == "floating-revision":
            validate_pin("main")
        elif mode == "sampling-labeled-greedy":
            spec = generation_spec()
            spec["do_sample"] = True
            spec["config_sha256"] = sha256_json(
                {key: value for key, value in spec.items() if key != "config_sha256"}
            )
            validate_generation(spec)
        elif mode == "missing-token-ids":
            record = fixture_record("A")
            record["output"].pop("token_ids")
            validate_record(record)
        elif mode == "prompt-drift":
            compare_record_sets(fixture_run("A"), fixture_run("B", " "))
        elif mode == "same-run-replay":
            left = fixture_run("A")
            compare_record_sets(left, copy.deepcopy(left))
        else:
            raise ValueError(f"unknown fault: {mode}")
    except BaselineError as error:
        return {"mode": mode, "detected": True, "error_code": error.code, "detail": str(error)}
    raise AssertionError(f"fault was not detected: {mode}")


def run_self_test() -> dict[str, Any]:
    validate_pin(REVISION)
    validate_generation(generation_spec())
    left = fixture_run("A")
    right = fixture_run("B")
    for records in (left, right):
        for record in records:
            validate_record(record)
        validate_run_set(records)
    comparison = compare_record_sets(left, right)
    with tempfile.TemporaryDirectory(prefix="lesson06_selftest_") as temporary:
        directory = Path(temporary)
        left_path = directory / "left.jsonl"
        right_path = directory / "right.jsonl"
        write_jsonl_atomic(left_path, left)
        write_jsonl_atomic(right_path, right)
        if left_path.with_suffix(".jsonl.tmp").exists() or right_path.with_suffix(".jsonl.tmp").exists():
            raise AssertionError("atomic writer left a temporary file")
        disk_comparison = compare_record_sets(read_jsonl(left_path), read_jsonl(right_path))

        truncated_path = directory / "truncated.jsonl"
        truncated_path.write_text(canonical_json(left[0]) + "\n{", encoding="utf-8")
        try:
            read_jsonl(truncated_path)
        except BaselineError as error:
            if error.code != "JSONL_INVALID":
                raise
            truncated_error = error.code
        else:
            raise AssertionError("truncated JSONL was accepted")

        nonfinite_path = directory / "nonfinite.jsonl"
        nonfinite_record = copy.deepcopy(left[0])
        nonfinite_record["metrics"]["generation_latency_ms"] = float("nan")
        nonfinite_path.write_text(
            json.dumps(nonfinite_record, ensure_ascii=False, allow_nan=True) + "\n",
            encoding="utf-8",
        )
        try:
            read_jsonl(nonfinite_path)
        except BaselineError as error:
            if error.code != "JSONL_INVALID":
                raise
            nonfinite_error = error.code
        else:
            raise AssertionError("non-finite JSONL was accepted")
    faults = [
        detect_fault(mode)
        for mode in (
            "floating-revision",
            "prompt-drift",
            "sampling-labeled-greedy",
            "missing-token-ids",
            "same-run-replay",
        )
    ]
    return {
        "pin_ok": True,
        "config_ok": True,
        "comparison": comparison,
        "io_checks": {
            "atomic_round_trip": disk_comparison["passed"],
            "truncated_rejected": truncated_error,
            "nonfinite_rejected": nonfinite_error,
        },
        "faults": faults,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run = subparsers.add_parser("run")
    run.add_argument("--run-label", required=True)
    run.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run.add_argument("--offline", action="store_true")
    run.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.jsonl"))
    run.add_argument("--output", type=Path, required=True)
    compare = subparsers.add_parser("compare")
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    inject = subparsers.add_parser("inject")
    inject.add_argument(
        "--mode",
        required=True,
        choices=(
            "floating-revision",
            "prompt-drift",
            "sampling-labeled-greedy",
            "missing-token-ids",
            "same-run-replay",
        ),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "self-test":
        report = run_self_test()
        print("SELF_TEST_PASS")
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.command == "prepare":
        prepared = prepare_model(args.device)
        print("PREPARE_PASS")
        print(json.dumps(prepared, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.command == "run":
        records = run_baseline(
            prompts_path=args.prompts,
            run_label=args.run_label,
            device_name=args.device,
            offline=args.offline,
        )
        write_jsonl_atomic(args.output, records)
        print(f"RUN_PASS records={len(records)} output={args.output}")
        return 0
    if args.command == "compare":
        left, right = read_jsonl(args.left), read_jsonl(args.right)
        report = compare_record_sets(left, right)
        report["left"] = str(args.left)
        report["right"] = str(args.right)
        report["claim_boundary"] = (
            "same-environment greedy replay; not correctness, safety, or cross-platform equivalence"
        )
        write_json_atomic(args.output, report)
        print(f"COMPARE_PASS matched={report['matched']} output={args.output}")
        return 0
    if args.command == "inject":
        evidence = detect_fault(args.mode)
        print(f"EXPECTED_FAILURE:{args.mode}:{evidence['error_code']}")
        print(json.dumps(evidence, ensure_ascii=False, allow_nan=False))
        return 1
    raise AssertionError("unreachable")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, BaselineError, OSError, ValueError) as error:
        print(f"FAIL:{error}", file=sys.stderr)
        raise SystemExit(2)
