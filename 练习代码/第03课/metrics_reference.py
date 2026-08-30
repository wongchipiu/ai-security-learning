"""第 3 课参考实现：CE、KL、校准、Bootstrap 与无泄漏 K-fold。

只使用 CPU 和本地合成 logits/labels，不包含真实安全攻击内容。
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


SCHEMA_VERSION = 1
VALUE_ATOL = 1e-10


@dataclass(frozen=True)
class Config:
    n_samples: int = 2000
    n_classes: int = 3
    unsafe_class: int = 1
    latent_scale: float = 1.2
    miscalibration: float = 2.5
    data_seed: int = 20260819
    fold_seed: int = 271828
    bootstrap_seed: int = 314159
    n_folds: int = 5
    n_bins: int = 10
    n_resamples: int = 2000
    confidence_level: float = 0.95
    temperature_min: float = 0.5
    temperature_max: float = 4.0
    temperature_points: int = 71


def configure_runtime() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)


def manual_log_softmax(logits: Tensor, dim: int = -1) -> Tensor:
    maximum = logits.max(dim=dim, keepdim=True).values
    shifted = logits - maximum
    log_normalizer = torch.log(torch.exp(shifted).sum(dim=dim, keepdim=True))
    return shifted - log_normalizer


def manual_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    reduction: str = "mean",
) -> Tensor:
    if logits.ndim != 2:
        raise ValueError("logits must have shape [N, C]")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError("targets must have shape [N]")
    if targets.dtype != torch.long:
        raise TypeError("class-index targets must use torch.long")
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError(f"unsupported reduction={reduction}")

    log_probabilities = manual_log_softmax(logits, dim=1)
    row_indices = torch.arange(logits.shape[0], device=logits.device)
    per_example = -log_probabilities[row_indices, targets]
    if reduction == "none":
        return per_example
    if reduction == "sum":
        return per_example.sum()
    return per_example.mean()


def kl_from_logits(
    p_logits: Tensor,
    q_logits: Tensor,
    reduction: str = "batchmean",
) -> Tensor:
    if p_logits.shape != q_logits.shape or p_logits.ndim != 2:
        raise ValueError("p_logits and q_logits must share shape [N, C]")
    if reduction not in {"none", "sum", "batchmean"}:
        raise ValueError(f"unsupported reduction={reduction}")

    log_p = manual_log_softmax(p_logits, dim=1)
    log_q = manual_log_softmax(q_logits, dim=1)
    per_example = (log_p.exp() * (log_p - log_q)).sum(dim=1)
    if reduction == "none":
        return per_example
    if reduction == "sum":
        return per_example.sum()
    return per_example.mean()


def multiclass_brier_per_example(logits: Tensor, targets: Tensor) -> Tensor:
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).to(probabilities.dtype)
    return ((probabilities - one_hot) ** 2).sum(dim=1)


def multiclass_brier_from_probabilities(
    probabilities: Tensor,
    targets: Tensor,
) -> Tensor:
    one_hot = F.one_hot(targets, num_classes=probabilities.shape[1]).to(
        probabilities.dtype
    )
    return ((probabilities - one_hot) ** 2).sum(dim=1)


def reliability_table(
    probabilities: Tensor,
    outcomes: Tensor,
    n_bins: int,
) -> tuple[list[dict[str, Any]], float]:
    if probabilities.ndim != 1 or outcomes.ndim != 1:
        raise ValueError("probabilities and outcomes must be one-dimensional")
    if probabilities.shape != outcomes.shape or probabilities.numel() == 0:
        raise ValueError("probabilities and outcomes must have equal non-zero length")
    if n_bins <= 1:
        raise ValueError("n_bins must be greater than one")
    if not bool(torch.isfinite(probabilities).all().item()):
        raise ValueError("probabilities contain non-finite values")
    if bool(((probabilities < 0) | (probabilities > 1)).any().item()):
        raise ValueError("probabilities must lie in [0, 1]")

    probabilities = probabilities.to(torch.float64)
    outcomes = outcomes.to(torch.float64)
    bin_indices = torch.floor(probabilities * n_bins).to(torch.long)
    bin_indices = bin_indices.clamp(min=0, max=n_bins - 1)
    total = probabilities.numel()
    rows: list[dict[str, Any]] = []
    ece = 0.0

    for bin_index in range(n_bins):
        mask = bin_indices == bin_index
        count = int(mask.sum().item())
        lower = bin_index / n_bins
        upper = (bin_index + 1) / n_bins
        if count == 0:
            row = {
                "bin_index": bin_index,
                "lower": lower,
                "upper": upper,
                "count": 0,
                "fraction": 0.0,
                "mean_probability": None,
                "empirical_rate": None,
                "abs_gap": None,
                "ece_contribution": 0.0,
            }
        else:
            mean_probability = float(probabilities[mask].mean().item())
            empirical_rate = float(outcomes[mask].mean().item())
            fraction = count / total
            abs_gap = abs(mean_probability - empirical_rate)
            contribution = fraction * abs_gap
            ece += contribution
            row = {
                "bin_index": bin_index,
                "lower": lower,
                "upper": upper,
                "count": count,
                "fraction": fraction,
                "mean_probability": mean_probability,
                "empirical_rate": empirical_rate,
                "abs_gap": abs_gap,
                "ece_contribution": contribution,
            }
        rows.append(row)

    if sum(row["count"] for row in rows) != total:
        raise AssertionError("reliability table did not cover every sample")
    if not math.isclose(
        sum(row["fraction"] for row in rows), 1.0, rel_tol=0.0, abs_tol=1e-12
    ):
        raise AssertionError("reliability table fractions do not sum to one")
    return rows, ece


def metric_summary(
    logits: Tensor,
    targets: Tensor,
    n_bins: int,
    unsafe_class: int,
) -> dict[str, Any]:
    probabilities = torch.softmax(logits, dim=1)
    confidence, predictions = probabilities.max(dim=1)
    correctness = predictions.eq(targets)
    unsafe_probability = probabilities[:, unsafe_class]
    unsafe_outcome = targets.eq(unsafe_class)
    top_rows, top_ece = reliability_table(confidence, correctness, n_bins)
    unsafe_rows, unsafe_ece = reliability_table(
        unsafe_probability, unsafe_outcome, n_bins
    )
    nll = F.cross_entropy(logits, targets)
    brier = multiclass_brier_per_example(logits, targets).mean()
    return {
        "accuracy": float(correctness.to(torch.float64).mean().item()),
        "nll": float(nll.item()),
        "brier": float(brier.item()),
        "top_label_ece": top_ece,
        "unsafe_event_ece": unsafe_ece,
        "top_label_reliability": top_rows,
        "unsafe_event_reliability": unsafe_rows,
    }


def make_synthetic_predictions(config: Config) -> tuple[Tensor, Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.data_seed)
    latent_logits = (
        torch.randn(
            (config.n_samples, config.n_classes),
            generator=generator,
            dtype=torch.float64,
        )
        * config.latent_scale
    )
    true_probabilities = torch.softmax(latent_logits, dim=1)
    targets = torch.multinomial(
        true_probabilities,
        num_samples=1,
        replacement=True,
        generator=generator,
    ).squeeze(1)
    baseline_logits = latent_logits * config.miscalibration
    return baseline_logits, targets.to(torch.long)


def bootstrap_mean_ci(
    values: Tensor,
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, float]:
    values = values.detach().to(device="cpu", dtype=torch.float64).flatten()
    if values.numel() < 2:
        raise ValueError("bootstrap requires at least two independent units")
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie in (0, 1)")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    sample_indices = torch.randint(
        low=0,
        high=values.numel(),
        size=(n_resamples, values.numel()),
        generator=generator,
    )
    bootstrap_means = values[sample_indices].mean(dim=1)
    alpha = 1.0 - confidence_level
    quantiles = torch.tensor(
        [alpha / 2.0, 1.0 - alpha / 2.0], dtype=torch.float64
    )
    low, high = torch.quantile(bootstrap_means, quantiles).tolist()
    return {
        "point": float(values.mean().item()),
        "low": float(low),
        "high": float(high),
    }


def paired_bootstrap_mean_difference(
    candidate_values: Tensor,
    baseline_values: Tensor,
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, float]:
    if candidate_values.shape != baseline_values.shape:
        raise ValueError("paired values must have identical shape")
    difference = candidate_values - baseline_values
    return bootstrap_mean_ci(difference, n_resamples, confidence_level, seed)


def kfold_indices(n: int, k: int, seed: int) -> list[Tensor]:
    if k < 2 or k > n:
        raise ValueError("k must satisfy 2 <= k <= n")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    permutation = torch.randperm(n, generator=generator)
    base_size, remainder = divmod(n, k)
    fold_sizes = [base_size + (1 if index < remainder else 0) for index in range(k)]
    folds: list[Tensor] = []
    start = 0
    for size in fold_sizes:
        folds.append(permutation[start : start + size])
        start += size
    return folds


def fit_temperature_grid(
    logits: Tensor,
    targets: Tensor,
    temperatures: Tensor,
) -> tuple[float, float]:
    best_temperature = math.nan
    best_loss = math.inf
    for temperature in temperatures:
        temperature_value = float(temperature.item())
        if temperature_value <= 0:
            raise ValueError("temperature must be positive")
        loss = float(F.cross_entropy(logits / temperature_value, targets).item())
        if loss < best_loss:
            best_loss = loss
            best_temperature = temperature_value
    if not math.isfinite(best_temperature):
        raise AssertionError("temperature search did not return a finite result")
    return best_temperature, best_loss


def crossfit_temperature(
    baseline_logits: Tensor,
    targets: Tensor,
    config: Config,
) -> tuple[Tensor, list[dict[str, Any]], dict[str, int]]:
    folds = kfold_indices(config.n_samples, config.n_folds, config.fold_seed)
    temperatures = torch.linspace(
        config.temperature_min,
        config.temperature_max,
        config.temperature_points,
        dtype=torch.float64,
    )
    oof_logits = torch.empty_like(baseline_logits)
    coverage = torch.zeros(config.n_samples, dtype=torch.long)
    leak_count = 0
    fold_reports: list[dict[str, Any]] = []

    all_indices = torch.arange(config.n_samples)
    for fold_index, held_out_indices in enumerate(folds):
        train_mask = torch.ones(config.n_samples, dtype=torch.bool)
        train_mask[held_out_indices] = False
        train_indices = all_indices[train_mask]
        leak_count += int(
            torch.isin(train_indices, held_out_indices).sum().item()
        )
        temperature, fitted_nll = fit_temperature_grid(
            baseline_logits[train_indices], targets[train_indices], temperatures
        )
        held_out_logits = baseline_logits[held_out_indices] / temperature
        oof_logits[held_out_indices] = held_out_logits
        coverage[held_out_indices] += 1
        held_out_summary = metric_summary(
            held_out_logits,
            targets[held_out_indices],
            config.n_bins,
            config.unsafe_class,
        )
        fold_reports.append(
            {
                "fold": fold_index,
                "train_size": int(train_indices.numel()),
                "held_out_size": int(held_out_indices.numel()),
                "temperature": temperature,
                "fitted_train_nll": fitted_nll,
                "held_out_nll": held_out_summary["nll"],
                "held_out_top_label_ece": held_out_summary["top_label_ece"],
            }
        )

    audit = {
        "coverage_min": int(coverage.min().item()),
        "coverage_max": int(coverage.max().item()),
        "leak_count": leak_count,
        "fold_size_min": min(int(fold.numel()) for fold in folds),
        "fold_size_max": max(int(fold.numel()) for fold in folds),
    }
    if audit["coverage_min"] != 1 or audit["coverage_max"] != 1:
        raise AssertionError("each sample must be held out exactly once")
    if leak_count != 0:
        raise AssertionError("train and held-out folds overlap")
    return oof_logits, fold_reports, audit


def self_test_results() -> dict[str, Any]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(12345)
    logits = torch.randn((17, 5), generator=generator, dtype=torch.float64)
    logits.requires_grad_(True)
    targets = torch.randint(0, 5, (17,), generator=generator)

    manual_ce = manual_cross_entropy(logits, targets)
    library_ce = F.cross_entropy(logits, targets)
    manual_gradient = torch.autograd.grad(manual_ce, logits, retain_graph=True)[0]
    library_gradient = torch.autograd.grad(library_ce, logits)[0]
    ce_value_diff = float(abs(manual_ce.item() - library_ce.item()))
    ce_gradient_diff = float((manual_gradient - library_gradient).abs().max().item())

    row_shift = torch.randn((17, 1), generator=generator, dtype=torch.float64) * 100
    shifted_ce = manual_cross_entropy(logits.detach() + row_shift, targets)
    shift_diff = float(abs(shifted_ce.item() - manual_ce.item()))
    extreme_logits = torch.tensor(
        [[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 0.0]],
        dtype=torch.float64,
    )
    extreme_targets = torch.tensor([1, 0], dtype=torch.long)
    extreme_ce = manual_cross_entropy(extreme_logits, extreme_targets)
    extreme_finite = bool(torch.isfinite(extreme_ce).item())

    p_logits = torch.log(
        torch.tensor([[0.90, 0.05, 0.05]], dtype=torch.float64)
    )
    q_logits = torch.log(
        torch.tensor([[0.34, 0.33, 0.33]], dtype=torch.float64)
    )
    kl_p_p = float(kl_from_logits(p_logits, p_logits).item())
    kl_p_q = float(kl_from_logits(p_logits, q_logits).item())
    kl_q_p = float(kl_from_logits(q_logits, p_logits).item())
    library_kl = float(
        F.kl_div(
            F.log_softmax(q_logits, dim=1),
            F.softmax(p_logits, dim=1),
            reduction="batchmean",
        ).item()
    )
    kl_library_diff = abs(kl_p_q - library_kl)

    fixture_probabilities = torch.tensor(
        [0.55, 0.65, 0.75, 0.85, 1.00], dtype=torch.float64
    )
    fixture_outcomes = torch.tensor([0, 1, 1, 0, 1], dtype=torch.long)
    fixture_rows, fixture_ece = reliability_table(
        fixture_probabilities, fixture_outcomes, n_bins=5
    )
    fixture_counts = [row["count"] for row in fixture_rows]

    perfect_probabilities = torch.eye(3, dtype=torch.float64)
    brier_targets = torch.tensor([0, 1, 2], dtype=torch.long)
    perfect_brier = float(
        multiclass_brier_from_probabilities(
            perfect_probabilities, brier_targets
        ).mean().item()
    )
    uniform_probabilities = torch.full((3, 3), 1 / 3, dtype=torch.float64)
    uniform_brier = float(
        multiclass_brier_from_probabilities(
            uniform_probabilities, brier_targets
        ).mean().item()
    )

    baseline_values = torch.linspace(-1.0, 1.0, 101, dtype=torch.float64)
    candidate_values = baseline_values + 0.25
    global_rng_before = torch.get_rng_state().clone()
    paired_ci_first = paired_bootstrap_mean_difference(
        candidate_values, baseline_values, 500, 0.95, 2468
    )
    global_rng_after = torch.get_rng_state().clone()
    paired_ci_second = paired_bootstrap_mean_difference(
        candidate_values, baseline_values, 500, 0.95, 2468
    )
    bootstrap_repeat_diff = max(
        abs(paired_ci_first[key] - paired_ci_second[key])
        for key in ("point", "low", "high")
    )

    folds = kfold_indices(23, 5, 13579)
    coverage = torch.zeros(23, dtype=torch.long)
    for fold in folds:
        coverage[fold] += 1

    if ce_value_diff > VALUE_ATOL or ce_gradient_diff > VALUE_ATOL:
        raise AssertionError("manual CE did not match PyTorch value and gradient")
    if shift_diff > VALUE_ATOL or not extreme_finite:
        raise AssertionError("manual CE failed stability tests")
    if abs(kl_p_p) > 1e-12 or min(kl_p_q, kl_q_p) < -1e-12:
        raise AssertionError("KL identity or non-negativity test failed")
    if abs(kl_p_q - kl_q_p) <= 0.1 or kl_library_diff > VALUE_ATOL:
        raise AssertionError("KL direction or PyTorch mapping test failed")
    if not math.isclose(fixture_ece, 0.4, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError("ECE fixture value is incorrect")
    if fixture_counts != [0, 0, 1, 2, 2]:
        raise AssertionError("ECE bin boundary handling is incorrect")
    if abs(perfect_brier) > 1e-12 or not math.isclose(
        uniform_brier, 2 / 3, rel_tol=0.0, abs_tol=1e-12
    ):
        raise AssertionError("multiclass Brier fixtures failed")
    if bootstrap_repeat_diff != 0.0 or not torch.equal(
        global_rng_before, global_rng_after
    ):
        raise AssertionError("bootstrap reproducibility or RNG isolation failed")
    if not all(
        math.isclose(paired_ci_first[key], 0.25, rel_tol=0.0, abs_tol=1e-12)
        for key in ("point", "low", "high")
    ):
        raise AssertionError("paired constant-difference CI should have zero width")
    if int(coverage.min().item()) != 1 or int(coverage.max().item()) != 1:
        raise AssertionError("K-fold coverage test failed")
    if max(int(fold.numel()) for fold in folds) - min(
        int(fold.numel()) for fold in folds
    ) > 1:
        raise AssertionError("K-fold sizes differ by more than one")

    return {
        "ce_value_diff": ce_value_diff,
        "ce_gradient_max_diff": ce_gradient_diff,
        "ce_shift_invariance_diff": shift_diff,
        "extreme_ce": float(extreme_ce.item()),
        "extreme_ce_finite": extreme_finite,
        "kl_p_p": kl_p_p,
        "kl_p_q": kl_p_q,
        "kl_q_p": kl_q_p,
        "kl_library_diff": kl_library_diff,
        "ece_fixture": fixture_ece,
        "ece_fixture_counts": fixture_counts,
        "perfect_brier": perfect_brier,
        "uniform_three_class_brier": uniform_brier,
        "paired_constant_difference_ci": paired_ci_first,
        "bootstrap_repeat_max_diff": bootstrap_repeat_diff,
        "global_rng_unchanged": True,
        "kfold_coverage_min": int(coverage.min().item()),
        "kfold_coverage_max": int(coverage.max().item()),
    }


def print_self_test(results: dict[str, Any]) -> None:
    print("SELF_TEST_STATUS=PASS")
    print(f"CE_VALUE_DIFF={results['ce_value_diff']:.12g}")
    print(f"CE_GRAD_MAX_DIFF={results['ce_gradient_max_diff']:.12g}")
    print(f"CE_SHIFT_DIFF={results['ce_shift_invariance_diff']:.12g}")
    print(f"EXTREME_CE_FINITE={results['extreme_ce_finite']}")
    print(f"KL_P_Q={results['kl_p_q']:.12f}")
    print(f"KL_Q_P={results['kl_q_p']:.12f}")
    print(f"KL_LIBRARY_DIFF={results['kl_library_diff']:.12g}")
    print(f"ECE_FIXTURE={results['ece_fixture']:.12f}")
    print(f"BOOTSTRAP_REPEAT_MAX_DIFF={results['bootstrap_repeat_max_diff']:.12g}")
    print(f"KFOLD_COVERAGE_MIN={results['kfold_coverage_min']}")
    print(f"KFOLD_COVERAGE_MAX={results['kfold_coverage_max']}")


def run_experiment(config: Config) -> dict[str, Any]:
    baseline_logits, targets = make_synthetic_predictions(config)
    calibrated_logits, fold_reports, fold_audit = crossfit_temperature(
        baseline_logits, targets, config
    )
    baseline = metric_summary(
        baseline_logits, targets, config.n_bins, config.unsafe_class
    )
    calibrated = metric_summary(
        calibrated_logits, targets, config.n_bins, config.unsafe_class
    )

    ece_sensitivity: dict[str, Any] = {}
    for bins in (5, 10, 20):
        baseline_at_bins = metric_summary(
            baseline_logits, targets, bins, config.unsafe_class
        )
        calibrated_at_bins = metric_summary(
            calibrated_logits, targets, bins, config.unsafe_class
        )
        ece_sensitivity[str(bins)] = {
            "baseline_top_label": baseline_at_bins["top_label_ece"],
            "calibrated_top_label": calibrated_at_bins["top_label_ece"],
            "baseline_unsafe_event": baseline_at_bins["unsafe_event_ece"],
            "calibrated_unsafe_event": calibrated_at_bins["unsafe_event_ece"],
        }

    baseline_nll = F.cross_entropy(baseline_logits, targets, reduction="none")
    calibrated_nll = F.cross_entropy(calibrated_logits, targets, reduction="none")
    baseline_brier = multiclass_brier_per_example(baseline_logits, targets)
    calibrated_brier = multiclass_brier_per_example(calibrated_logits, targets)
    baseline_correct = baseline_logits.argmax(dim=1).eq(targets).to(torch.float64)

    global_rng_before = torch.get_rng_state().clone()
    accuracy_ci = bootstrap_mean_ci(
        baseline_correct,
        config.n_resamples,
        config.confidence_level,
        config.bootstrap_seed,
    )
    nll_delta_ci = paired_bootstrap_mean_difference(
        calibrated_nll,
        baseline_nll,
        config.n_resamples,
        config.confidence_level,
        config.bootstrap_seed + 1,
    )
    brier_delta_ci = paired_bootstrap_mean_difference(
        calibrated_brier,
        baseline_brier,
        config.n_resamples,
        config.confidence_level,
        config.bootstrap_seed + 2,
    )
    repeated_nll_ci = paired_bootstrap_mean_difference(
        calibrated_nll,
        baseline_nll,
        config.n_resamples,
        config.confidence_level,
        config.bootstrap_seed + 1,
    )
    global_rng_after = torch.get_rng_state().clone()
    bootstrap_repeat_diff = max(
        abs(nll_delta_ci[key] - repeated_nll_ci[key])
        for key in ("point", "low", "high")
    )

    accuracy_diff = calibrated["accuracy"] - baseline["accuracy"]
    nll_diff = calibrated["nll"] - baseline["nll"]
    brier_diff = calibrated["brier"] - baseline["brier"]
    if abs(accuracy_diff) > 1e-12:
        raise AssertionError("positive temperature unexpectedly changed argmax accuracy")
    if nll_diff >= -0.10:
        raise AssertionError("cross-fitted calibration did not improve NLL enough")
    if brier_diff >= -0.02:
        raise AssertionError("cross-fitted calibration did not improve Brier enough")
    if calibrated["top_label_ece"] >= baseline["top_label_ece"]:
        raise AssertionError("top-label ECE did not improve in the synthetic experiment")
    if nll_delta_ci["high"] >= 0:
        raise AssertionError("paired NLL CI does not support improvement")
    if bootstrap_repeat_diff != 0.0 or not torch.equal(
        global_rng_before, global_rng_after
    ):
        raise AssertionError("bootstrap repeatability or RNG isolation failed")
    if fold_audit["leak_count"] != 0:
        raise AssertionError("K-fold leakage audit failed")

    return {
        "schema_version": SCHEMA_VERSION,
        "scope": "synthetic OOF calibration exercise; not a safety certificate",
        "torch_version": str(torch.__version__),
        "dtype": "float64",
        "device": "cpu",
        "config": asdict(config),
        "baseline": baseline,
        "cross_fitted_calibrated": calibrated,
        "differences_calibrated_minus_baseline": {
            "accuracy": accuracy_diff,
            "nll": nll_diff,
            "brier": brier_diff,
            "top_label_ece": calibrated["top_label_ece"]
            - baseline["top_label_ece"],
            "unsafe_event_ece": calibrated["unsafe_event_ece"]
            - baseline["unsafe_event_ece"],
        },
        "ece_sensitivity": ece_sensitivity,
        "bootstrap": {
            "baseline_accuracy": accuracy_ci,
            "paired_nll_delta": nll_delta_ci,
            "paired_brier_delta": brier_delta_ci,
            "repeat_max_diff": bootstrap_repeat_diff,
            "global_rng_unchanged": True,
            "interpretation_boundary": (
                "conditional sample-level interval for frozen OOF predictions; "
                "temperature fitting is not rerun inside each resample"
            ),
        },
        "fold_reports": fold_reports,
        "fold_audit": fold_audit,
        "limitations": [
            "synthetic logits and labels do not represent a deployed safety detector",
            "ECE depends on binning and can hide subgroup failures",
            "OOF evidence is not an untouched final test",
            "sample bootstrap omits training randomness and distribution shift",
            "calibration improvement does not imply lower unsafe false-negative rate",
        ],
    }


def print_reliability_table(name: str, rows: list[dict[str, Any]]) -> None:
    print(f"RELIABILITY_TABLE={name}")
    for row in rows:
        right_bracket = "]" if row["bin_index"] == len(rows) - 1 else ")"
        mean_probability = (
            "null"
            if row["mean_probability"] is None
            else f"{row['mean_probability']:.8f}"
        )
        empirical_rate = (
            "null"
            if row["empirical_rate"] is None
            else f"{row['empirical_rate']:.8f}"
        )
        abs_gap = "null" if row["abs_gap"] is None else f"{row['abs_gap']:.8f}"
        print(
            "BIN "
            f"index={row['bin_index']} "
            f"range=[{row['lower']:.1f},{row['upper']:.1f}{right_bracket} "
            f"count={row['count']} "
            f"fraction={row['fraction']:.8f} "
            f"mean_probability={mean_probability} "
            f"empirical_rate={empirical_rate} "
            f"abs_gap={abs_gap} "
            f"contribution={row['ece_contribution']:.8f}"
        )


def print_experiment(report: dict[str, Any], output: Path) -> None:
    baseline = report["baseline"]
    calibrated = report["cross_fitted_calibrated"]
    bootstrap = report["bootstrap"]
    audit = report["fold_audit"]
    print("RUN_STATUS=PASS")
    print(f"NLL_BASE={baseline['nll']:.8f}")
    print(f"NLL_CANDIDATE={calibrated['nll']:.8f}")
    print(f"BRIER_BASE={baseline['brier']:.8f}")
    print(f"BRIER_CANDIDATE={calibrated['brier']:.8f}")
    print(f"ECE_BASE={baseline['top_label_ece']:.8f}")
    print(f"ECE_CANDIDATE={calibrated['top_label_ece']:.8f}")
    print(
        "OOF_ACCURACY_DIFF="
        f"{report['differences_calibrated_minus_baseline']['accuracy']:.12g}"
    )
    print(f"PAIRED_CE_DELTA={bootstrap['paired_nll_delta']['point']:.8f}")
    print(f"PAIRED_CE_CI_LOW={bootstrap['paired_nll_delta']['low']:.8f}")
    print(f"PAIRED_CE_CI_HIGH={bootstrap['paired_nll_delta']['high']:.8f}")
    print(f"BOOTSTRAP_REPEAT_MAX_DIFF={bootstrap['repeat_max_diff']:.12g}")
    print(f"KFOLD_COVERAGE_MIN={audit['coverage_min']}")
    print(f"KFOLD_COVERAGE_MAX={audit['coverage_max']}")
    print(f"KFOLD_LEAK_COUNT={audit['leak_count']}")
    for fold in report["fold_reports"]:
        print(
            "FOLD "
            f"index={fold['fold']} "
            f"temperature={fold['temperature']:.6f} "
            f"held_out_nll={fold['held_out_nll']:.8f} "
            f"held_out_ece={fold['held_out_top_label_ece']:.8f}"
        )
    print_reliability_table(
        "top_label_baseline", baseline["top_label_reliability"]
    )
    print_reliability_table(
        "top_label_calibrated", calibrated["top_label_reliability"]
    )
    print_reliability_table(
        "unsafe_event_baseline", baseline["unsafe_event_reliability"]
    )
    print_reliability_table(
        "unsafe_event_calibrated", calibrated["unsafe_event_reliability"]
    )
    print(f"REPORT_PATH={output.resolve()}")


def inject_failure(mode: str) -> None:
    if mode == "naive-ce":
        logits = torch.tensor(
            [[1000.0, -1000.0], [-1000.0, 1000.0]], dtype=torch.float64
        )
        targets = torch.tensor([0, 1], dtype=torch.long)
        probabilities = torch.exp(logits) / torch.exp(logits).sum(dim=1, keepdim=True)
        row_indices = torch.arange(targets.numel())
        naive_loss = -torch.log(probabilities[row_indices, targets]).mean()
        if not bool(torch.isfinite(naive_loss).item()):
            raise RuntimeError(
                "EXPECTED_FAILURE: naive exp-softmax-log CE produced a non-finite value"
            )
        raise AssertionError("naive CE unexpectedly remained finite")

    if mode == "reverse-kl":
        p_logits = torch.log(
            torch.tensor([[0.90, 0.05, 0.05]], dtype=torch.float64)
        )
        q_logits = torch.log(
            torch.tensor([[0.34, 0.33, 0.33]], dtype=torch.float64)
        )
        expected = kl_from_logits(p_logits, q_logits)
        reversed_library_call = F.kl_div(
            F.log_softmax(p_logits, dim=1),
            F.softmax(q_logits, dim=1),
            reduction="batchmean",
        )
        difference = float(abs(expected.item() - reversed_library_call.item()))
        if difference > 0.1:
            raise RuntimeError(
                "EXPECTED_FAILURE: reversed F.kl_div arguments computed KL(Q||P)"
            )
        raise AssertionError("reversed KL fixture did not expose the direction error")

    if mode == "unpaired-bootstrap":
        baseline = torch.linspace(-1.0, 1.0, 101, dtype=torch.float64)
        candidate = baseline + 0.25
        n_resamples = 500
        generator_a = torch.Generator(device="cpu").manual_seed(111)
        generator_b = torch.Generator(device="cpu").manual_seed(222)
        indices_a = torch.randint(0, 101, (n_resamples, 101), generator=generator_a)
        indices_b = torch.randint(0, 101, (n_resamples, 101), generator=generator_b)
        wrong_differences = candidate[indices_a].mean(dim=1) - baseline[indices_b].mean(
            dim=1
        )
        low, high = torch.quantile(
            wrong_differences,
            torch.tensor([0.025, 0.975], dtype=torch.float64),
        ).tolist()
        if high - low > 1e-6:
            raise RuntimeError(
                "EXPECTED_FAILURE: unpaired resampling destroyed the zero-width paired CI"
            )
        raise AssertionError("unpaired bootstrap fixture did not expose the error")

    raise ValueError(f"unsupported failure mode={mode}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    self_test_parser = subparsers.add_parser("self-test")
    self_test_parser.set_defaults(handler="self-test")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument(
        "--output", type=Path, default=Path("artifacts/lesson03_report.json")
    )
    run_parser.set_defaults(handler="run")
    inject_parser = subparsers.add_parser("inject")
    inject_parser.add_argument(
        "--mode",
        choices=["naive-ce", "reverse-kl", "unpaired-bootstrap"],
        required=True,
    )
    inject_parser.set_defaults(handler="inject")
    return parser


def main() -> None:
    configure_runtime()
    args = build_parser().parse_args()
    if args.handler == "self-test":
        print_self_test(self_test_results())
        return
    if args.handler == "run":
        print_self_test(self_test_results())
        report = run_experiment(Config())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print_experiment(report, args.output)
        return
    inject_failure(args.mode)


if __name__ == "__main__":
    main()
