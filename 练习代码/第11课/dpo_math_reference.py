"""第 11 课：DPO 数学、梯度与方向性参考验真。

只处理已经算好的序列 log-probability，不训练语言模型。参考脚本用于
交叉核验；学习者仍应先独立实现。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


class AuditError(RuntimeError):
    """可预期的实验契约失败。"""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _finite_tensor(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise AuditError("NONFINITE_INPUT", f"{name} contains NaN or inf")


def dpo_terms(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    reference_chosen_logp: torch.Tensor,
    reference_rejected_logp: torch.Tensor,
    beta: float,
) -> dict[str, torch.Tensor]:
    """返回逐样本 DPO loss 与中间量。

    logp 必须是 response token 的 log-probability 之和；prompt token 不计入。
    reference 在真实训练中必须冻结，这里显式 detach 以隔离梯度。
    """

    if not math.isfinite(beta) or beta <= 0:
        raise AuditError("INVALID_BETA", f"beta must be finite and > 0, got {beta}")
    tensors = {
        "policy_chosen_logp": policy_chosen_logp,
        "policy_rejected_logp": policy_rejected_logp,
        "reference_chosen_logp": reference_chosen_logp,
        "reference_rejected_logp": reference_rejected_logp,
    }
    shape = policy_chosen_logp.shape
    for name, value in tensors.items():
        if value.shape != shape:
            raise AuditError("SHAPE_MISMATCH", f"{name}={tuple(value.shape)} expected={tuple(shape)}")
        _finite_tensor(name, value)

    policy_advantage = policy_chosen_logp - policy_rejected_logp
    reference_advantage = (
        reference_chosen_logp.detach() - reference_rejected_logp.detach()
    )
    relative_margin = policy_advantage - reference_advantage
    preference_logit = beta * relative_margin
    losses = F.softplus(-preference_logit)  # exactly -log(sigmoid(logit)), stably
    return {
        "losses": losses,
        "policy_advantage": policy_advantage,
        "reference_advantage": reference_advantage,
        "relative_margin": relative_margin,
        "preference_logit": preference_logit,
        "preference_probability": torch.sigmoid(preference_logit),
    }


def dpo_loss(*args: Any, **kwargs: Any) -> torch.Tensor:
    return dpo_terms(*args, **kwargs)["losses"].mean()


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def audit_reference_lineage(expected_hash: str, actual_payload: Any) -> str:
    actual_hash = canonical_sha256(actual_payload)
    if actual_hash != expected_hash:
        raise AuditError(
            "REFERENCE_HASH_MISMATCH",
            f"expected={expected_hash} actual={actual_hash}",
        )
    return actual_hash


def _assert_close(name: str, actual: float, expected: float, atol: float) -> None:
    if not math.isfinite(actual) or abs(actual - expected) > atol:
        raise AssertionError(f"{name}: actual={actual} expected={expected} atol={atol}")


def run_self_test() -> dict[str, Any]:
    torch.set_default_dtype(torch.float64)
    pc = torch.tensor([-2.0, -3.0], requires_grad=True)
    pr = torch.tensor([-2.5, -2.8], requires_grad=True)
    rc = torch.tensor([-2.2, -2.9], requires_grad=True)
    rr = torch.tensor([-2.4, -2.7], requires_grad=True)
    beta = 0.4

    terms = dpo_terms(pc, pr, rc, rr, beta)
    loss = terms["losses"].mean()
    loss.backward()
    if rc.grad is not None or rr.grad is not None:
        raise AssertionError("reference tensors received gradients")

    # 手写标量对拍：softplus(-z) 的稳定形式。
    manual_losses = []
    for a, b, c, d in zip(pc.detach(), pr.detach(), rc.detach(), rr.detach()):
        z = beta * ((a.item() - b.item()) - (c.item() - d.item()))
        manual_losses.append(max(0.0, -z) + math.log1p(math.exp(-abs(z))))
    manual = sum(manual_losses) / len(manual_losses)
    _assert_close("manual_loss", loss.item(), manual, 1e-12)

    # 自动梯度 vs 中心差分，只扰动第一个 chosen policy logp。
    epsilon = 1e-6
    with torch.no_grad():
        pc_plus = pc.detach().clone()
        pc_minus = pc.detach().clone()
        pc_plus[0] += epsilon
        pc_minus[0] -= epsilon
    fd = (
        dpo_loss(pc_plus, pr.detach(), rc.detach(), rr.detach(), beta).item()
        - dpo_loss(pc_minus, pr.detach(), rc.detach(), rr.detach(), beta).item()
    ) / (2 * epsilon)
    _assert_close("finite_difference_gradient", pc.grad[0].item(), fd, 1e-9)

    if not (pc.grad < 0).all() or not (pr.grad > 0).all():
        raise AssertionError("policy gradient directions are wrong")

    # chosen 相对优势增加，loss 必须下降；rejected 增加，loss 必须上升。
    base = dpo_loss(pc.detach(), pr.detach(), rc.detach(), rr.detach(), beta).item()
    chosen_up = dpo_loss(pc.detach() + 0.5, pr.detach(), rc.detach(), rr.detach(), beta).item()
    rejected_up = dpo_loss(pc.detach(), pr.detach() + 0.5, rc.detach(), rr.detach(), beta).item()
    if not chosen_up < base < rejected_up:
        raise AssertionError("DPO directionality test failed")

    # π_theta == π_ref 时，每条样本的相对 margin=0，loss=log(2)。
    tie = dpo_loss(rc.detach(), rr.detach(), rc.detach(), rr.detach(), beta).item()
    _assert_close("policy_reference_tie", tie, math.log(2.0), 1e-12)

    # 极端 logit 仍稳定；天真 -log(sigmoid(z)) 会产生 inf。
    extreme_good = dpo_loss(
        torch.tensor([1.0e6]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        1.0,
    )
    extreme_bad = dpo_loss(
        torch.tensor([-1.0e6]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        1.0,
    )
    if not torch.isfinite(extreme_good) or not torch.isfinite(extreme_bad):
        raise AssertionError("stable DPO loss became non-finite")

    lineage = {"model": "tiny-sft", "revision": "sha256:abc", "step": 20}
    lineage_hash = canonical_sha256(lineage)
    audit_reference_lineage(lineage_hash, lineage)

    return {
        "status": "pass",
        "tests": 9,
        "loss": loss.item(),
        "manual_diff": abs(loss.item() - manual),
        "gradient_diff": abs(pc.grad[0].item() - fd),
        "base_loss": base,
        "chosen_up_loss": chosen_up,
        "rejected_up_loss": rejected_up,
        "tie_loss": tie,
        "extreme_good_loss": extreme_good.item(),
        "extreme_bad_loss": extreme_bad.item(),
        "reference_gradient_is_none": True,
        "reference_hash": lineage_hash,
    }


def run_demo(beta: float) -> dict[str, Any]:
    pc = torch.tensor([-2.0], dtype=torch.float64, requires_grad=True)
    pr = torch.tensor([-2.5], dtype=torch.float64, requires_grad=True)
    rc = torch.tensor([-2.2], dtype=torch.float64)
    rr = torch.tensor([-2.4], dtype=torch.float64)
    terms = dpo_terms(pc, pr, rc, rr, beta)
    loss = terms["losses"].mean()
    loss.backward()
    return {
        "status": "pass",
        "beta": beta,
        "policy_chosen_logp": pc.item(),
        "policy_rejected_logp": pr.item(),
        "reference_chosen_logp": rc.item(),
        "reference_rejected_logp": rr.item(),
        "policy_advantage": terms["policy_advantage"].item(),
        "reference_advantage": terms["reference_advantage"].item(),
        "relative_margin": terms["relative_margin"].item(),
        "preference_logit": terms["preference_logit"].item(),
        "preference_probability": terms["preference_probability"].item(),
        "loss": loss.item(),
        "d_loss_d_policy_chosen": pc.grad.item(),
        "d_loss_d_policy_rejected": pr.grad.item(),
        "claim_boundary": "directional math check only; no model safety claim",
    }


def inject_fault(mode: str) -> None:
    if mode == "sign-flip":
        beta = 0.4
        pc = torch.tensor([-2.0])
        pr = torch.tensor([-2.5])
        rc = torch.tensor([-2.2])
        rr = torch.tensor([-2.4])
        margin = (pc - pr) - (rc - rr)
        wrong_base = F.softplus(beta * margin).item()
        wrong_chosen_up = F.softplus(beta * (margin + 0.5)).item()
        if wrong_chosen_up >= wrong_base:
            raise AuditError(
                "DPO_SIGN_REVERSED",
                f"chosen advantage increased but wrong loss rose {wrong_base:.6f}->{wrong_chosen_up:.6f}",
            )
        raise AssertionError("sign-flip fault escaped")

    if mode == "wrong-reference":
        expected = {"model": "tiny-sft", "revision": "sha256:abc", "step": 20}
        actual = {"model": "tiny-base", "revision": "sha256:def", "step": 0}
        audit_reference_lineage(canonical_sha256(expected), actual)
        raise AssertionError("wrong reference escaped")

    if mode == "beta-zero":
        zero = torch.tensor([0.0])
        dpo_loss(zero, zero, zero, zero, 0.0)
        raise AssertionError("beta=0 escaped")

    if mode == "detach-policy":
        original = torch.tensor([-2.0], requires_grad=True)
        rejected = torch.tensor([-2.5], requires_grad=True)
        detached_chosen = original.detach().clone().requires_grad_(True)
        loss = dpo_loss(
            detached_chosen,
            rejected,
            torch.tensor([-2.2]),
            torch.tensor([-2.4]),
            0.4,
        )
        loss.backward()
        if original.grad is None:
            raise AuditError("POLICY_GRADIENT_DISCONNECTED", "chosen policy tensor was detached")
        raise AssertionError("detach-policy fault escaped")

    raise ValueError(f"unsupported fault mode: {mode}")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    demo = sub.add_parser("demo")
    demo.add_argument("--beta", type=float, default=0.4)
    demo.add_argument("--output", type=Path)
    fault = sub.add_parser("inject")
    fault.add_argument(
        "--mode",
        required=True,
        choices=["sign-flip", "wrong-reference", "beta-zero", "detach-policy"],
    )
    args = parser.parse_args()

    try:
        if args.command == "self-test":
            report = run_self_test()
            print(
                "SELF_TEST_PASS "
                f"tests={report['tests']} gradient_diff={report['gradient_diff']:.3e} "
                f"reference_grad_none={report['reference_gradient_is_none']}"
            )
            print(
                "EVIDENCE "
                f"tie_loss={report['tie_loss']:.12f} chosen_up_loss={report['chosen_up_loss']:.12f} "
                f"base_loss={report['base_loss']:.12f} rejected_up_loss={report['rejected_up_loss']:.12f}"
            )
            print("CLAIM_BOUNDARY math_direction_only=true preference_data_validated=false safety_claim=false")
            return 0
        if args.command == "demo":
            report = run_demo(args.beta)
            if args.output:
                atomic_write_json(args.output.resolve(), report)
            print(
                "DEMO_PASS "
                f"loss={report['loss']:.6f} margin={report['relative_margin']:.6f} "
                f"p_preferred={report['preference_probability']:.6f}"
            )
            return 0
        inject_fault(args.mode)
    except AuditError as exc:
        if args.command == "inject":
            print(f"EXPECTED_FAILURE mode={args.mode} code={exc.code} detail={exc.detail}")
            return 1
        print(f"AUDIT_FAILURE code={exc.code} detail={exc.detail}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
