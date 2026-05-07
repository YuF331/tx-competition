from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import advanced_submit as adv
import calibrate_best_model as cbm
import improved_multitask_eval as ime


class SoftBPOCalibrator(nn.Module):
    def __init__(self, gate_init: float = 0.15) -> None:
        super().__init__()
        gate_init = min(max(gate_init, 1e-4), 1.0 - 1e-4)
        self.behavior_bias = nn.Parameter(torch.zeros(len(adv.KIND_LABELS)))
        self.decision_bias = nn.Parameter(torch.zeros(len(ime.DECISION_LABELS)))
        self.log_behavior_temp = nn.Parameter(torch.zeros(()))
        self.log_decision_temp = nn.Parameter(torch.zeros(()))
        self.gate_logit = nn.Parameter(torch.tensor(math.log(gate_init / (1.0 - gate_init)), dtype=torch.float32))

    def forward(
        self,
        behavior_probs: torch.Tensor,
        decision_probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        behavior_temp = torch.exp(self.log_behavior_temp).clamp(0.7, 1.3)
        decision_temp = torch.exp(self.log_decision_temp).clamp(0.7, 1.3)

        behavior_logits = torch.log(behavior_probs.clamp_min(1e-8)) / behavior_temp + self.behavior_bias
        decision_logits = torch.log(decision_probs.clamp_min(1e-8)) / decision_temp + self.decision_bias

        behavior = torch.softmax(behavior_logits, dim=-1)
        decision = torch.softmax(decision_logits, dim=-1)

        gate_factor = torch.sigmoid(self.gate_logit)
        avoid_mass = decision[:, ime.DECISION_LABELS.index("avoid")].unsqueeze(-1)
        combat_mass = decision[:, ime.DECISION_LABELS.index("combat")].unsqueeze(-1)
        compatibility = torch.ones_like(behavior)
        for kind_id in ime.AVOID_KIND_IDS:
            compatibility[:, kind_id] = avoid_mass.squeeze(-1) + gate_factor * combat_mass.squeeze(-1)
        for kind_id in ime.COMBAT_KIND_IDS:
            compatibility[:, kind_id] = combat_mass.squeeze(-1) + gate_factor * avoid_mass.squeeze(-1)
        behavior = behavior * compatibility
        behavior = behavior / behavior.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return behavior, decision


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="boundary preference optimization on top of the calibrated best model")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--calibration-summary", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--split-seeds", type=str, default="42,52,62")
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--decision-pair-weight", type=float, default=0.6)
    parser.add_argument("--behavior-pair-weight", type=float, default=0.5)
    parser.add_argument("--reg-weight", type=float, default=1e-3)
    parser.add_argument("--prior-weight", type=float, default=0.0)
    return parser.parse_args()


def parse_split_seeds(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def build_split_tensors(
    checkpoint: str,
    calibration_summary: str,
    train_tar: str,
    split_seed: int,
    val_per_class: int,
    batch_size: int,
    num_workers: int,
    device: str,
) -> dict:
    split = cbm.infer_split(checkpoint, train_tar, split_seed, val_per_class, batch_size, num_workers, device)
    with Path(calibration_summary).open("r", encoding="utf-8") as fp:
        params = json.load(fp)["best"]["params"]
    behavior_probs, decision_probs = cbm.apply_params(split, params)
    return {
        "split_seed": split_seed,
        "behavior_probs": behavior_probs,
        "decision_probs": decision_probs,
        "behavior_labels": torch.tensor(split["behavior_labels"], dtype=torch.long),
        "decision_labels": torch.tensor(split["decision_labels"], dtype=torch.long),
        "base_params": params,
    }


def pairwise_margin_loss(log_probs: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    true_scores = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    masked = log_probs.clone()
    masked[torch.arange(masked.size(0), device=masked.device), labels] = -1e9
    hard_neg = masked.max(dim=-1).values
    return torch.relu(margin - (true_scores - hard_neg)).mean()


def evaluate_split(calibrator: SoftBPOCalibrator, split: dict, device: str) -> dict:
    with torch.no_grad():
        behavior_probs, decision_probs = calibrator(
            split["behavior_probs"].to(device),
            split["decision_probs"].to(device),
        )
    return {
        "split_seed": split["split_seed"],
        **ime.score_metrics(
            behavior_probs.cpu(),
            decision_probs.cpu(),
            split["behavior_labels"].tolist(),
            split["decision_labels"].tolist(),
        ),
    }


def aggregate_metrics(split_metrics: list[dict]) -> dict:
    composites = [item["composite_score"] for item in split_metrics]
    decisions = [item["decision_acc"] for item in split_metrics]
    behaviors = [item["behavior_acc"] for item in split_metrics]
    return {
        "mean_composite_score": statistics.fmean(composites),
        "std_composite_score": statistics.pstdev(composites) if len(composites) > 1 else 0.0,
        "mean_decision_acc": statistics.fmean(decisions),
        "mean_behavior_acc": statistics.fmean(behaviors),
        "split_metrics": split_metrics,
    }


def fit_calibrator(
    train_splits: list[dict],
    gate_init: float,
    args: argparse.Namespace,
) -> SoftBPOCalibrator:
    calibrator = SoftBPOCalibrator(gate_init=gate_init).to(args.device)
    optimizer = torch.optim.AdamW(calibrator.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    behavior_probs = torch.cat([split["behavior_probs"] for split in train_splits], dim=0).to(args.device)
    decision_probs = torch.cat([split["decision_probs"] for split in train_splits], dim=0).to(args.device)
    behavior_labels = torch.cat([split["behavior_labels"] for split in train_splits], dim=0).to(args.device)
    decision_labels = torch.cat([split["decision_labels"] for split in train_splits], dim=0).to(args.device)
    behavior_prior = torch.bincount(behavior_labels, minlength=len(adv.KIND_LABELS)).float()
    behavior_prior = (behavior_prior / behavior_prior.sum()).to(args.device)
    decision_prior = torch.bincount(decision_labels, minlength=len(ime.DECISION_LABELS)).float()
    decision_prior = (decision_prior / decision_prior.sum()).to(args.device)

    for _ in range(args.steps):
        out_behavior, out_decision = calibrator(behavior_probs, decision_probs)
        log_behavior = torch.log(out_behavior.clamp_min(1e-8))
        log_decision = torch.log(out_decision.clamp_min(1e-8))

        decision_ce = F.nll_loss(log_decision, decision_labels)
        behavior_ce = F.nll_loss(log_behavior, behavior_labels)
        decision_pair = pairwise_margin_loss(log_decision, decision_labels, args.margin)
        behavior_pair = pairwise_margin_loss(log_behavior, behavior_labels, args.margin)
        regularization = (
            calibrator.behavior_bias.pow(2).mean()
            + calibrator.decision_bias.pow(2).mean()
            + calibrator.log_behavior_temp.pow(2)
            + calibrator.log_decision_temp.pow(2)
            + calibrator.gate_logit.pow(2)
        )
        prior_loss = (
            F.kl_div(torch.log(out_behavior.mean(dim=0).clamp_min(1e-8)), behavior_prior, reduction="batchmean")
            + F.kl_div(torch.log(out_decision.mean(dim=0).clamp_min(1e-8)), decision_prior, reduction="batchmean")
        )

        loss = (
            0.7 * decision_ce
            + 0.3 * behavior_ce
            + args.decision_pair_weight * decision_pair
            + args.behavior_pair_weight * behavior_pair
            + args.reg_weight * regularization
            + args.prior_weight * prior_loss
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return calibrator


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_seeds = parse_split_seeds(args.split_seeds)
    splits = [
        build_split_tensors(
            args.checkpoint,
            args.calibration_summary,
            args.train_tar,
            split_seed,
            args.val_per_class,
            args.batch_size,
            args.num_workers,
            args.device,
        )
        for split_seed in split_seeds
    ]
    gate_init = float(splits[0]["base_params"]["gate_factor"])

    base_split_metrics = [
        {
            "split_seed": split["split_seed"],
            **ime.score_metrics(
                split["behavior_probs"],
                split["decision_probs"],
                split["behavior_labels"].tolist(),
                split["decision_labels"].tolist(),
            ),
        }
        for split in splits
    ]
    base = aggregate_metrics(base_split_metrics)

    cv_split_metrics = []
    for heldout_seed in split_seeds:
        train_splits = [split for split in splits if split["split_seed"] != heldout_seed]
        heldout = next(split for split in splits if split["split_seed"] == heldout_seed)
        calibrator = fit_calibrator(train_splits, gate_init, args)
        cv_split_metrics.append(evaluate_split(calibrator, heldout, args.device))
        print(json.dumps(cv_split_metrics[-1], ensure_ascii=False))
    cv = aggregate_metrics(cv_split_metrics)

    final_calibrator = fit_calibrator(splits, gate_init, args)
    fit_all_metrics = aggregate_metrics([evaluate_split(final_calibrator, split, args.device) for split in splits])

    checkpoint = {
        "base_params": splits[0]["base_params"],
        "gate_init": gate_init,
        "model_state_dict": final_calibrator.state_dict(),
        "steps": args.steps,
        "lr": args.lr,
        "margin": args.margin,
        "decision_pair_weight": args.decision_pair_weight,
        "behavior_pair_weight": args.behavior_pair_weight,
        "reg_weight": args.reg_weight,
        "prior_weight": args.prior_weight,
        "cv_metrics": cv,
        "fit_all_metrics": fit_all_metrics,
    }
    torch.save(checkpoint, output_dir / "bpo_calibrator.pt")

    summary = {
        "checkpoint": args.checkpoint,
        "calibration_summary": args.calibration_summary,
        "split_seeds": split_seeds,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
        "base": base,
        "cv_bpo": cv,
        "fit_all_bpo": fit_all_metrics,
    }
    with (output_dir / "bpo_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print(json.dumps({"base_mean_composite_score": base["mean_composite_score"]}, ensure_ascii=False))
    print(json.dumps({"cv_bpo_mean_composite_score": cv["mean_composite_score"]}, ensure_ascii=False))
    print(json.dumps({"fit_all_bpo_mean_composite_score": fit_all_metrics["mean_composite_score"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
