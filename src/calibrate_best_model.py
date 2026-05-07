from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

import advanced_submit as adv
import full_centered_train as fct
import hierarchical_centered_train as hct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="multi-split calibration search for the current best model")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--split-seeds", type=str, default="42,52,62")
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--initial-summary", type=str, default=None)
    parser.add_argument("--search-mode", type=str, choices=["coarse", "fine"], default="coarse")
    return parser.parse_args()


def parse_split_seeds(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def load_model(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    model = hct.HierarchicalClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, tokenizer, model


def load_initial_params(summary_path: str | None) -> dict | None:
    if not summary_path:
        return None
    with Path(summary_path).open("r", encoding="utf-8") as fp:
        data = json.load(fp)
    if "best" in data and "params" in data["best"]:
        return data["best"]["params"]
    return None


def infer_split(
    checkpoint_path: str,
    train_tar: str,
    split_seed: int,
    val_per_class: int,
    batch_size: int,
    num_workers: int,
    device: str,
) -> dict:
    checkpoint, tokenizer, model = load_model(checkpoint_path, device)
    all_samples = fct.build_train_samples(train_tar)
    _, val_samples, stats = fct.split_full_train(all_samples, val_per_class, split_seed)
    dataset = fct.LazyCenteredDataset(
        val_samples,
        tokenizer,
        int(checkpoint["model_config"]["max_len"]),
        include_labels=True,
    )
    loader = fct.make_loader(dataset, batch_size, False, tokenizer.pad_id, num_workers)
    metrics = hct.evaluate(model, loader, device)
    dataset.close()
    behavior_rules, decision_rules = rpe.build_rule_tensors(metrics["raw_texts"])
    return {
        "split_seed": split_seed,
        "sample_stats": stats,
        "behavior_probs": metrics["behavior_probs"],
        "decision_probs": metrics["decision_probs"],
        "behavior_rules": behavior_rules,
        "decision_rules": decision_rules,
        "behavior_labels": metrics["behavior_labels"],
        "decision_labels": metrics["decision_labels"],
    }


def gated_behavior_probs(behavior_probs: torch.Tensor, decision_probs: torch.Tensor, gate_factor: float) -> torch.Tensor:
    adjusted = behavior_probs.clone()
    decision_pred = decision_probs.argmax(dim=-1)
    combat_id = ime.DECISION_LABELS.index("combat")
    for idx in range(adjusted.size(0)):
        mask_ids = ime.AVOID_KIND_IDS if int(decision_pred[idx]) == combat_id else ime.COMBAT_KIND_IDS
        for kind_id in mask_ids:
            adjusted[idx, kind_id] *= gate_factor
    adjusted = adjusted / adjusted.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return adjusted


def score_metrics(
    behavior_probs: torch.Tensor,
    decision_probs: torch.Tensor,
    behavior_labels: list[int],
    decision_labels: list[int],
    gate_factor: float,
) -> dict:
    adjusted_behavior = gated_behavior_probs(behavior_probs, decision_probs, gate_factor)
    behavior_preds = adjusted_behavior.argmax(dim=-1)
    decision_preds = decision_probs.argmax(dim=-1)
    behavior_targets = torch.tensor(behavior_labels, dtype=torch.long)
    decision_targets = torch.tensor(decision_labels, dtype=torch.long)
    behavior_acc = float((behavior_preds == behavior_targets).float().mean().item())
    decision_acc = float((decision_preds == decision_targets).float().mean().item())
    return {
        "behavior_acc": behavior_acc,
        "decision_acc": decision_acc,
        "composite_score": 0.7 * decision_acc + 0.3 * behavior_acc,
    }


def apply_params(split: dict, params: dict) -> tuple[torch.Tensor, torch.Tensor]:
    behavior_probs, decision_probs = rpe.apply_rules(
        split["behavior_probs"],
        split["decision_probs"],
        split["behavior_rules"],
        split["decision_rules"],
        params["behavior_alpha"],
        params["decision_alpha"],
    )

    decision_probs = decision_probs.clone()
    decision_probs[:, ime.DECISION_LABELS.index("combat")] *= params["combat_scale"]
    decision_probs = decision_probs / decision_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    behavior_probs = behavior_probs.clone()
    behavior_probs[:, adv.KIND_LABELS.index("BeingResuce")] *= params["rescue_scale"]
    behavior_probs[:, adv.KIND_LABELS.index("Action")] *= params["action_scale"]
    behavior_probs[:, adv.KIND_LABELS.index("SkillStart")] *= params["skill_scale"]
    behavior_probs[:, adv.KIND_LABELS.index("Grenade")] *= params["grenade_scale"]
    behavior_probs = behavior_probs / behavior_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return behavior_probs, decision_probs


def evaluate_params(split: dict, params: dict) -> dict:
    behavior_probs, decision_probs = apply_params(split, params)
    return score_metrics(
        behavior_probs,
        decision_probs,
        split["behavior_labels"],
        split["decision_labels"],
        params["gate_factor"],
    )


def aggregate_metrics(splits: list[dict], params: dict) -> dict:
    split_metrics = []
    for split in splits:
        split_metrics.append({"split_seed": split["split_seed"], **evaluate_params(split, params)})
    composites = [item["composite_score"] for item in split_metrics]
    decisions = [item["decision_acc"] for item in split_metrics]
    behaviors = [item["behavior_acc"] for item in split_metrics]
    return {
        "params": dict(params),
        "mean_composite_score": statistics.fmean(composites),
        "std_composite_score": statistics.pstdev(composites) if len(composites) > 1 else 0.0,
        "mean_decision_acc": statistics.fmean(decisions),
        "mean_behavior_acc": statistics.fmean(behaviors),
        "split_metrics": split_metrics,
    }


def build_search_space(initial: dict, mode: str) -> dict[str, list[float]]:
    if mode == "fine":
        return {
            "behavior_alpha": sorted({max(0.0, round(initial["behavior_alpha"] + delta, 3)) for delta in (-0.025, -0.0125, 0.0, 0.0125, 0.025)}),
            "decision_alpha": sorted({max(0.0, round(initial["decision_alpha"] + delta, 3)) for delta in (-0.025, -0.0125, 0.0, 0.0125, 0.025)}),
            "gate_factor": sorted({max(0.05, round(initial["gate_factor"] + delta, 3)) for delta in (-0.03, -0.015, 0.0, 0.015, 0.03)}),
            "combat_scale": sorted({max(0.85, round(initial["combat_scale"] + delta, 3)) for delta in (-0.04, -0.02, 0.0, 0.02, 0.04)}),
            "rescue_scale": sorted({max(0.8, round(initial["rescue_scale"] + delta, 3)) for delta in (-0.04, -0.02, 0.0, 0.02, 0.04)}),
            "action_scale": sorted({max(0.8, round(initial["action_scale"] + delta, 3)) for delta in (-0.04, -0.02, 0.0, 0.02, 0.04)}),
            "skill_scale": sorted({max(0.8, round(initial["skill_scale"] + delta, 3)) for delta in (-0.04, -0.02, 0.0, 0.02, 0.04)}),
            "grenade_scale": sorted({max(0.8, round(initial["grenade_scale"] + delta, 3)) for delta in (-0.04, -0.02, 0.0, 0.02, 0.04)}),
        }
    return {
        "behavior_alpha": [0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2],
        "decision_alpha": [0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4],
        "gate_factor": [0.1, 0.12, 0.15, 0.18, 0.2, 0.24],
        "combat_scale": [0.94, 0.97, 1.0, 1.03, 1.06],
        "rescue_scale": [0.9, 0.96, 1.0, 1.04, 1.08],
        "action_scale": [0.92, 0.96, 1.0, 1.04, 1.08],
        "skill_scale": [0.92, 0.96, 1.0, 1.04, 1.08],
        "grenade_scale": [0.92, 0.96, 1.0, 1.04, 1.08],
    }


def coordinate_search(splits: list[dict], initial: dict, rounds: int, mode: str) -> dict:
    search_space = build_search_space(initial, mode)

    current = dict(initial)
    best = aggregate_metrics(splits, current)
    for _ in range(rounds):
        improved = False
        for name, values in search_space.items():
            local_best = best
            local_params = dict(current)
            for value in values:
                trial = dict(current)
                trial[name] = value
                metrics = aggregate_metrics(splits, trial)
                if metrics["mean_composite_score"] > local_best["mean_composite_score"]:
                    local_best = metrics
                    local_params = dict(trial)
            if local_best["mean_composite_score"] > best["mean_composite_score"]:
                current = local_params
                best = local_best
                improved = True
        if not improved:
            break
    return best


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_seeds = parse_split_seeds(args.split_seeds)
    splits = [
        infer_split(
            args.checkpoint,
            args.train_tar,
            split_seed,
            args.val_per_class,
            args.batch_size,
            args.num_workers,
            args.device,
        )
        for split_seed in split_seeds
    ]

    default_params = {
        "behavior_alpha": 0.1,
        "decision_alpha": 0.3,
        "gate_factor": 0.15,
        "combat_scale": 1.0,
        "rescue_scale": 1.0,
        "action_scale": 1.0,
        "skill_scale": 1.0,
        "grenade_scale": 1.0,
    }
    initial_params = load_initial_params(args.initial_summary) or default_params
    base = aggregate_metrics(splits, default_params)
    initial = aggregate_metrics(splits, initial_params)
    best = coordinate_search(splits, initial_params, args.rounds, args.search_mode)

    summary = {
        "checkpoint": args.checkpoint,
        "split_seeds": split_seeds,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
        "base": base,
        "initial": initial,
        "best": best,
        "search_mode": args.search_mode,
    }
    with (output_dir / "calibrate_best_model_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print(json.dumps({"base_mean_composite_score": base["mean_composite_score"]}, ensure_ascii=False))
    print(json.dumps({"initial_mean_composite_score": initial["mean_composite_score"]}, ensure_ascii=False))
    print(json.dumps({"best_mean_composite_score": best["mean_composite_score"]}, ensure_ascii=False))
    print(json.dumps({"best_params": best["params"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
