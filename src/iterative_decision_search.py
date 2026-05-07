from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

import advanced_submit as adv
import full_centered_train as fct
import hierarchical_centered_train as hct
import hierarchical_decision_finetune as hdf
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="multi-split decision-finetune search")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--resume-checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--split-seeds", type=str, default="42,52,62")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--subclass-loss-weight", type=float, default=0.35)
    parser.add_argument("--kind-loss-weight", type=float, default=0.25)
    parser.add_argument("--sampler-power", type=float, default=0.7)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--train-limit-per-class", type=int, default=0)
    parser.add_argument("--val-limit-per-class", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help=(
            "name,hard_fraction,anchor_multiplier,decision_loss_weight,"
            "freeze_subclass_heads(0/1),freeze_encoder(0/1)"
        ),
    )
    return parser.parse_args()


def parse_split_seeds(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_candidate(raw: str) -> dict:
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 6:
        raise ValueError(f"invalid candidate spec: {raw}")
    return {
        "name": parts[0],
        "hard_fraction": float(parts[1]),
        "anchor_multiplier": float(parts[2]),
        "decision_loss_weight": float(parts[3]),
        "freeze_subclass_heads": bool(int(parts[4])),
        "freeze_encoder": bool(int(parts[5])),
    }


def rule_score_summary(metrics: dict, best_rule: dict) -> dict:
    return {
        "base_behavior_acc": metrics["behavior_acc"],
        "base_decision_acc": metrics["decision_acc"],
        "base_composite_score": metrics["composite_score"],
        "rule_metrics": best_rule["metrics"],
        "rule_behavior_alpha": best_rule["behavior_alpha"],
        "rule_decision_alpha": best_rule["decision_alpha"],
    }


def run_single_split(
    args: argparse.Namespace,
    candidate: dict,
    split_seed: int,
) -> dict:
    run_seed = split_seed + 1000
    fct.set_seed(run_seed)

    checkpoint, tokenizer, model = hdf.load_checkpoint(args.resume_checkpoint, args.device)
    hdf.maybe_freeze(model, candidate["freeze_encoder"], candidate["freeze_subclass_heads"])

    all_samples = fct.build_train_samples(args.train_tar)
    train_samples, val_samples, stats = fct.split_full_train(all_samples, args.val_per_class, split_seed)
    train_samples = fct.limit_per_class(train_samples, args.train_limit_per_class, split_seed + 11)
    val_samples = fct.limit_per_class(val_samples, args.val_limit_per_class, split_seed + 29)

    max_tokens = int(checkpoint["model_config"]["max_len"])
    mine_dataset = fct.LazyCenteredDataset(train_samples, tokenizer, max_tokens, include_labels=True)
    mine_loader = fct.make_loader(
        mine_dataset,
        args.batch_size,
        False,
        tokenizer.pad_id,
        args.num_workers,
    )
    hard_samples = hdf.mine_hard_samples(
        model,
        mine_loader,
        train_samples,
        args.device,
        candidate["hard_fraction"],
    )
    finetune_samples = hdf.build_mix_samples(
        hard_samples,
        train_samples,
        run_seed,
        candidate["anchor_multiplier"],
    )

    train_dataset = fct.LazyCenteredDataset(finetune_samples, tokenizer, max_tokens, include_labels=True)
    val_dataset = fct.LazyCenteredDataset(val_samples, tokenizer, max_tokens, include_labels=True)
    decision_train = [ime.DECISION_LABELS.index(ime.KIND_TO_DECISION[sample.kind_label]) for sample in finetune_samples]
    behavior_train = [adv.KIND_LABELS.index(sample.kind_label) for sample in finetune_samples]
    train_sampler = fct.build_balanced_sampler(decision_train, args.sampler_power)
    train_loader = fct.make_loader(
        train_dataset,
        args.batch_size,
        True,
        tokenizer.pad_id,
        args.num_workers,
        train_sampler,
    )
    val_loader = fct.make_loader(
        val_dataset,
        args.batch_size,
        False,
        tokenizer.pad_id,
        args.num_workers,
    )

    decision_weights = ime.make_class_weights(decision_train, len(ime.DECISION_LABELS)).to(args.device)
    behavior_weights = ime.make_class_weights(behavior_train, len(adv.KIND_LABELS)).to(args.device)
    avoid_labels_train = [hct.AVOID_LOCAL_ID[label] for label in behavior_train if label in hct.AVOID_LOCAL_ID]
    combat_labels_train = [hct.COMBAT_LOCAL_ID[label] for label in behavior_train if label in hct.COMBAT_LOCAL_ID]
    avoid_weights = ime.make_class_weights(avoid_labels_train, len(hct.AVOID_KINDS)).to(args.device)
    combat_weights = ime.make_class_weights(combat_labels_train, len(hct.COMBAT_KINDS)).to(args.device)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    train_args = argparse.Namespace(
        device=args.device,
        decision_loss_weight=candidate["decision_loss_weight"],
        subclass_loss_weight=args.subclass_loss_weight,
        kind_loss_weight=args.kind_loss_weight,
        label_smoothing=args.label_smoothing,
    )

    history = []
    best_state = None
    best_summary = None
    for epoch in range(1, args.epochs + 1):
        train_loss = hdf.train_one_epoch(
            model,
            train_loader,
            optimizer,
            decision_weights,
            behavior_weights,
            avoid_weights,
            combat_weights,
            train_args,
        )
        metrics = hct.evaluate(model, val_loader, args.device)
        behavior_rules, decision_rules = rpe.build_rule_tensors(metrics["raw_texts"])
        best_rule = rpe.search_best_rule_params(
            metrics["behavior_probs"],
            metrics["decision_probs"],
            behavior_rules,
            decision_rules,
            metrics["behavior_labels"],
            metrics["decision_labels"],
        )
        epoch_summary = rule_score_summary(metrics, best_rule)
        epoch_summary["epoch"] = epoch
        epoch_summary["train_loss"] = train_loss
        history.append(epoch_summary)

        if best_summary is None:
            best_summary = epoch_summary
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}
            continue
        if epoch_summary["rule_metrics"]["decision_acc"] > best_summary["rule_metrics"]["decision_acc"]:
            best_summary = epoch_summary
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}
            continue
        if (
            epoch_summary["rule_metrics"]["decision_acc"] == best_summary["rule_metrics"]["decision_acc"]
            and epoch_summary["rule_metrics"]["composite_score"] > best_summary["rule_metrics"]["composite_score"]
        ):
            best_summary = epoch_summary
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}

    del best_state
    mine_dataset.close()
    train_dataset.close()
    val_dataset.close()

    return {
        "split_seed": split_seed,
        "run_seed": run_seed,
        "sample_stats": stats,
        "hard_sample_size": len(hard_samples),
        "finetune_size": len(finetune_samples),
        "best_epoch_summary": best_summary,
        "history": history,
    }


def aggregate_runs(candidate: dict, split_runs: list[dict]) -> dict:
    composites = [run["best_epoch_summary"]["rule_metrics"]["composite_score"] for run in split_runs]
    decisions = [run["best_epoch_summary"]["rule_metrics"]["decision_acc"] for run in split_runs]
    behaviors = [run["best_epoch_summary"]["rule_metrics"]["behavior_acc"] for run in split_runs]
    hard_sizes = [run["hard_sample_size"] for run in split_runs]
    finetune_sizes = [run["finetune_size"] for run in split_runs]
    return {
        "candidate": candidate,
        "split_count": len(split_runs),
        "mean_composite_score": statistics.fmean(composites),
        "std_composite_score": statistics.pstdev(composites) if len(composites) > 1 else 0.0,
        "mean_decision_acc": statistics.fmean(decisions),
        "mean_behavior_acc": statistics.fmean(behaviors),
        "mean_hard_sample_size": statistics.fmean(hard_sizes),
        "mean_finetune_size": statistics.fmean(finetune_sizes),
        "best_single_split": max(split_runs, key=lambda item: item["best_epoch_summary"]["rule_metrics"]["composite_score"]),
        "split_runs": split_runs,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_seeds = parse_split_seeds(args.split_seeds)
    candidates = [parse_candidate(raw) for raw in args.candidate]
    results = []

    def flush_partial() -> None:
        payload = {
            "split_seeds": split_seeds,
            "epochs": args.epochs,
            "resume_checkpoint": args.resume_checkpoint,
            "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
            "results": results,
            "best_candidate": results[0] if results else None,
        }
        with (output_dir / "iterative_decision_search_summary.json").open("w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, indent=2)

    for candidate in candidates:
        split_runs = []
        for split_seed in split_seeds:
            result = run_single_split(args, candidate, split_seed)
            split_runs.append(result)
            short = {
                "candidate": candidate["name"],
                "split_seed": split_seed,
                "composite_score": result["best_epoch_summary"]["rule_metrics"]["composite_score"],
                "decision_acc": result["best_epoch_summary"]["rule_metrics"]["decision_acc"],
                "behavior_acc": result["best_epoch_summary"]["rule_metrics"]["behavior_acc"],
                "hard_sample_size": result["hard_sample_size"],
                "finetune_size": result["finetune_size"],
            }
            print(json.dumps(short, ensure_ascii=False))
            partial = aggregate_runs(candidate, split_runs)
            retained = [item for item in results if item["candidate"]["name"] != candidate["name"]]
            retained.append(partial)
            retained.sort(key=lambda item: item["mean_composite_score"], reverse=True)
            results = retained
            flush_partial()
        aggregate = aggregate_runs(candidate, split_runs)
        results = [item for item in results if item["candidate"]["name"] != candidate["name"]]
        results.append(aggregate)
        results.sort(key=lambda item: item["mean_composite_score"], reverse=True)
        short = {
            "candidate": candidate["name"],
            "mean_composite_score": aggregate["mean_composite_score"],
            "std_composite_score": aggregate["std_composite_score"],
            "mean_decision_acc": aggregate["mean_decision_acc"],
            "mean_behavior_acc": aggregate["mean_behavior_acc"],
        }
        print(json.dumps(short, ensure_ascii=False))
        flush_partial()

    results.sort(key=lambda item: item["mean_composite_score"], reverse=True)
    final_summary = {
        "split_seeds": split_seeds,
        "epochs": args.epochs,
        "resume_checkpoint": args.resume_checkpoint,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
        "results": results,
        "best_candidate": results[0] if results else None,
    }
    with (output_dir / "iterative_decision_search_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(final_summary, fp, ensure_ascii=False, indent=2)
    print(json.dumps({"best_candidate": final_summary["best_candidate"]["candidate"]["name"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
