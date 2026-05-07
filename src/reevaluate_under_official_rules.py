from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import advanced_submit as adv
import calibrate_best_model as cbm
import official_scoring as oscore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="re-evaluate a calibrated model under the official preliminary rules")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--calibration-summary", type=str, required=True)
    parser.add_argument("--split-seeds", type=str, default="42,52,62")
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-path", type=str, required=True)
    return parser.parse_args()


def parse_split_seeds(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def main() -> None:
    args = parse_args()
    with Path(args.calibration_summary).open("r", encoding="utf-8") as fp:
        params = json.load(fp)["best"]["params"]

    split_metrics = []
    for split_seed in parse_split_seeds(args.split_seeds):
        split = cbm.infer_split(
            args.checkpoint,
            args.train_tar,
            split_seed,
            args.val_per_class,
            args.batch_size,
            args.num_workers,
            args.device,
        )
        behavior_probs, _ = cbm.apply_params(split, params)
        pred_kinds = [adv.KIND_LABELS[idx] for idx in behavior_probs.argmax(dim=-1).tolist()]
        true_kinds = [adv.KIND_LABELS[idx] for idx in split["behavior_labels"]]
        metrics = oscore.score_from_kinds(pred_kinds, true_kinds)
        metrics["split_seed"] = split_seed
        split_metrics.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False))

    summary = {
        "checkpoint": args.checkpoint,
        "calibration_summary": args.calibration_summary,
        "split_metrics": split_metrics,
        "mean_composite_score": sum(item["composite_score"] for item in split_metrics) / len(split_metrics),
        "mean_decision_acc": sum(item["decision_acc"] for item in split_metrics) / len(split_metrics),
        "mean_behavior_acc": sum(item["behavior_acc"] for item in split_metrics) / len(split_metrics),
        "scoring_formula": "0.7 * major-category accuracy + 0.3 * exact-action accuracy",
    }
    with Path(args.output_path).open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
