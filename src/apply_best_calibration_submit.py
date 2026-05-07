from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from openpyxl import load_workbook

import advanced_submit as adv
import bpo_calibrate_best_model as bpo
import full_centered_train as fct
import hierarchical_centered_train as hct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


LEGACY_KIND_TO_DECISION = {
    "Action": "avoid",
    "BeingResuce": "avoid",
    "Fire": "combat",
    "Grenade": "combat",
    "Looting": "avoid",
    "SkillStart": "avoid",
}

CURRENT_KIND_TO_DECISION = {
    "Action": "combat",
    "BeingResuce": "avoid",
    "Fire": "combat",
    "Grenade": "combat",
    "Looting": "avoid",
    "SkillStart": "combat",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="apply calibrated inference to the current best model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--calibration-summary", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--template-path", type=str, default=None)
    parser.add_argument("--answercard-name", type=str, default="answercard_calibrated.xlsx")
    parser.add_argument("--bpo-checkpoint", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_params(summary_path: str) -> dict:
    with Path(summary_path).open("r", encoding="utf-8") as fp:
        data = json.load(fp)
    return data["best"]["params"]


def configure_hierarchy_layout(kind_to_decision: dict[str, str]) -> None:
    avoid_kind_ids = [adv.KIND_LABELS.index(kind) for kind, decision in kind_to_decision.items() if decision == "avoid"]
    combat_kind_ids = [adv.KIND_LABELS.index(kind) for kind, decision in kind_to_decision.items() if decision == "combat"]

    ime.KIND_TO_DECISION = dict(kind_to_decision)
    ime.AVOID_KIND_IDS = set(avoid_kind_ids)
    ime.COMBAT_KIND_IDS = set(combat_kind_ids)

    hct.AVOID_KINDS = [adv.KIND_LABELS[idx] for idx in avoid_kind_ids]
    hct.COMBAT_KINDS = [adv.KIND_LABELS[idx] for idx in combat_kind_ids]
    hct.AVOID_KIND_IDS = list(avoid_kind_ids)
    hct.COMBAT_KIND_IDS = list(combat_kind_ids)
    hct.AVOID_LOCAL_ID = {kind_id: idx for idx, kind_id in enumerate(hct.AVOID_KIND_IDS)}
    hct.COMBAT_LOCAL_ID = {kind_id: idx for idx, kind_id in enumerate(hct.COMBAT_KIND_IDS)}


def resolve_layout_from_checkpoint(checkpoint: dict) -> str:
    avoid_count = int(checkpoint["model_state_dict"]["avoid_head.weight"].shape[0])
    combat_count = int(checkpoint["model_state_dict"]["combat_head.weight"].shape[0])
    if (avoid_count, combat_count) == (2, 4):
        configure_hierarchy_layout(CURRENT_KIND_TO_DECISION)
        return "current_2avoid_4combat"
    if (avoid_count, combat_count) == (4, 2):
        configure_hierarchy_layout(LEGACY_KIND_TO_DECISION)
        return "legacy_4avoid_2combat"
    raise ValueError(f"Unsupported hierarchy head sizes avoid={avoid_count} combat={combat_count}")


def load_model(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    layout = resolve_layout_from_checkpoint(checkpoint)
    tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    model = hct.HierarchicalClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, tokenizer, model, layout


def apply_calibration(
    behavior_probs: torch.Tensor,
    decision_probs: torch.Tensor,
    params: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    decision = decision_probs.clone()
    decision[:, ime.DECISION_LABELS.index("combat")] *= float(params["combat_scale"])
    decision = decision / decision.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    behavior = behavior_probs.clone()
    behavior[:, adv.KIND_LABELS.index("BeingResuce")] *= float(params["rescue_scale"])
    behavior[:, adv.KIND_LABELS.index("Action")] *= float(params["action_scale"])
    behavior[:, adv.KIND_LABELS.index("SkillStart")] *= float(params["skill_scale"])
    behavior[:, adv.KIND_LABELS.index("Grenade")] *= float(params["grenade_scale"])
    behavior = behavior / behavior.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    gate_factor = float(params["gate_factor"])
    adjusted = behavior.clone()
    combat_id = ime.DECISION_LABELS.index("combat")
    decision_pred = decision.argmax(dim=-1)
    for idx in range(adjusted.size(0)):
        mask_ids = ime.AVOID_KIND_IDS if int(decision_pred[idx]) == combat_id else ime.COMBAT_KIND_IDS
        for kind_id in mask_ids:
            adjusted[idx, kind_id] *= gate_factor
    adjusted = adjusted / adjusted.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return adjusted, decision


def save_answercard_from_template(
    template_path: str,
    output_path: Path,
    question_ids: list[int],
    kind_indices: list[int],
) -> None:
    workbook = load_workbook(template_path)
    sheet = workbook[workbook.sheetnames[0]]
    for row_idx, (question_id, kind_idx) in enumerate(zip(question_ids, kind_indices), start=2):
        kind = adv.KIND_LABELS[kind_idx]
        sheet.cell(row=row_idx, column=1, value=int(question_id))
        sheet.cell(row=row_idx, column=2, value=adv.INTENT_TEXT_BY_KIND[kind])
        sheet.cell(row=row_idx, column=3, value=adv.ACTION_TEXT_BY_KIND[kind])
    workbook.save(output_path)


def apply_bpo(
    behavior_probs: torch.Tensor,
    decision_probs: torch.Tensor,
    bpo_checkpoint_path: str,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    checkpoint = torch.load(bpo_checkpoint_path, map_location="cpu")
    calibrator = bpo.SoftBPOCalibrator(gate_init=float(checkpoint["gate_init"])).to(device)
    calibrator.load_state_dict(checkpoint["model_state_dict"])
    calibrator.eval()
    with torch.no_grad():
        behavior, decision = calibrator(behavior_probs.to(device), decision_probs.to(device))
    return behavior.cpu(), decision.cpu()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint, tokenizer, model, layout = load_model(args.checkpoint, args.device)
    params = load_params(args.calibration_summary)

    test_samples = fct.build_test_samples(args.test_dir)
    dataset = fct.LazyCenteredDataset(
        test_samples,
        tokenizer,
        int(checkpoint["model_config"]["max_len"]),
        include_labels=False,
    )
    loader = fct.make_loader(
        dataset,
        args.batch_size,
        False,
        tokenizer.pad_id,
        args.num_workers,
    )

    all_behavior_probs = []
    all_decision_probs = []
    all_raw_texts = []
    question_ids = []
    with torch.no_grad():
        for batch in loader:
            decision_logits, avoid_logits, combat_logits = model(
                batch["input_ids"].to(args.device),
                batch["attention_mask"].to(args.device),
            )
            behavior_probs, decision_probs = hct.build_kind_probs(decision_logits, avoid_logits, combat_logits)
            all_behavior_probs.append(behavior_probs.cpu())
            all_decision_probs.append(decision_probs.cpu())
            all_raw_texts.extend(batch["raw_text"])
            question_ids.extend(batch["question_id"])
    dataset.close()

    behavior_probs = torch.cat(all_behavior_probs, dim=0)
    decision_probs = torch.cat(all_decision_probs, dim=0)
    behavior_rules, decision_rules = rpe.build_rule_tensors(all_raw_texts)
    behavior_probs, decision_probs = rpe.apply_rules(
        behavior_probs,
        decision_probs,
        behavior_rules,
        decision_rules,
        float(params["behavior_alpha"]),
        float(params["decision_alpha"]),
    )
    behavior_probs, decision_probs = apply_calibration(behavior_probs, decision_probs, params)
    if args.bpo_checkpoint:
        behavior_probs, decision_probs = apply_bpo(
            behavior_probs,
            decision_probs,
            args.bpo_checkpoint,
            args.device,
        )
    pred_kind_indices = behavior_probs.argmax(dim=-1).tolist()

    adv.save_submission(question_ids, pred_kind_indices, output_dir / "submission_calibrated.xlsx")

    with (output_dir / "predictions_calibrated.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["题目序号", "意图决策", "动作行为", "预测类别"])
        for question_id, kind_idx in zip(question_ids, pred_kind_indices):
            kind = adv.KIND_LABELS[kind_idx]
            writer.writerow([question_id, adv.INTENT_TEXT_BY_KIND[kind], adv.ACTION_TEXT_BY_KIND[kind], kind])

    if args.template_path:
        save_answercard_from_template(
            args.template_path,
            output_dir / args.answercard_name,
            question_ids,
            pred_kind_indices,
        )

    counts = Counter(adv.KIND_LABELS[kind_idx] for kind_idx in pred_kind_indices)
    summary = {
        "checkpoint": str(Path(args.checkpoint)),
        "calibration_summary": str(Path(args.calibration_summary)),
        "hierarchy_layout": layout,
        "params": params,
        "bpo_checkpoint": str(Path(args.bpo_checkpoint)) if args.bpo_checkpoint else None,
        "test_count": len(question_ids),
        "prediction_counts": dict(counts),
    }
    with (output_dir / "submission_calibrated_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
