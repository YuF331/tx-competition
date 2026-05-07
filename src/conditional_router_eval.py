from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import advanced_submit as adv
import combat_specialist_rerank as csr
import full_centered_train as fct
import hierarchical_centered_train as hct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


RESCUE_KEYWORDS = [
    "\u5f7b\u5e95\u6b7b\u4ea1\u540e\u590d\u6d3b",
    "\u6551\u8d77\u540e",
    "\u6291\u5236\u4f24\u60c5",
    "\u5012\u5730",
]
GRENADE_KEYWORDS = [
    "\u624b\u70ae\u7206\u70b8",
    "\u8033\u9e23",
    "\u95ea\u5149\u547d\u4e2d",
    "\u9707\u7206",
]
LOOT_KEYWORDS = [
    "\u3010\u88c5\u5907\u3011",
    "\u8033\u673a",
    "\u5934\u76d4",
    "\u7784\u51c6\u901f\u5ea6",
    "\u79fb\u901f",
]
SKILL_KEYWORDS = [
    "\u52a8\u529b\u63a8\u8fdb",
    "\u7ffb\u6eda",
    "C304",
    "\u63a8\u8fdb\u7279\u6548",
    "\u52a0\u901f",
    "\u7d27\u6025\u56de\u907f",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="conditional router on top of specialist rerank")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--specialist-checkpoint", type=str, required=True)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def keyword_count(text: str, keywords: list[str]) -> int:
    return sum(text.count(keyword) for keyword in keywords)


def build_route_masks(raw_texts: list[str]) -> dict[str, torch.Tensor]:
    grenade = []
    rescue = []
    loot = []
    skill = []
    for text in raw_texts:
        grenade.append(keyword_count(text, GRENADE_KEYWORDS) >= 1)
        rescue.append(keyword_count(text, RESCUE_KEYWORDS) >= 1)
        loot.append(keyword_count(text, LOOT_KEYWORDS) >= 3)
        skill.append(keyword_count(text, SKILL_KEYWORDS) >= 1)
    return {
        "grenade": torch.tensor(grenade, dtype=torch.bool),
        "rescue": torch.tensor(rescue, dtype=torch.bool),
        "loot": torch.tensor(loot, dtype=torch.bool),
        "skill": torch.tensor(skill, dtype=torch.bool),
    }


def apply_router(
    behavior_probs: torch.Tensor,
    decision_probs: torch.Tensor,
    masks: dict[str, torch.Tensor],
    grenade_boost: float,
    rescue_boost: float,
    loot_boost: float,
    skill_boost: float,
    combat_gate: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    behavior = behavior_probs.clone()
    decision = decision_probs.clone()

    grenade_mask = masks["grenade"] & ((behavior[:, csr.FIRE_ID] + behavior[:, csr.GRENADE_ID]) >= combat_gate)
    rescue_mask = masks["rescue"]
    loot_mask = masks["loot"]
    skill_mask = masks["skill"] & ~rescue_mask & ~loot_mask

    if grenade_mask.any():
        behavior[grenade_mask, csr.GRENADE_ID] *= grenade_boost
        behavior[grenade_mask, csr.FIRE_ID] *= 0.95
        behavior[grenade_mask, adv.KIND_LABELS.index("SkillStart")] *= 0.85
        decision[grenade_mask, ime.DECISION_LABELS.index("combat")] *= 1.05

    if rescue_mask.any():
        behavior[rescue_mask, adv.KIND_LABELS.index("BeingResuce")] *= rescue_boost
        behavior[rescue_mask, adv.KIND_LABELS.index("SkillStart")] *= 0.8
        behavior[rescue_mask, csr.FIRE_ID] *= 0.8
        behavior[rescue_mask, csr.GRENADE_ID] *= 0.8
        decision[rescue_mask, ime.DECISION_LABELS.index("avoid")] *= 1.06

    if loot_mask.any():
        behavior[loot_mask, adv.KIND_LABELS.index("Looting")] *= loot_boost
        behavior[loot_mask, adv.KIND_LABELS.index("Action")] *= 0.88
        behavior[loot_mask, adv.KIND_LABELS.index("SkillStart")] *= 0.9
        decision[loot_mask, ime.DECISION_LABELS.index("avoid")] *= 1.04

    if skill_mask.any():
        behavior[skill_mask, adv.KIND_LABELS.index("SkillStart")] *= skill_boost
        behavior[skill_mask, adv.KIND_LABELS.index("Action")] *= 0.92
        decision[skill_mask, ime.DECISION_LABELS.index("avoid")] *= 1.02

    behavior = behavior / behavior.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    decision = decision / decision.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return behavior, decision


def search_best_router(behavior_probs, decision_probs, raw_texts, behavior_labels, decision_labels):
    masks = build_route_masks(raw_texts)
    best = None
    for grenade_boost in [1.05, 1.1, 1.15]:
        for rescue_boost in [1.05, 1.1, 1.15]:
            for loot_boost in [1.03, 1.06]:
                for skill_boost in [1.03, 1.06]:
                    for combat_gate in [0.3, 0.35, 0.4]:
                        b, d = apply_router(
                            behavior_probs,
                            decision_probs,
                            masks,
                            grenade_boost,
                            rescue_boost,
                            loot_boost,
                            skill_boost,
                            combat_gate,
                        )
                        metrics = ime.score_metrics(b, d, behavior_labels, decision_labels)
                        if best is None or metrics["composite_score"] > best["metrics"]["composite_score"]:
                            best = {
                                "grenade_boost": grenade_boost,
                                "rescue_boost": rescue_boost,
                                "loot_boost": loot_boost,
                                "skill_boost": skill_boost,
                                "combat_gate": combat_gate,
                                "metrics": metrics,
                            }
    return best


def load_full_pipeline_probs(base_checkpoint_path, specialist_checkpoint_path, train_tar, val_per_class, batch_size, num_workers, device):
    base_checkpoint = torch.load(base_checkpoint_path, map_location="cpu")
    specialist_checkpoint = torch.load(specialist_checkpoint_path, map_location="cpu")
    base_tokenizer = adv.SimpleTokenizer.from_state_dict(base_checkpoint["tokenizer_state"])
    specialist_tokenizer = adv.SimpleTokenizer.from_state_dict(specialist_checkpoint["tokenizer_state"])

    all_samples = fct.build_train_samples(train_tar)
    _, val_samples, _ = fct.split_full_train(all_samples, val_per_class, 42)

    base_model = hct.HierarchicalClassifier(**base_checkpoint["model_config"])
    base_model.load_state_dict(base_checkpoint["model_state_dict"])
    base_model.eval()
    specialist_model = csr.CombatOnlyClassifier(**specialist_checkpoint["model_config"]).to(device)
    specialist_model.load_state_dict(specialist_checkpoint["model_state_dict"])
    specialist_model.eval()

    base_val_dataset = fct.LazyCenteredDataset(val_samples, base_tokenizer, base_checkpoint["model_config"]["max_len"], include_labels=True)
    base_val_loader = fct.make_loader(base_val_dataset, batch_size, False, base_tokenizer.pad_id, 0)
    combat_val_dataset = csr.CombatDataset(val_samples, specialist_tokenizer, specialist_checkpoint["model_config"]["max_len"], include_labels=False)
    combat_val_loader = csr.make_loader(combat_val_dataset, batch_size, False, specialist_tokenizer.pad_id, num_workers)

    base_behavior_probs = []
    base_decision_probs = []
    behavior_labels = []
    decision_labels = []
    raw_texts = []
    with torch.no_grad():
        for batch in base_val_loader:
            dl, al, cl = base_model(batch["input_ids"], batch["attention_mask"])
            bp, dp = hct.build_kind_probs(dl, al, cl)
            base_behavior_probs.append(bp)
            base_decision_probs.append(dp)
            behavior_labels.extend(batch["behavior_label"].tolist())
            decision_labels.extend(batch["decision_label"].tolist())
            raw_texts.extend(batch["raw_text"])
    behavior_probs = torch.cat(base_behavior_probs, dim=0)
    decision_probs = torch.cat(base_decision_probs, dim=0)
    behavior_rules, decision_rules = rpe.build_rule_tensors(raw_texts)
    base_rule = rpe.search_best_rule_params(
        behavior_probs,
        decision_probs,
        behavior_rules,
        decision_rules,
        behavior_labels,
        decision_labels,
    )
    behavior_probs, decision_probs = rpe.apply_rules(
        behavior_probs,
        decision_probs,
        behavior_rules,
        decision_rules,
        base_rule["behavior_alpha"],
        base_rule["decision_alpha"],
    )
    behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)

    specialist_probs = csr.predict_specialist_probs(specialist_model, combat_val_loader, device)
    rerank = specialist_checkpoint["rerank"]
    combat_mass = behavior_probs[:, csr.FIRE_ID] + behavior_probs[:, csr.GRENADE_ID]
    base_split = torch.stack(
        [
            behavior_probs[:, csr.FIRE_ID] / combat_mass.clamp_min(1e-8),
            behavior_probs[:, csr.GRENADE_ID] / combat_mass.clamp_min(1e-8),
        ],
        dim=-1,
    )
    mixed = rerank["alpha"] * base_split + (1.0 - rerank["alpha"]) * specialist_probs
    mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    mask = combat_mass >= rerank["threshold"]
    behavior_probs[mask, csr.FIRE_ID] = combat_mass[mask] * mixed[mask, 0]
    behavior_probs[mask, csr.GRENADE_ID] = combat_mass[mask] * mixed[mask, 1]

    base_val_dataset.close()
    combat_val_dataset.close()
    return {
        "behavior_probs": behavior_probs,
        "decision_probs": decision_probs,
        "behavior_labels": behavior_labels,
        "decision_labels": decision_labels,
        "raw_texts": raw_texts,
        "base_rule": base_rule,
        "base_checkpoint": base_checkpoint,
        "specialist_checkpoint": specialist_checkpoint,
        "base_tokenizer": base_tokenizer,
        "specialist_tokenizer": specialist_tokenizer,
        "base_model": base_model,
        "specialist_model": specialist_model,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_full_pipeline_probs(
        args.specialist_checkpoint.replace("best_model.pt", "../hierarchical_step1_full/best_model.pt") if False else torch.load(args.specialist_checkpoint, map_location="cpu")["base_checkpoint"],
        args.specialist_checkpoint,
        args.train_tar,
        args.val_per_class,
        args.batch_size,
        args.num_workers,
        args.device,
    )
    best_router = search_best_router(
        loaded["behavior_probs"],
        loaded["decision_probs"],
        loaded["raw_texts"],
        loaded["behavior_labels"],
        loaded["decision_labels"],
    )

    summary = {
        "base_metrics": ime.score_metrics(
            loaded["behavior_probs"],
            loaded["decision_probs"],
            loaded["behavior_labels"],
            loaded["decision_labels"],
        ),
        "best_router": best_router,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }
    with (output_dir / "conditional_router_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    if args.test_dir:
        base_checkpoint = loaded["base_checkpoint"]
        specialist_checkpoint = loaded["specialist_checkpoint"]
        base_model = loaded["base_model"]
        specialist_model = loaded["specialist_model"]
        base_tokenizer = loaded["base_tokenizer"]
        specialist_tokenizer = loaded["specialist_tokenizer"]
        test_samples = fct.build_test_samples(args.test_dir)
        base_test_dataset = fct.LazyCenteredDataset(test_samples, base_tokenizer, base_checkpoint["model_config"]["max_len"], include_labels=False)
        base_test_loader = fct.make_loader(base_test_dataset, args.batch_size, False, base_tokenizer.pad_id, args.num_workers)
        combat_test_dataset = csr.CombatDataset(test_samples, specialist_tokenizer, specialist_checkpoint["model_config"]["max_len"], include_labels=False)
        combat_test_loader = csr.make_loader(combat_test_dataset, args.batch_size, False, specialist_tokenizer.pad_id, args.num_workers)
        all_behavior_probs = []
        all_decision_probs = []
        all_raw_texts = []
        question_ids = []
        with torch.no_grad():
            for batch in base_test_loader:
                dl, al, cl = base_model(batch["input_ids"], batch["attention_mask"])
                bp, dp = hct.build_kind_probs(dl, al, cl)
                all_behavior_probs.append(bp)
                all_decision_probs.append(dp)
                all_raw_texts.extend(batch["raw_text"])
                question_ids.extend(batch["question_id"])
        behavior_probs = torch.cat(all_behavior_probs, dim=0)
        decision_probs = torch.cat(all_decision_probs, dim=0)
        behavior_rules, decision_rules = rpe.build_rule_tensors(all_raw_texts)
        behavior_probs, decision_probs = rpe.apply_rules(
            behavior_probs,
            decision_probs,
            behavior_rules,
            decision_rules,
            loaded["base_rule"]["behavior_alpha"],
            loaded["base_rule"]["decision_alpha"],
        )
        behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)
        specialist_probs = csr.predict_specialist_probs(specialist_model, combat_test_loader, args.device)
        combat_mass = behavior_probs[:, csr.FIRE_ID] + behavior_probs[:, csr.GRENADE_ID]
        base_split = torch.stack(
            [
                behavior_probs[:, csr.FIRE_ID] / combat_mass.clamp_min(1e-8),
                behavior_probs[:, csr.GRENADE_ID] / combat_mass.clamp_min(1e-8),
            ],
            dim=-1,
        )
        rerank = specialist_checkpoint["rerank"]
        mixed = rerank["alpha"] * base_split + (1.0 - rerank["alpha"]) * specialist_probs
        mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        mask = combat_mass >= rerank["threshold"]
        behavior_probs[mask, csr.FIRE_ID] = combat_mass[mask] * mixed[mask, 0]
        behavior_probs[mask, csr.GRENADE_ID] = combat_mass[mask] * mixed[mask, 1]
        route_masks = build_route_masks(all_raw_texts)
        behavior_probs, decision_probs = apply_router(
            behavior_probs,
            decision_probs,
            route_masks,
            best_router["grenade_boost"],
            best_router["rescue_boost"],
            best_router["loot_boost"],
            best_router["skill_boost"],
            best_router["combat_gate"],
        )
        pred_kind_indices = behavior_probs.argmax(dim=-1).tolist()
        adv.save_submission(question_ids, pred_kind_indices, output_dir / "submission.xlsx")
        with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig") as fp:
            fp.write("题目序号,意图决策,动作行为,预测类别\n")
            for qid, kind_idx in zip(question_ids, pred_kind_indices):
                kind = adv.KIND_LABELS[kind_idx]
                fp.write(f"{qid},{adv.INTENT_TEXT_BY_KIND[kind]},{adv.ACTION_TEXT_BY_KIND[kind]},{kind}\n")
        base_test_dataset.close()
        combat_test_dataset.close()

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
