from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import advanced_submit as adv
import ensemble_submit as ens
import improved_multitask_eval as ime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="rule-based initial-round evaluation")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--train-per-class", type=int, default=1200)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens-structured", type=int, default=192)
    parser.add_argument("--max-tokens-raw", type=int, default=256)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=40000)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--decision-loss-weight", type=float, default=0.7)
    parser.add_argument("--behavior-loss-weight", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


BEHAVIOR_IDS = {label: idx for idx, label in enumerate(adv.KIND_LABELS)}
DECISION_IDS = {label: idx for idx, label in enumerate(ime.DECISION_LABELS)}


def keyword_count(text: str, keywords: list[str]) -> int:
    return sum(text.count(keyword) for keyword in keywords)


def rule_scores(text: str) -> tuple[torch.Tensor, torch.Tensor]:
    behavior = torch.zeros(len(adv.KIND_LABELS), dtype=torch.float32)
    decision = torch.zeros(len(ime.DECISION_LABELS), dtype=torch.float32)

    equip_score = keyword_count(
        text,
        [
            "\u3010\u88c5\u5907\u3011",
            "\u8033\u673a",
            "\u5934\u76d4",
            "\u7784\u51c6\u901f\u5ea6",
            "\u79fb\u901f",
            "\u62fe\u97f3",
            "\u964d\u566a",
        ],
    )
    skill_score = keyword_count(
        text,
        [
            "\u52a8\u529b\u63a8\u8fdb",
            "\u7ffb\u6eda",
            "C304",
            "\u63a8\u8fdb\u7279\u6548",
            "\u52a0\u901f",
            "\u7d27\u6025\u56de\u907f",
            "\u97f3\u65483",
        ],
    )
    rescue_score = keyword_count(
        text,
        [
            "\u6551\u8d77\u540e",
            "\u590d\u6d3b",
            "\u5012\u5730",
            "\u6291\u5236\u4f24\u60c5",
            "\u5f7b\u5e95\u6b7b\u4ea1\u540e\u590d\u6d3b",
            "\u6fd2\u6b7b",
        ],
    )
    rescue_exact_score = keyword_count(
        text,
        [
            "\u5f7b\u5e95\u6b7b\u4ea1\u540e\u590d\u6d3b",
            "\u6551\u8d77\u540e",
            "\u6291\u5236\u4f24\u60c5",
        ],
    )
    action_score = keyword_count(
        text,
        [
            "|\u52a8\u4f5c|",
            "\u5f00\u955c",
            "\u5173\u955c",
            "\u63a2\u5934",
            "\u8df3",
            "\u6ed1\u94f2",
            "\u56de\u6b63\u63a2\u5934",
        ],
    )
    fire_score = keyword_count(
        text,
        [
            "\u73a9\u5bb6\u9020\u6210\u4f24\u5bb3",
            "\u73a9\u5bb6\u51fb\u5012",
            "\u73a9\u5bb6\u6b7b\u4ea1",
            "\u51fb\u4e2d\u4f4d\u7f6e",
            "\u9020\u6210\u751f\u547d\u4f24\u5bb3",
        ],
    )
    ping_score = keyword_count(text, ["|\u6807\u70b9|"])
    grenade_score = keyword_count(
        text,
        [
            "\u624b\u70ae\u7206\u70b8",
            "\u7206\u70b8\u5bfc\u81f4\u8033\u9e23",
            "\u8033\u9e23",
            "\u95ea\u5149\u547d\u4e2d",
            "\u624b\u96f7",
            "\u4e22\u96f7",
            "\u9707\u7206",
        ],
    )

    if equip_score >= 4:
        behavior[BEHAVIOR_IDS["Looting"]] += min(2.8, 0.35 * equip_score)
        decision[DECISION_IDS["avoid"]] += 1.0

    if skill_score >= 1:
        behavior[BEHAVIOR_IDS["SkillStart"]] += min(2.5, 0.7 + 0.3 * skill_score)
        decision[DECISION_IDS["avoid"]] += 0.6

    if rescue_score >= 1:
        behavior[BEHAVIOR_IDS["BeingResuce"]] += min(3.0, 1.2 + 0.45 * rescue_score)
        decision[DECISION_IDS["avoid"]] += 1.2

    if rescue_exact_score >= 1:
        behavior[BEHAVIOR_IDS["BeingResuce"]] += min(2.4, 0.9 + 0.55 * rescue_exact_score)
        behavior[BEHAVIOR_IDS["SkillStart"]] *= 0.72
        decision[DECISION_IDS["avoid"]] += 0.8

    if action_score >= 2 and fire_score <= 2 and equip_score < 3:
        behavior[BEHAVIOR_IDS["Action"]] += min(2.2, 0.5 + 0.25 * action_score)
        decision[DECISION_IDS["avoid"]] += 0.5

    if fire_score >= 2:
        behavior[BEHAVIOR_IDS["Fire"]] += min(2.5, 0.6 + 0.25 * fire_score)
        decision[DECISION_IDS["combat"]] += 1.1

    if ping_score >= 1 and fire_score == 0 and equip_score == 0 and action_score == 0:
        behavior[BEHAVIOR_IDS["Grenade"]] += 0.9
        decision[DECISION_IDS["combat"]] += 0.4

    if grenade_score >= 1:
        behavior[BEHAVIOR_IDS["Grenade"]] += min(3.0, 0.9 + 0.45 * grenade_score)
        behavior[BEHAVIOR_IDS["Fire"]] *= 0.82
        behavior[BEHAVIOR_IDS["SkillStart"]] *= 0.78
        decision[DECISION_IDS["combat"]] += 0.7

    if grenade_score >= 2 and fire_score <= 2:
        behavior[BEHAVIOR_IDS["Grenade"]] += 0.8
        behavior[BEHAVIOR_IDS["Fire"]] *= 0.75

    if rescue_score > 0:
        behavior[BEHAVIOR_IDS["SkillStart"]] *= 0.7
    if equip_score > 0:
        behavior[BEHAVIOR_IDS["Action"]] *= 0.7
        behavior[BEHAVIOR_IDS["SkillStart"]] *= 0.85

    return behavior, decision


def build_rule_tensors(raw_texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    behavior_rules = []
    decision_rules = []
    for text in raw_texts:
        b, d = rule_scores(text)
        behavior_rules.append(b)
        decision_rules.append(d)
    return torch.stack(behavior_rules, dim=0), torch.stack(decision_rules, dim=0)


def apply_rules(
    behavior_probs: torch.Tensor,
    decision_probs: torch.Tensor,
    behavior_rules: torch.Tensor,
    decision_rules: torch.Tensor,
    behavior_alpha: float,
    decision_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    behavior = behavior_probs + behavior_alpha * behavior_rules
    decision = decision_probs + decision_alpha * decision_rules
    behavior = behavior / behavior.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    decision = decision / decision.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return behavior, decision


def search_best_rule_params(
    behavior_probs: torch.Tensor,
    decision_probs: torch.Tensor,
    behavior_rules: torch.Tensor,
    decision_rules: torch.Tensor,
    behavior_labels: list[int],
    decision_labels: list[int],
):
    best = None
    for behavior_alpha in [i / 20.0 for i in range(0, 13)]:
        for decision_alpha in [i / 20.0 for i in range(0, 13)]:
            b_probs, d_probs = apply_rules(
                behavior_probs,
                decision_probs,
                behavior_rules,
                decision_rules,
                behavior_alpha,
                decision_alpha,
            )
            metrics = ime.score_metrics(b_probs, d_probs, behavior_labels, decision_labels)
            if best is None or metrics["composite_score"] > best["metrics"]["composite_score"]:
                best = {
                    "behavior_alpha": behavior_alpha,
                    "decision_alpha": decision_alpha,
                    "metrics": metrics,
                }
    return best


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_train_samples = adv.build_train_samples_from_tar(args.train_tar)
    train_samples, val_samples, stats = adv.stratified_split(
        all_train_samples,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        seed=args.seed,
    )

    behavior_train, decision_train = ime.label_lists(train_samples)
    behavior_val, decision_val = ime.label_lists(val_samples)

    structured_train = adv.build_serialized_texts(train_samples)
    structured_val = adv.build_serialized_texts(val_samples)
    raw_train = ens.build_raw_tail_texts(train_samples)
    raw_val = ens.build_raw_tail_texts(val_samples)

    structured_model, structured_tokenizer, structured_history, structured_metrics = ime.train_single_view(
        structured_train,
        structured_val,
        behavior_train,
        decision_train,
        behavior_val,
        decision_val,
        args.max_tokens_structured,
        args,
        seed_offset=0,
    )
    raw_model, raw_tokenizer, raw_history, raw_metrics = ime.train_single_view(
        raw_train,
        raw_val,
        behavior_train,
        decision_train,
        behavior_val,
        decision_val,
        args.max_tokens_raw,
        args,
        seed_offset=97,
    )

    s_behavior, s_decision = ime.predict_probs(
        structured_model,
        structured_tokenizer,
        structured_val,
        args.max_tokens_structured,
        args,
    )
    r_behavior, r_decision = ime.predict_probs(
        raw_model,
        raw_tokenizer,
        raw_val,
        args.max_tokens_raw,
        args,
    )
    best_weight, base_ensemble_metrics = ime.search_best_weight(
        s_behavior,
        s_decision,
        r_behavior,
        r_decision,
        behavior_val,
        decision_val,
    )

    ensemble_behavior = best_weight * s_behavior + (1.0 - best_weight) * r_behavior
    ensemble_decision = best_weight * s_decision + (1.0 - best_weight) * r_decision
    behavior_rules, decision_rules = build_rule_tensors(raw_val)

    best_rule = search_best_rule_params(
        ensemble_behavior,
        ensemble_decision,
        behavior_rules,
        decision_rules,
        behavior_val,
        decision_val,
    )

    summary = {
        "sample_stats": stats,
        "structured_metrics": structured_metrics,
        "raw_metrics": raw_metrics,
        "base_ensemble_metrics": base_ensemble_metrics,
        "base_weights": {"structured": best_weight, "raw": 1.0 - best_weight},
        "rule_search_best": best_rule,
        "structured_history": structured_history,
        "raw_history": raw_history,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }

    with (output_dir / "rule_postprocess_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    if args.test_dir:
        test_samples = adv.build_test_samples(args.test_dir)
        structured_test = adv.build_serialized_texts(test_samples)
        raw_test = ens.build_raw_tail_texts(test_samples)

        s_behavior, s_decision = ime.predict_probs(
            structured_model,
            structured_tokenizer,
            structured_test,
            args.max_tokens_structured,
            args,
        )
        r_behavior, r_decision = ime.predict_probs(
            raw_model,
            raw_tokenizer,
            raw_test,
            args.max_tokens_raw,
            args,
        )
        test_behavior = best_weight * s_behavior + (1.0 - best_weight) * r_behavior
        test_decision = best_weight * s_decision + (1.0 - best_weight) * r_decision
        behavior_rules, decision_rules = build_rule_tensors(raw_test)
        test_behavior, test_decision = apply_rules(
            test_behavior,
            test_decision,
            behavior_rules,
            decision_rules,
            best_rule["behavior_alpha"],
            best_rule["decision_alpha"],
        )
        test_behavior = ime.gated_behavior_probs(test_behavior, test_decision)
        pred_kind_indices = test_behavior.argmax(dim=-1).tolist()
        adv.save_submission(
            [sample.question_id for sample in test_samples],
            pred_kind_indices,
            output_dir / "submission.xlsx",
        )


if __name__ == "__main__":
    main()
