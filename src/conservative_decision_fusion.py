from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import advanced_submit as adv
import combat_specialist_rerank as csr
import decision_binary_train as dbt
import fgs_ambiguity_rerank as fgs
import full_centered_train as fct
import hierarchical_centered_train as hct
import improved_multitask_eval as ime
import multiview_fusion_eval as mvf
import raw_tail_multitask_train as rtt
import rule_postprocess_eval as rpe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="conservative decision fusion on top of current best chain")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-checkpoint", type=str, required=True)
    parser.add_argument("--specialist-checkpoint", type=str, required=True)
    parser.add_argument("--raw-checkpoint", type=str, required=True)
    parser.add_argument("--fgs-checkpoint", type=str, required=True)
    parser.add_argument("--decision-checkpoint", type=str, required=True)
    parser.add_argument("--decision-cache-dir", type=str, default=None)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def apply_fgs_rerank(
    behavior_probs: torch.Tensor,
    tri_probs: torch.Tensor,
    rerank_cfg: dict,
) -> torch.Tensor:
    fire_id = adv.KIND_LABELS.index("Fire")
    grenade_id = adv.KIND_LABELS.index("Grenade")
    skill_id = adv.KIND_LABELS.index("SkillStart")
    tri_mass = behavior_probs[:, fire_id] + behavior_probs[:, grenade_id] + behavior_probs[:, skill_id]
    base_split = torch.stack(
        [
            behavior_probs[:, fire_id] / tri_mass.clamp_min(1e-8),
            behavior_probs[:, grenade_id] / tri_mass.clamp_min(1e-8),
            behavior_probs[:, skill_id] / tri_mass.clamp_min(1e-8),
        ],
        dim=-1,
    )
    mixed = rerank_cfg["alpha"] * base_split + (1.0 - rerank_cfg["alpha"]) * tri_probs
    mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    mask = tri_mass >= rerank_cfg["threshold"]
    result = behavior_probs.clone()
    result[mask, fire_id] = tri_mass[mask] * mixed[mask, 0]
    result[mask, grenade_id] = tri_mass[mask] * mixed[mask, 1]
    result[mask, skill_id] = tri_mass[mask] * mixed[mask, 2]
    return result


def build_current_best_val(args: argparse.Namespace) -> dict:
    best_chain = mvf.load_best_chain_probs(
        args.base_checkpoint,
        args.specialist_checkpoint,
        args.train_tar,
        args.val_per_class,
        args.batch_size,
        args.num_workers,
        args.device,
    )
    raw_view = mvf.load_raw_probs(
        args.raw_checkpoint,
        args.train_tar,
        args.val_per_class,
        args.batch_size,
        args.num_workers,
        args.device,
    )

    fgs_checkpoint = torch.load(args.fgs_checkpoint, map_location="cpu")
    fusion = fgs_checkpoint["fusion"]
    rerank = fgs_checkpoint["rerank"]
    fgs_tokenizer = adv.SimpleTokenizer.from_state_dict(fgs_checkpoint["tokenizer_state"])
    fgs_model = fgs.FGSClassifier(**fgs_checkpoint["model_config"]).to(args.device)
    fgs_model.load_state_dict(fgs_checkpoint["model_state_dict"])
    fgs_model.eval()

    val_samples = best_chain["samples"]
    fgs_val_dataset = fgs.FGSDataset(
        val_samples,
        fgs_tokenizer,
        fgs_checkpoint["model_config"]["max_len"],
        include_labels=False,
    )
    fgs_val_loader = fgs.make_loader(
        fgs_val_dataset,
        args.batch_size,
        False,
        fgs_tokenizer.pad_id,
        args.num_workers,
    )
    tri_probs = fgs.predict_probs(fgs_model, fgs_val_loader, args.device)

    bw = fusion["behavior_weight_best_chain"]
    dw = fusion["decision_weight_best_chain"]
    behavior_probs = bw * best_chain["behavior_probs"] + (1.0 - bw) * raw_view["behavior_probs"]
    decision_probs = dw * best_chain["decision_probs"] + (1.0 - dw) * raw_view["decision_probs"]
    behavior_probs = behavior_probs / behavior_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    decision_probs = decision_probs / decision_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)
    behavior_probs = apply_fgs_rerank(behavior_probs, tri_probs, rerank)

    fgs_val_dataset.close()
    return {
        "samples": val_samples,
        "behavior_probs": behavior_probs,
        "decision_probs": decision_probs,
        "behavior_labels": best_chain["behavior_labels"],
        "decision_labels": best_chain["decision_labels"],
        "metrics": ime.score_metrics(
            behavior_probs,
            decision_probs,
            best_chain["behavior_labels"],
            best_chain["decision_labels"],
        ),
    }


def load_decision_binary_model(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    model = dbt.DecisionBinaryClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, tokenizer, model


def load_binary_val_probs(args: argparse.Namespace) -> dict:
    checkpoint, tokenizer, model = load_decision_binary_model(args.decision_checkpoint, args.device)
    cache_dir = Path(args.decision_cache_dir) if args.decision_cache_dir else None
    val_samples = None
    if cache_dir is not None and (cache_dir / "val.jsonl").exists():
        dataset = dbt.CachedDecisionDataset(
            cache_dir / "val.jsonl",
            tokenizer,
            checkpoint["model_config"]["max_len"],
            include_labels=True,
        )
    else:
        all_samples = fct.build_train_samples(args.train_tar)
        _, val_samples, _ = fct.split_full_train(all_samples, args.val_per_class, args.seed)
        dataset = dbt.DecisionDataset(
            val_samples,
            tokenizer,
            checkpoint["model_config"]["max_len"],
            raw_tail_lines=48,
            raw_tail_time_min=17.0,
            include_labels=True,
        )
    loader = dbt.make_loader(dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
    probs, raw_texts, _ = dbt.predict(model, loader, args.device)
    rule_alpha = checkpoint["best_epoch_summary"]["best_rule_alpha"]
    adjusted = dbt.apply_decision_rules(probs, rpe.build_rule_tensors(raw_texts)[1], rule_alpha)
    decision_labels = []
    if hasattr(dataset, "offsets"):
        with (cache_dir / "val.jsonl").open("r", encoding="utf-8") as fp:
            for offset in dataset.offsets:
                record = dbt.read_cache_record(fp, offset)
                decision_labels.append(int(record["decision_label"]))
    else:
        for sample in val_samples:
            decision_labels.append(dbt.DECISION_TO_ID[ime.KIND_TO_DECISION[sample.kind_label]])
    metrics = dbt.compute_metrics(adjusted, decision_labels)
    dataset.close()
    return {
        "decision_probs": adjusted,
        "metrics": metrics,
    }


def load_binary_test_probs(args: argparse.Namespace) -> tuple[torch.Tensor, list[str], list[int | None]]:
    checkpoint, tokenizer, model = load_decision_binary_model(args.decision_checkpoint, args.device)
    test_samples = fct.build_test_samples(args.test_dir)
    dataset = dbt.DecisionDataset(
        test_samples,
        tokenizer,
        checkpoint["model_config"]["max_len"],
        raw_tail_lines=48,
        raw_tail_time_min=17.0,
        include_labels=False,
    )
    loader = dbt.make_loader(dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
    probs, raw_texts, question_ids = dbt.predict(model, loader, args.device)
    rule_alpha = checkpoint["best_epoch_summary"]["best_rule_alpha"]
    adjusted = dbt.apply_decision_rules(probs, rpe.build_rule_tensors(raw_texts)[1], rule_alpha)
    dataset.close()
    return adjusted, raw_texts, question_ids


def search_conservative_fusion(
    behavior_probs: torch.Tensor,
    base_decision_probs: torch.Tensor,
    binary_decision_probs: torch.Tensor,
    behavior_labels: list[int],
    decision_labels: list[int],
) -> dict:
    best = {
        "threshold": None,
        "base_weight": None,
        "coverage": 0.0,
        "metrics": ime.score_metrics(behavior_probs, base_decision_probs, behavior_labels, decision_labels),
    }
    confidence = base_decision_probs.max(dim=-1).values
    for threshold in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        mask = confidence <= threshold
        coverage = float(mask.float().mean().item())
        if int(mask.sum().item()) == 0:
            continue
        for base_weight in [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50]:
            decision_probs = base_decision_probs.clone()
            decision_probs[mask] = (
                base_weight * base_decision_probs[mask]
                + (1.0 - base_weight) * binary_decision_probs[mask]
            )
            decision_probs = decision_probs / decision_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            metrics = ime.score_metrics(behavior_probs, decision_probs, behavior_labels, decision_labels)
            if metrics["composite_score"] > best["metrics"]["composite_score"]:
                best = {
                    "threshold": threshold,
                    "base_weight": base_weight,
                    "coverage": coverage,
                    "metrics": metrics,
                }
            elif (
                metrics["composite_score"] == best["metrics"]["composite_score"]
                and metrics["decision_acc"] > best["metrics"]["decision_acc"]
            ):
                best = {
                    "threshold": threshold,
                    "base_weight": base_weight,
                    "coverage": coverage,
                    "metrics": metrics,
                }
    return best


def apply_conservative_fusion(
    base_decision_probs: torch.Tensor,
    binary_decision_probs: torch.Tensor,
    threshold: float,
    base_weight: float,
) -> torch.Tensor:
    confidence = base_decision_probs.max(dim=-1).values
    mask = confidence <= threshold
    result = base_decision_probs.clone()
    result[mask] = base_weight * base_decision_probs[mask] + (1.0 - base_weight) * binary_decision_probs[mask]
    result = result / result.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return result


def build_current_best_test(args: argparse.Namespace) -> dict:
    best_chain = mvf.load_best_chain_probs(
        args.base_checkpoint,
        args.specialist_checkpoint,
        args.train_tar,
        args.val_per_class,
        args.batch_size,
        args.num_workers,
        args.device,
    )
    raw_view = mvf.load_raw_probs(
        args.raw_checkpoint,
        args.train_tar,
        args.val_per_class,
        args.batch_size,
        args.num_workers,
        args.device,
    )
    fgs_checkpoint = torch.load(args.fgs_checkpoint, map_location="cpu")
    fusion = fgs_checkpoint["fusion"]
    rerank = fgs_checkpoint["rerank"]
    fgs_tokenizer = adv.SimpleTokenizer.from_state_dict(fgs_checkpoint["tokenizer_state"])
    fgs_model = fgs.FGSClassifier(**fgs_checkpoint["model_config"]).to(args.device)
    fgs_model.load_state_dict(fgs_checkpoint["model_state_dict"])
    fgs_model.eval()

    test_samples = fct.build_test_samples(args.test_dir)
    base_checkpoint = best_chain["base_checkpoint"]
    specialist_checkpoint = best_chain["specialist_checkpoint"]
    base_model = best_chain["base_model"]
    specialist_model = best_chain["specialist_model"]
    base_tokenizer = best_chain["base_tokenizer"]
    specialist_tokenizer = best_chain["specialist_tokenizer"]
    raw_checkpoint = raw_view["checkpoint"]
    raw_model = raw_view["model"]
    raw_tokenizer = raw_view["tokenizer"]

    base_test_dataset = fct.LazyCenteredDataset(test_samples, base_tokenizer, base_checkpoint["model_config"]["max_len"], include_labels=False)
    base_test_loader = fct.make_loader(base_test_dataset, args.batch_size, False, base_tokenizer.pad_id, args.num_workers)
    combat_test_dataset = csr.CombatDataset(test_samples, specialist_tokenizer, specialist_checkpoint["model_config"]["max_len"], include_labels=False)
    combat_test_loader = csr.make_loader(combat_test_dataset, args.batch_size, False, specialist_tokenizer.pad_id, args.num_workers)
    raw_test_dataset = rtt.RawTailDataset(test_samples, raw_tokenizer, raw_checkpoint["model_config"]["max_len"], include_labels=False)
    raw_test_loader = rtt.make_loader(raw_test_dataset, args.batch_size, False, raw_tokenizer.pad_id, args.num_workers)
    fgs_test_dataset = fgs.FGSDataset(test_samples, fgs_tokenizer, fgs_checkpoint["model_config"]["max_len"], include_labels=False)
    fgs_test_loader = fgs.make_loader(fgs_test_dataset, args.batch_size, False, fgs_tokenizer.pad_id, args.num_workers)

    behavior_probs = []
    decision_probs = []
    raw_texts = []
    question_ids = []
    with torch.no_grad():
        for batch in base_test_loader:
            dl, al, cl = base_model(batch["input_ids"], batch["attention_mask"])
            bp, dp = hct.build_kind_probs(dl, al, cl)
            behavior_probs.append(bp)
            decision_probs.append(dp)
            raw_texts.extend(batch["raw_text"])
            question_ids.extend(batch["question_id"])
    behavior_probs = torch.cat(behavior_probs, dim=0)
    decision_probs = torch.cat(decision_probs, dim=0)
    behavior_rules, decision_rules = rpe.build_rule_tensors(raw_texts)
    behavior_probs, decision_probs = rpe.apply_rules(
        behavior_probs,
        decision_probs,
        behavior_rules,
        decision_rules,
        best_chain["base_rule"]["behavior_alpha"],
        best_chain["base_rule"]["decision_alpha"],
    )
    behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)

    specialist_probs = csr.predict_specialist_probs(specialist_model, combat_test_loader, args.device)
    specialist_rerank = best_chain["specialist_checkpoint"]["rerank"]
    combat_mass = behavior_probs[:, csr.FIRE_ID] + behavior_probs[:, csr.GRENADE_ID]
    base_split = torch.stack(
        [
            behavior_probs[:, csr.FIRE_ID] / combat_mass.clamp_min(1e-8),
            behavior_probs[:, csr.GRENADE_ID] / combat_mass.clamp_min(1e-8),
        ],
        dim=-1,
    )
    mixed = specialist_rerank["alpha"] * base_split + (1.0 - specialist_rerank["alpha"]) * specialist_probs
    mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    mask = combat_mass >= specialist_rerank["threshold"]
    behavior_probs[mask, csr.FIRE_ID] = combat_mass[mask] * mixed[mask, 0]
    behavior_probs[mask, csr.GRENADE_ID] = combat_mass[mask] * mixed[mask, 1]

    raw_behavior_probs = []
    raw_decision_probs = []
    raw_view_texts = []
    with torch.no_grad():
        for batch in raw_test_loader:
            bl, dl = raw_model(batch["input_ids"].to(args.device), batch["attention_mask"].to(args.device))
            raw_behavior_probs.append(torch.softmax(bl, dim=-1).cpu())
            raw_decision_probs.append(torch.softmax(dl, dim=-1).cpu())
            raw_view_texts.extend(batch["raw_text"])
    raw_behavior_probs = torch.cat(raw_behavior_probs, dim=0)
    raw_decision_probs = torch.cat(raw_decision_probs, dim=0)
    raw_rules_b, raw_rules_d = rpe.build_rule_tensors(raw_view_texts)
    raw_behavior_probs, raw_decision_probs = rpe.apply_rules(
        raw_behavior_probs,
        raw_decision_probs,
        raw_rules_b,
        raw_rules_d,
        raw_view["rule"]["behavior_alpha"],
        raw_view["rule"]["decision_alpha"],
    )
    raw_behavior_probs = ime.gated_behavior_probs(raw_behavior_probs, raw_decision_probs)

    fused_behavior_probs = fusion["behavior_weight_best_chain"] * behavior_probs + (1.0 - fusion["behavior_weight_best_chain"]) * raw_behavior_probs
    fused_decision_probs = fusion["decision_weight_best_chain"] * decision_probs + (1.0 - fusion["decision_weight_best_chain"]) * raw_decision_probs
    fused_behavior_probs = fused_behavior_probs / fused_behavior_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    fused_decision_probs = fused_decision_probs / fused_decision_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    fused_behavior_probs = ime.gated_behavior_probs(fused_behavior_probs, fused_decision_probs)

    tri_probs = fgs.predict_probs(fgs_model, fgs_test_loader, args.device)
    fused_behavior_probs = apply_fgs_rerank(fused_behavior_probs, tri_probs, rerank)

    base_test_dataset.close()
    combat_test_dataset.close()
    raw_test_dataset.close()
    fgs_test_dataset.close()

    return {
        "behavior_probs": fused_behavior_probs,
        "decision_probs": fused_decision_probs,
        "question_ids": question_ids,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    current_best = build_current_best_val(args)
    binary_view = load_binary_val_probs(args)
    best_fusion = search_conservative_fusion(
        current_best["behavior_probs"],
        current_best["decision_probs"],
        binary_view["decision_probs"],
        current_best["behavior_labels"],
        current_best["decision_labels"],
    )

    summary = {
        "base_metrics": current_best["metrics"],
        "binary_decision_metrics": binary_view["metrics"],
        "best_conservative_fusion": best_fusion,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }

    if args.test_dir and best_fusion["threshold"] is not None:
        test_base = build_current_best_test(args)
        test_binary_probs, _, question_ids = load_binary_test_probs(args)
        fused_decision_probs = apply_conservative_fusion(
            test_base["decision_probs"],
            test_binary_probs,
            best_fusion["threshold"],
            best_fusion["base_weight"],
        )
        pred_kind_indices = ime.gated_behavior_probs(test_base["behavior_probs"], fused_decision_probs).argmax(dim=-1).tolist()
        adv.save_submission(question_ids, pred_kind_indices, output_dir / "submission.xlsx")
        with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig") as fp:
            fp.write("题目序号,意图决策,动作行为,预测类别\n")
            for qid, kind_idx in zip(question_ids, pred_kind_indices):
                kind = adv.KIND_LABELS[kind_idx]
                fp.write(f"{qid},{adv.INTENT_TEXT_BY_KIND[kind]},{adv.ACTION_TEXT_BY_KIND[kind]},{kind}\n")

    with (output_dir / "conservative_decision_fusion_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
