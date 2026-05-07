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
import raw_tail_multitask_train as rtt
import rule_postprocess_eval as rpe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="fuse current best chain with raw-tail view")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-checkpoint", type=str, required=True)
    parser.add_argument("--specialist-checkpoint", type=str, required=True)
    parser.add_argument("--raw-checkpoint", type=str, required=True)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_best_chain_probs(base_checkpoint_path, specialist_checkpoint_path, train_tar, val_per_class, batch_size, num_workers, device):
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

    behavior_probs = []
    decision_probs = []
    behavior_labels = []
    decision_labels = []
    raw_texts = []
    with torch.no_grad():
        for batch in base_val_loader:
            decision_logits, avoid_logits, combat_logits = base_model(batch["input_ids"], batch["attention_mask"])
            b_probs, d_probs = hct.build_kind_probs(decision_logits, avoid_logits, combat_logits)
            behavior_probs.append(b_probs)
            decision_probs.append(d_probs)
            behavior_labels.extend(batch["behavior_label"].tolist())
            decision_labels.extend(batch["decision_label"].tolist())
            raw_texts.extend(batch["raw_text"])
    behavior_probs = torch.cat(behavior_probs, dim=0)
    decision_probs = torch.cat(decision_probs, dim=0)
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
        "samples": val_samples,
        "behavior_probs": behavior_probs,
        "decision_probs": decision_probs,
        "behavior_labels": behavior_labels,
        "decision_labels": decision_labels,
        "base_checkpoint": base_checkpoint,
        "specialist_checkpoint": specialist_checkpoint,
        "base_tokenizer": base_tokenizer,
        "specialist_tokenizer": specialist_tokenizer,
        "base_model": base_model,
        "specialist_model": specialist_model,
        "base_rule": base_rule,
    }


def load_raw_probs(raw_checkpoint_path, train_tar, val_per_class, batch_size, num_workers, device):
    checkpoint = torch.load(raw_checkpoint_path, map_location="cpu")
    tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    model = adv.TransformerClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    all_samples = fct.build_train_samples(train_tar)
    _, val_samples, _ = fct.split_full_train(all_samples, val_per_class, 42)
    dataset = rtt.RawTailDataset(val_samples, tokenizer, checkpoint["model_config"]["max_len"], include_labels=True)
    loader = rtt.make_loader(dataset, batch_size, False, tokenizer.pad_id, num_workers)
    metrics = rtt.evaluate(model, loader, device)
    behavior_rules, decision_rules = rpe.build_rule_tensors(metrics["raw_texts"])
    best_rule = rpe.search_best_rule_params(
        metrics["behavior_probs"],
        metrics["decision_probs"],
        behavior_rules,
        decision_rules,
        metrics["behavior_labels"],
        metrics["decision_labels"],
    )
    behavior_probs, decision_probs = rpe.apply_rules(
        metrics["behavior_probs"],
        metrics["decision_probs"],
        behavior_rules,
        decision_rules,
        best_rule["behavior_alpha"],
        best_rule["decision_alpha"],
    )
    behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)
    dataset.close()
    return {
        "samples": val_samples,
        "behavior_probs": behavior_probs,
        "decision_probs": decision_probs,
        "checkpoint": checkpoint,
        "tokenizer": tokenizer,
        "model": model,
        "rule": best_rule,
    }


def search_best_fusion(best_chain, raw_view):
    best = None
    for bw in [i / 20.0 for i in range(8, 21)]:
        for dw in [i / 20.0 for i in range(14, 21)]:
            behavior_probs = bw * best_chain["behavior_probs"] + (1.0 - bw) * raw_view["behavior_probs"]
            decision_probs = dw * best_chain["decision_probs"] + (1.0 - dw) * raw_view["decision_probs"]
            behavior_probs = behavior_probs / behavior_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            decision_probs = decision_probs / decision_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)
            metrics = ime.score_metrics(
                behavior_probs,
                decision_probs,
                best_chain["behavior_labels"],
                best_chain["decision_labels"],
            )
            if best is None or metrics["composite_score"] > best["metrics"]["composite_score"]:
                best = {
                    "behavior_weight_best_chain": bw,
                    "decision_weight_best_chain": dw,
                    "metrics": metrics,
                }
    return best


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_chain = load_best_chain_probs(
        args.base_checkpoint,
        args.specialist_checkpoint,
        args.train_tar,
        args.val_per_class,
        args.batch_size,
        args.num_workers,
        args.device,
    )
    raw_view = load_raw_probs(
        args.raw_checkpoint,
        args.train_tar,
        args.val_per_class,
        args.batch_size,
        args.num_workers,
        args.device,
    )
    fusion = search_best_fusion(best_chain, raw_view)
    summary = {
        "best_chain_metrics": ime.score_metrics(
            best_chain["behavior_probs"],
            best_chain["decision_probs"],
            best_chain["behavior_labels"],
            best_chain["decision_labels"],
        ),
        "raw_view_metrics": ime.score_metrics(
            raw_view["behavior_probs"],
            raw_view["decision_probs"],
            best_chain["behavior_labels"],
            best_chain["decision_labels"],
        ),
        "fusion": fusion,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }
    with (output_dir / "multiview_fusion_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    if args.test_dir:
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
            best_chain["base_rule"]["behavior_alpha"],
            best_chain["base_rule"]["decision_alpha"],
        )
        behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)
        specialist_probs = csr.predict_specialist_probs(specialist_model, combat_test_loader, args.device)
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

        raw_behavior_probs = []
        raw_decision_probs = []
        raw_texts = []
        with torch.no_grad():
            for batch in raw_test_loader:
                behavior_logits, decision_logits = raw_model(
                    batch["input_ids"].to(args.device),
                    batch["attention_mask"].to(args.device),
                )
                raw_behavior_probs.append(torch.softmax(behavior_logits, dim=-1).cpu())
                raw_decision_probs.append(torch.softmax(decision_logits, dim=-1).cpu())
                raw_texts.extend(batch["raw_text"])
        raw_behavior_probs = torch.cat(raw_behavior_probs, dim=0)
        raw_decision_probs = torch.cat(raw_decision_probs, dim=0)
        raw_rules_b, raw_rules_d = rpe.build_rule_tensors(raw_texts)
        raw_behavior_probs, raw_decision_probs = rpe.apply_rules(
            raw_behavior_probs,
            raw_decision_probs,
            raw_rules_b,
            raw_rules_d,
            raw_view["rule"]["behavior_alpha"],
            raw_view["rule"]["decision_alpha"],
        )
        raw_behavior_probs = ime.gated_behavior_probs(raw_behavior_probs, raw_decision_probs)

        bw = fusion["behavior_weight_best_chain"]
        dw = fusion["decision_weight_best_chain"]
        fused_behavior_probs = bw * behavior_probs + (1.0 - bw) * raw_behavior_probs
        fused_decision_probs = dw * decision_probs + (1.0 - dw) * raw_decision_probs
        fused_behavior_probs = fused_behavior_probs / fused_behavior_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        fused_decision_probs = fused_decision_probs / fused_decision_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        fused_behavior_probs = ime.gated_behavior_probs(fused_behavior_probs, fused_decision_probs)
        pred_kind_indices = fused_behavior_probs.argmax(dim=-1).tolist()
        adv.save_submission(question_ids, pred_kind_indices, output_dir / "submission.xlsx")
        with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig") as fp:
            fp.write("题目序号,意图决策,动作行为,预测类别\n")
            for qid, kind_idx in zip(question_ids, pred_kind_indices):
                kind = adv.KIND_LABELS[kind_idx]
                fp.write(f"{qid},{adv.INTENT_TEXT_BY_KIND[kind]},{adv.ACTION_TEXT_BY_KIND[kind]},{kind}\n")

        base_test_dataset.close()
        combat_test_dataset.close()
        raw_test_dataset.close()

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
