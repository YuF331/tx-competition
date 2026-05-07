from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import advanced_submit as adv
import full_centered_train as fct
import hierarchical_centered_train as hct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="decision-first finetuning for hierarchical step1 base model")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--resume-checkpoint", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--train-limit-per-class", type=int, default=0)
    parser.add_argument("--val-limit-per-class", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--decision-loss-weight", type=float, default=1.25)
    parser.add_argument("--subclass-loss-weight", type=float, default=0.35)
    parser.add_argument("--kind-loss-weight", type=float, default=0.25)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--hard-fraction", type=float, default=0.25)
    parser.add_argument("--anchor-multiplier", type=float, default=1.0)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--freeze-subclass-heads", action="store_true")
    parser.add_argument("--sampler-power", type=float, default=0.7)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_checkpoint(path: str, device: str):
    checkpoint = torch.load(path, map_location="cpu")
    tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    model = hct.HierarchicalClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, tokenizer, model


def maybe_freeze(model: hct.HierarchicalClassifier, freeze_encoder: bool, freeze_subclass_heads: bool) -> None:
    if freeze_encoder:
        for name, param in model.named_parameters():
            if name.startswith("decision_head."):
                param.requires_grad = True
            elif freeze_subclass_heads and (name.startswith("avoid_head.") or name.startswith("combat_head.")):
                param.requires_grad = False
            else:
                param.requires_grad = False
        return
    if freeze_subclass_heads:
        for name, param in model.named_parameters():
            if name.startswith("avoid_head.") or name.startswith("combat_head."):
                param.requires_grad = False


def mine_hard_samples(model, dataloader, samples, device: str, hard_fraction: float):
    scored = defaultdict(list)
    offset = 0
    with torch.no_grad():
        for batch in dataloader:
            decision_logits, avoid_logits, combat_logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            _, decision_probs = hct.build_kind_probs(decision_logits, avoid_logits, combat_logits)
            decision_probs = decision_probs.cpu()
            labels = batch["decision_label"].tolist()
            preds = decision_probs.argmax(dim=-1).tolist()
            for i, label in enumerate(labels):
                sample = samples[offset + i]
                true_prob = float(decision_probs[i, label])
                difficulty = 1.0 - true_prob + (0.75 if preds[i] != label else 0.0)
                scored[label].append((difficulty, sample))
            offset += len(labels)

    hard_samples = []
    for label, items in scored.items():
        items.sort(key=lambda item: item[0], reverse=True)
        take = max(300, int(len(items) * hard_fraction))
        hard_samples.extend(sample for _, sample in items[:take])
    return hard_samples


def build_mix_samples(hard_samples, full_samples, seed: int, anchor_multiplier: float):
    rng = random.Random(seed)
    hard_ids = {sample.sample_id for sample in hard_samples}
    anchor_pool = [sample for sample in full_samples if sample.sample_id not in hard_ids]
    take = min(len(anchor_pool), int(len(hard_samples) * anchor_multiplier))
    anchor_samples = rng.sample(anchor_pool, take) if take > 0 else []
    return hard_samples + anchor_samples


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    decision_weights,
    behavior_weights,
    avoid_weights,
    combat_weights,
    args: argparse.Namespace,
):
    model.train()
    running_loss = 0.0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(args.device)
        attention_mask = batch["attention_mask"].to(args.device)
        behavior_targets = batch["behavior_label"].to(args.device)
        decision_targets = batch["decision_label"].to(args.device)

        decision_logits, avoid_logits, combat_logits = model(input_ids, attention_mask)
        kind_probs, _ = hct.build_kind_probs(decision_logits, avoid_logits, combat_logits)
        avoid_targets, combat_targets, avoid_mask, combat_mask = hct.make_local_targets(behavior_targets)

        decision_loss = F.cross_entropy(
            decision_logits,
            decision_targets,
            weight=decision_weights,
            label_smoothing=args.label_smoothing,
        )
        avoid_loss = hct.masked_ce(avoid_logits, avoid_targets, avoid_mask, avoid_weights)
        combat_loss = hct.masked_ce(combat_logits, combat_targets, combat_mask, combat_weights)
        subclass_loss = 0.5 * (avoid_loss + combat_loss)
        kind_loss = F.nll_loss(torch.log(kind_probs.clamp_min(1e-8)), behavior_targets, weight=behavior_weights)

        loss = (
            args.decision_loss_weight * decision_loss
            + args.subclass_loss_weight * subclass_loss
            + args.kind_loss_weight * kind_loss
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += loss.item()
    return running_loss / max(len(dataloader), 1)


def main() -> None:
    args = parse_args()
    fct.set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint, tokenizer, model = load_checkpoint(args.resume_checkpoint, args.device)
    maybe_freeze(model, args.freeze_encoder, args.freeze_subclass_heads)

    all_samples = fct.build_train_samples(args.train_tar)
    train_samples, val_samples, stats = fct.split_full_train(all_samples, args.val_per_class, args.seed)
    train_samples = fct.limit_per_class(train_samples, args.train_limit_per_class, args.seed + 11)
    val_samples = fct.limit_per_class(val_samples, args.val_limit_per_class, args.seed + 29)

    max_tokens = int(checkpoint["model_config"]["max_len"])
    mine_dataset = fct.LazyCenteredDataset(train_samples, tokenizer, max_tokens, include_labels=True)
    mine_loader = fct.make_loader(mine_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
    hard_samples = mine_hard_samples(model, mine_loader, train_samples, args.device, args.hard_fraction)
    finetune_samples = build_mix_samples(hard_samples, train_samples, args.seed, args.anchor_multiplier)

    train_dataset = fct.LazyCenteredDataset(finetune_samples, tokenizer, max_tokens, include_labels=True)
    val_dataset = fct.LazyCenteredDataset(val_samples, tokenizer, max_tokens, include_labels=True)
    decision_train = [ime.DECISION_LABELS.index(ime.KIND_TO_DECISION[sample.kind_label]) for sample in finetune_samples]
    behavior_train = [adv.KIND_LABELS.index(sample.kind_label) for sample in finetune_samples]
    train_sampler = fct.build_balanced_sampler(decision_train, args.sampler_power)
    train_loader = fct.make_loader(train_dataset, args.batch_size, True, tokenizer.pad_id, args.num_workers, train_sampler)
    val_loader = fct.make_loader(val_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)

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

    history = []
    best_state = None
    best_summary = None
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            decision_weights,
            behavior_weights,
            avoid_weights,
            combat_weights,
            args,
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
        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_loss,
            "base_behavior_acc": metrics["behavior_acc"],
            "base_decision_acc": metrics["decision_acc"],
            "base_composite_score": metrics["composite_score"],
            "rule_metrics": best_rule["metrics"],
            "rule_behavior_alpha": best_rule["behavior_alpha"],
            "rule_decision_alpha": best_rule["decision_alpha"],
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, ensure_ascii=False))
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

    model.load_state_dict(best_state)
    torch.save(
        {
            "arch": "hierarchical_decision_finetune_v1",
            "model_state_dict": best_state,
            "tokenizer_state": checkpoint["tokenizer_state"],
            "model_config": checkpoint["model_config"],
            "rule_config": {
                "behavior_alpha": best_summary["rule_behavior_alpha"],
                "decision_alpha": best_summary["rule_decision_alpha"],
            },
            "best_epoch_summary": best_summary,
            "initialized_from": args.resume_checkpoint,
        },
        output_dir / "best_model.pt",
    )

    result = {
        "sample_stats": stats,
        "hard_sample_size": len(hard_samples),
        "finetune_size": len(finetune_samples),
        "resume_checkpoint": args.resume_checkpoint,
        "history": history,
        "best_epoch_summary": best_summary,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }
    with (output_dir / "hierarchical_decision_finetune_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)

    if args.test_dir:
        test_samples = fct.build_test_samples(args.test_dir)
        test_dataset = fct.LazyCenteredDataset(test_samples, tokenizer, max_tokens, include_labels=False)
        test_loader = fct.make_loader(test_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
        all_behavior_probs = []
        all_decision_probs = []
        all_raw_texts = []
        question_ids = []
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                decision_logits, avoid_logits, combat_logits = model(
                    batch["input_ids"].to(args.device),
                    batch["attention_mask"].to(args.device),
                )
                behavior_probs, decision_probs = hct.build_kind_probs(decision_logits, avoid_logits, combat_logits)
                all_behavior_probs.append(behavior_probs.cpu())
                all_decision_probs.append(decision_probs.cpu())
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
            best_summary["rule_behavior_alpha"],
            best_summary["rule_decision_alpha"],
        )
        behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)
        pred_kind_indices = behavior_probs.argmax(dim=-1).tolist()
        adv.save_submission(question_ids, pred_kind_indices, output_dir / "submission.xlsx")
        with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig") as fp:
            fp.write("题目序号,意图决策,动作行为,预测类别\n")
            for qid, kind_idx in zip(question_ids, pred_kind_indices):
                kind = adv.KIND_LABELS[kind_idx]
                fp.write(f"{qid},{adv.INTENT_TEXT_BY_KIND[kind]},{adv.ACTION_TEXT_BY_KIND[kind]},{kind}\n")
        test_dataset.close()

    mine_dataset.close()
    train_dataset.close()
    val_dataset.close()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
