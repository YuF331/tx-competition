from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

import advanced_submit as adv
import combat_specialist_rerank as csr
import full_centered_train as fct
import hierarchical_centered_train as hct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="hard-example fine-tuning for combat specialist")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--specialist-checkpoint", type=str, required=True)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hard-fraction", type=float, default=0.3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_specialist(path: str, device: str):
    checkpoint = torch.load(path, map_location="cpu")
    tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    model = csr.CombatOnlyClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, tokenizer, model


def mine_hard_samples(model, dataloader, samples, device: str, hard_fraction: float):
    scored = defaultdict(list)
    offset = 0
    with torch.no_grad():
        for batch in dataloader:
            probs = torch.softmax(model(batch["input_ids"].to(device), batch["attention_mask"].to(device)), dim=-1).cpu()
            labels = batch["combat_label"].tolist()
            for i, label in enumerate(labels):
                sample = samples[offset + i]
                true_prob = float(probs[i, label])
                pred = int(probs[i].argmax().item())
                difficulty = 1.0 - true_prob + (0.5 if pred != label else 0.0)
                scored[sample.kind_label].append((difficulty, sample))
            offset += len(labels)

    hard_samples = []
    for kind, items in scored.items():
        items.sort(key=lambda item: item[0], reverse=True)
        take = max(200, int(len(items) * hard_fraction))
        hard_samples.extend(sample for _, sample in items[:take])
    return hard_samples


def build_mix_samples(hard_samples, full_samples, seed: int):
    rng = random.Random(seed)
    hard_ids = {sample.sample_id for sample in hard_samples}
    normal_pool = [sample for sample in full_samples if sample.sample_id not in hard_ids]
    take = min(len(normal_pool), len(hard_samples))
    normal_samples = rng.sample(normal_pool, take)
    return hard_samples + normal_samples


def main() -> None:
    args = parse_args()
    fct.set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    specialist_ckpt, tokenizer, model = load_specialist(args.specialist_checkpoint, args.device)
    base_checkpoint_path = specialist_ckpt["base_checkpoint"]
    base_checkpoint = torch.load(base_checkpoint_path, map_location="cpu")

    all_samples = fct.build_train_samples(args.train_tar)
    train_samples, val_samples, stats = fct.split_full_train(all_samples, args.val_per_class, args.seed)
    combat_train = [sample for sample in train_samples if sample.kind_label in csr.COMBAT_KIND_TO_ID]

    mine_dataset = csr.CombatDataset(combat_train, tokenizer, specialist_ckpt["model_config"]["max_len"], include_labels=True)
    mine_loader = csr.make_loader(mine_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
    hard_samples = mine_hard_samples(model, mine_loader, combat_train, args.device, args.hard_fraction)
    finetune_samples = build_mix_samples(hard_samples, combat_train, args.seed)

    train_dataset = csr.CombatDataset(finetune_samples, tokenizer, specialist_ckpt["model_config"]["max_len"], include_labels=True)
    val_dataset = csr.CombatDataset(val_samples, tokenizer, specialist_ckpt["model_config"]["max_len"], include_labels=False)
    train_labels = [csr.COMBAT_KIND_TO_ID[sample.kind_label] for sample in finetune_samples]
    counts = torch.bincount(torch.tensor(train_labels, dtype=torch.long), minlength=2).float().clamp_min(1.0)
    class_weights = (1.0 / counts.sqrt()).tolist()
    train_loader = csr.make_loader(train_dataset, args.batch_size, True, tokenizer.pad_id, args.num_workers)
    val_loader = csr.make_loader(val_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)

    model.train()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=args.device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history = []
    best_state = None
    best_loss = None
    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        for batch in train_loader:
            logits = model(batch["input_ids"].to(args.device), batch["attention_mask"].to(args.device))
            loss = criterion(logits, batch["combat_label"].to(args.device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()
        epoch_loss = running_loss / max(len(train_loader), 1)
        history.append({"epoch": epoch, "train_loss": epoch_loss})
        print(json.dumps(history[-1], ensure_ascii=False))
        if best_loss is None or epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    base_tokenizer = adv.SimpleTokenizer.from_state_dict(base_checkpoint["tokenizer_state"])
    base_val_dataset = fct.LazyCenteredDataset(val_samples, base_tokenizer, base_checkpoint["model_config"]["max_len"], include_labels=True)
    base_val_loader = fct.make_loader(base_val_dataset, args.batch_size, False, base_tokenizer.pad_id, 0)
    base_model = hct.HierarchicalClassifier(**base_checkpoint["model_config"])
    base_model.load_state_dict(base_checkpoint["model_state_dict"])
    base_model.eval()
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
    base_behavior_probs = torch.cat(base_behavior_probs, dim=0)
    base_decision_probs = torch.cat(base_decision_probs, dim=0)
    behavior_rules, decision_rules = rpe.build_rule_tensors(raw_texts)
    base_rule = rpe.search_best_rule_params(
        base_behavior_probs,
        base_decision_probs,
        behavior_rules,
        decision_rules,
        behavior_labels,
        decision_labels,
    )
    base_behavior_probs, base_decision_probs = rpe.apply_rules(
        base_behavior_probs,
        base_decision_probs,
        behavior_rules,
        decision_rules,
        base_rule["behavior_alpha"],
        base_rule["decision_alpha"],
    )
    base_behavior_probs = ime.gated_behavior_probs(base_behavior_probs, base_decision_probs)

    specialist_probs = csr.predict_specialist_probs(model, val_loader, args.device)
    rerank = csr.score_with_rerank(
        base_behavior_probs,
        base_decision_probs,
        specialist_probs,
        behavior_labels,
        decision_labels,
    )

    checkpoint = {
        "arch": "combat_specialist_hard_v1",
        "model_state_dict": best_state,
        "tokenizer_state": tokenizer.state_dict(),
        "model_config": specialist_ckpt["model_config"],
        "base_checkpoint": base_checkpoint_path,
        "rerank": rerank,
        "hard_fraction": args.hard_fraction,
    }
    torch.save(checkpoint, output_dir / "best_model.pt")

    summary = {
        "sample_stats": stats,
        "combat_train_size": len(combat_train),
        "hard_sample_size": len(hard_samples),
        "finetune_size": len(finetune_samples),
        "history": history,
        "base_rule": base_rule,
        "rerank": rerank,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }
    with (output_dir / "combat_hard_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    if args.test_dir:
        test_samples = fct.build_test_samples(args.test_dir)
        base_test_dataset = fct.LazyCenteredDataset(test_samples, base_tokenizer, base_checkpoint["model_config"]["max_len"], include_labels=False)
        base_test_loader = fct.make_loader(base_test_dataset, args.batch_size, False, base_tokenizer.pad_id, args.num_workers)
        combat_test_dataset = csr.CombatDataset(test_samples, tokenizer, specialist_ckpt["model_config"]["max_len"], include_labels=False)
        combat_test_loader = csr.make_loader(combat_test_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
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
            base_rule["behavior_alpha"],
            base_rule["decision_alpha"],
        )
        behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)
        specialist_probs = csr.predict_specialist_probs(model, combat_test_loader, args.device)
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
        pred_kind_indices = behavior_probs.argmax(dim=-1).tolist()
        adv.save_submission(question_ids, pred_kind_indices, output_dir / "submission.xlsx")
        with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig") as fp:
            fp.write("题目序号,意图决策,动作行为,预测类别\n")
            for qid, kind_idx in zip(question_ids, pred_kind_indices):
                kind = adv.KIND_LABELS[kind_idx]
                fp.write(f"{qid},{adv.INTENT_TEXT_BY_KIND[kind]},{adv.ACTION_TEXT_BY_KIND[kind]},{kind}\n")
        base_test_dataset.close()
        combat_test_dataset.close()

    mine_dataset.close()
    train_dataset.close()
    val_dataset.close()
    base_val_dataset.close()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
