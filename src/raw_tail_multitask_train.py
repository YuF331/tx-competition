from __future__ import annotations

import argparse
import functools
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import advanced_submit as adv
import full_centered_train as fct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


class RawTailDataset(Dataset):
    def __init__(self, samples, tokenizer, max_tokens: int, include_labels: bool, keep_lines: int = 180) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.include_labels = include_labels
        self.keep_lines = keep_lines
        self.store = fct.TarTextStore()
        self.decision_to_id = {label: idx for idx, label in enumerate(ime.DECISION_LABELS)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        lines = self.store.read_lines(sample)
        context_lines, _ = fct.normalize_label_block(lines)
        text = "\n".join(context_lines[-self.keep_lines :])
        item = {
            "input_ids": self.tokenizer.encode(text, max_length=self.max_tokens),
            "question_id": sample.question_id,
            "raw_text": text,
        }
        if self.include_labels:
            behavior_label = adv.KIND_LABELS.index(sample.kind_label)
            decision_label = self.decision_to_id[ime.KIND_TO_DECISION[sample.kind_label]]
            item["behavior_label"] = behavior_label
            item["decision_label"] = decision_label
        return item

    def close(self):
        self.store.close()


def collate(batch: list[dict], pad_id: int):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    attention_mask = []
    for item in batch:
        ids = item["input_ids"]
        pad = [pad_id] * (max_len - len(ids))
        input_ids.append(ids + pad)
        attention_mask.append([1] * len(ids) + [0] * len(pad))
    result = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.bool),
        "question_id": [item["question_id"] for item in batch],
        "raw_text": [item["raw_text"] for item in batch],
    }
    if "behavior_label" in batch[0]:
        result["behavior_label"] = torch.tensor([item["behavior_label"] for item in batch], dtype=torch.long)
        result["decision_label"] = torch.tensor([item["decision_label"] for item in batch], dtype=torch.long)
    return result


def make_loader(dataset, batch_size: int, shuffle: bool, pad_id: int, num_workers: int, sampler=None):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        collate_fn=functools.partial(collate, pad_id=pad_id),
    )


def build_tokenizer(samples, keep_lines: int, seed: int, tokenizer_samples: int, min_freq: int, max_vocab_size: int):
    rng = random.Random(seed)
    selected = rng.sample(samples, min(tokenizer_samples, len(samples)))
    store = fct.TarTextStore()
    texts = []
    try:
        for sample in selected:
            lines = store.read_lines(sample)
            context_lines, _ = fct.normalize_label_block(lines)
            texts.append("\n".join(context_lines[-keep_lines:]))
    finally:
        store.close()
    return adv.SimpleTokenizer.build(texts, min_freq=min_freq, max_vocab_size=max_vocab_size)


def build_balanced_sampler(labels: list[int], power: float):
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long)).float().clamp_min(1.0)
    class_weights = counts.pow(-power)
    sample_weights = class_weights[torch.tensor(labels, dtype=torch.long)]
    return WeightedRandomSampler(sample_weights.tolist(), num_samples=len(labels), replacement=True)


def evaluate(model, dataloader, device: str):
    model.eval()
    behavior_correct = 0
    decision_correct = 0
    total = 0
    all_behavior_probs = []
    all_decision_probs = []
    all_behavior_labels = []
    all_decision_labels = []
    all_raw_texts = []
    with torch.no_grad():
        for batch in dataloader:
            behavior_logits, decision_logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            behavior_probs = torch.softmax(behavior_logits, dim=-1).cpu()
            decision_probs = torch.softmax(decision_logits, dim=-1).cpu()
            behavior_preds = behavior_probs.argmax(dim=-1)
            decision_preds = decision_probs.argmax(dim=-1)
            behavior_targets = batch["behavior_label"]
            decision_targets = batch["decision_label"]
            behavior_correct += (behavior_preds == behavior_targets).sum().item()
            decision_correct += (decision_preds == decision_targets).sum().item()
            total += behavior_targets.size(0)
            all_behavior_probs.append(behavior_probs)
            all_decision_probs.append(decision_probs)
            all_behavior_labels.extend(behavior_targets.tolist())
            all_decision_labels.extend(decision_targets.tolist())
            all_raw_texts.extend(batch["raw_text"])
    return {
        "behavior_acc": behavior_correct / max(total, 1),
        "decision_acc": decision_correct / max(total, 1),
        "composite_score": 0.7 * decision_correct / max(total, 1) + 0.3 * behavior_correct / max(total, 1),
        "behavior_probs": torch.cat(all_behavior_probs, dim=0),
        "decision_probs": torch.cat(all_decision_probs, dim=0),
        "behavior_labels": all_behavior_labels,
        "decision_labels": all_decision_labels,
        "raw_texts": all_raw_texts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="full raw-tail multitask training")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--keep-lines", type=int, default=180)
    parser.add_argument("--tokenizer-samples", type=int, default=20000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=40000)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--decision-loss-weight", type=float, default=0.7)
    parser.add_argument("--behavior-loss-weight", type=float, default=0.6)
    parser.add_argument("--sampler-power", type=float, default=0.8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fct.set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_samples = fct.build_train_samples(args.train_tar)
    train_samples, val_samples, stats = fct.split_full_train(all_samples, args.val_per_class, args.seed)
    tokenizer = build_tokenizer(
        train_samples,
        args.keep_lines,
        args.seed,
        args.tokenizer_samples,
        args.min_freq,
        args.max_vocab_size,
    )

    train_dataset = RawTailDataset(train_samples, tokenizer, args.max_tokens, include_labels=True, keep_lines=args.keep_lines)
    val_dataset = RawTailDataset(val_samples, tokenizer, args.max_tokens, include_labels=True, keep_lines=args.keep_lines)
    behavior_train = [adv.KIND_LABELS.index(sample.kind_label) for sample in train_samples]
    decision_train = [ime.DECISION_LABELS.index(ime.KIND_TO_DECISION[sample.kind_label]) for sample in train_samples]
    sampler = build_balanced_sampler(behavior_train, args.sampler_power)
    train_loader = make_loader(train_dataset, args.batch_size, True, tokenizer.pad_id, args.num_workers, sampler)
    val_loader = make_loader(val_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)

    model = adv.TransformerClassifier(
        vocab_size=tokenizer.vocab_size,
        num_kind_labels=len(adv.KIND_LABELS),
        num_action_labels=len(ime.DECISION_LABELS),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_len=args.max_tokens,
    ).to(args.device)
    behavior_weights = ime.make_class_weights(behavior_train, len(adv.KIND_LABELS)).to(args.device)
    decision_weights = ime.make_class_weights(decision_train, len(ime.DECISION_LABELS)).to(args.device)
    behavior_criterion = nn.CrossEntropyLoss(weight=behavior_weights, label_smoothing=0.03)
    decision_criterion = nn.CrossEntropyLoss(weight=decision_weights, label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = []
    best_state = None
    best_summary = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            behavior_logits, decision_logits = model(
                batch["input_ids"].to(args.device),
                batch["attention_mask"].to(args.device),
            )
            behavior_loss = behavior_criterion(behavior_logits, batch["behavior_label"].to(args.device))
            decision_loss = decision_criterion(decision_logits, batch["decision_label"].to(args.device))
            loss = args.behavior_loss_weight * behavior_loss + args.decision_loss_weight * decision_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

        metrics = evaluate(model, val_loader, args.device)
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
            "train_loss": running_loss / max(len(train_loader), 1),
            "base_behavior_acc": metrics["behavior_acc"],
            "base_decision_acc": metrics["decision_acc"],
            "base_composite_score": metrics["composite_score"],
            "rule_metrics": best_rule["metrics"],
            "rule_behavior_alpha": best_rule["behavior_alpha"],
            "rule_decision_alpha": best_rule["decision_alpha"],
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, ensure_ascii=False))
        if best_summary is None or best_rule["metrics"]["composite_score"] > best_summary["rule_metrics"]["composite_score"]:
            best_summary = epoch_summary
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    checkpoint = {
        "arch": "raw_tail_multitask_v1",
        "model_state_dict": best_state,
        "tokenizer_state": tokenizer.state_dict(),
        "model_config": {
            "vocab_size": tokenizer.vocab_size,
            "num_kind_labels": len(adv.KIND_LABELS),
            "num_action_labels": len(ime.DECISION_LABELS),
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "max_len": args.max_tokens,
        },
        "rule_config": {
            "behavior_alpha": best_summary["rule_behavior_alpha"],
            "decision_alpha": best_summary["rule_decision_alpha"],
        },
        "best_epoch_summary": best_summary,
    }
    torch.save(checkpoint, output_dir / "best_model.pt")
    with (output_dir / "raw_tail_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(
            {
                "sample_stats": stats,
                "history": history,
                "best_epoch_summary": best_summary,
                "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
            },
            fp,
            ensure_ascii=False,
            indent=2,
        )

    if args.test_dir:
        test_samples = fct.build_test_samples(args.test_dir)
        test_dataset = RawTailDataset(test_samples, tokenizer, args.max_tokens, include_labels=False, keep_lines=args.keep_lines)
        test_loader = make_loader(test_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
        all_behavior_probs = []
        all_decision_probs = []
        all_raw_texts = []
        question_ids = []
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                behavior_logits, decision_logits = model(
                    batch["input_ids"].to(args.device),
                    batch["attention_mask"].to(args.device),
                )
                all_behavior_probs.append(torch.softmax(behavior_logits, dim=-1).cpu())
                all_decision_probs.append(torch.softmax(decision_logits, dim=-1).cpu())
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

    train_dataset.close()
    val_dataset.close()


if __name__ == "__main__":
    main()
