from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

from game_ai_baseline import (
    GameLogDataset,
    KIND_LABELS,
    SimpleTokenizer,
    TransformerClassifier,
    build_test_samples,
    build_train_samples_from_tar,
    build_vocab_texts,
    create_dataloader,
    populate_action_labels,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="抽样评估基础版 Transformer")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--train-per-class", type=int, default=500)
    parser.add_argument("--val-per-class", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-lines", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=30000)
    parser.add_argument("--vocab-samples", type=int, default=3000)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_sample(samples, train_per_class: int, val_per_class: int, seed: int):
    buckets = defaultdict(list)
    for sample in samples:
        buckets[sample.kind_label].append(sample)

    train_samples = []
    val_samples = []
    stats = {}
    rng = random.Random(seed)

    for kind in KIND_LABELS:
        bucket = list(buckets[kind])
        rng.shuffle(bucket)
        val_count = min(val_per_class, len(bucket))
        train_count = min(train_per_class, max(0, len(bucket) - val_count))
        val_samples.extend(bucket[:val_count])
        train_samples.extend(bucket[val_count : val_count + train_count])
        stats[kind] = {
            "available": len(bucket),
            "train": train_count,
            "val": val_count,
        }

    return train_samples, val_samples, stats


def evaluate(model, dataloader, device):
    model.eval()
    criterion_kind = nn.CrossEntropyLoss()
    criterion_action = nn.CrossEntropyLoss(ignore_index=-100)

    total_loss = 0.0
    kind_correct = 0
    kind_total = 0
    action_correct = 0
    action_total = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            kind_targets = batch["kind_id"].to(device)
            action_targets = batch["action_id"].to(device)

            kind_logits, action_logits = model(input_ids, attention_mask)
            kind_loss = criterion_kind(kind_logits, kind_targets)
            valid_action = action_targets != -100
            if valid_action.any():
                action_loss = criterion_action(action_logits[valid_action], action_targets[valid_action])
            else:
                action_loss = torch.tensor(0.0, device=device)
            total_loss += (kind_loss + action_loss).item()

            kind_preds = kind_logits.argmax(dim=-1)
            kind_correct += (kind_preds == kind_targets).sum().item()
            kind_total += kind_targets.size(0)

            if valid_action.any():
                action_preds = action_logits.argmax(dim=-1)
                action_correct += (action_preds[valid_action] == action_targets[valid_action]).sum().item()
                action_total += valid_action.sum().item()

    kind_acc = kind_correct / max(kind_total, 1)
    action_acc = action_correct / max(action_total, 1)
    return {
        "loss": total_loss / max(len(dataloader), 1),
        "kind_acc": kind_acc,
        "action_acc": action_acc,
        "composite_score": (kind_acc + action_acc) / 2.0,
    }


def run_test_inference(model, dataloader, device):
    model.eval()
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            model(input_ids, attention_mask)
            total += len(batch["sample_id"])
    return total


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_samples = build_train_samples_from_tar(args.train_tar)
    populate_action_labels(all_samples)
    train_samples, val_samples, sample_stats = stratified_sample(
        all_samples,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        seed=args.seed,
    )

    tokenizer = SimpleTokenizer.build(
        build_vocab_texts(
            train_samples,
            max_lines=args.max_lines,
            limit=args.vocab_samples,
            seed=args.seed,
        ),
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size,
    )

    action_labels = sorted(
        {sample.action_label or "<NONE>" for sample in all_samples if sample.kind_label == "Action"} | {"<NONE>"}
    )
    kind_to_id = {label: idx for idx, label in enumerate(KIND_LABELS)}
    action_to_id = {label: idx for idx, label in enumerate(action_labels)}

    train_dataset = GameLogDataset(
        train_samples,
        tokenizer=tokenizer,
        kind_to_id=kind_to_id,
        action_to_id=action_to_id,
        max_lines=args.max_lines,
        max_tokens=args.max_tokens,
        include_targets=True,
    )
    val_dataset = GameLogDataset(
        val_samples,
        tokenizer=tokenizer,
        kind_to_id=kind_to_id,
        action_to_id=action_to_id,
        max_lines=args.max_lines,
        max_tokens=args.max_tokens,
        include_targets=True,
    )
    test_dataset = GameLogDataset(
        build_test_samples(args.test_dir),
        tokenizer=tokenizer,
        kind_to_id=kind_to_id,
        action_to_id=action_to_id,
        max_lines=args.max_lines,
        max_tokens=args.max_tokens,
        include_targets=False,
    )

    train_loader = create_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = create_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = create_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = TransformerClassifier(
        vocab_size=tokenizer.vocab_size,
        num_kind_labels=len(KIND_LABELS),
        num_action_labels=len(action_labels),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_len=args.max_tokens,
    ).to(args.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion_kind = nn.CrossEntropyLoss()
    criterion_action = nn.CrossEntropyLoss(ignore_index=-100)

    history = []
    best_metrics = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            kind_targets = batch["kind_id"].to(args.device)
            action_targets = batch["action_id"].to(args.device)

            kind_logits, action_logits = model(input_ids, attention_mask)
            kind_loss = criterion_kind(kind_logits, kind_targets)
            valid_action = action_targets != -100
            if valid_action.any():
                action_loss = criterion_action(action_logits[valid_action], action_targets[valid_action])
            else:
                action_loss = torch.tensor(0.0, device=args.device)
            loss = kind_loss + action_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()

        metrics = evaluate(model, val_loader, args.device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = running_loss / max(len(train_loader), 1)
        history.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False))

        if best_metrics is None or metrics["composite_score"] > best_metrics["composite_score"]:
            best_metrics = dict(metrics)

    test_inference_count = run_test_inference(model, test_loader, args.device)

    result = {
        "sample_stats": sample_stats,
        "history": history,
        "best_metrics": best_metrics,
        "test_inference_count": test_inference_count,
        "composite_formula": "(decision_accuracy + action_accuracy) / 2",
    }
    with (output_dir / "evaluation_result.json").open("w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
