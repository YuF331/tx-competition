from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn

from game_ai_baseline import (
    GameLogDataset,
    KIND_LABELS,
    SimpleTokenizer,
    TransformerClassifier,
    build_train_samples_from_dir,
    build_train_samples_from_tar,
    build_vocab_texts,
    create_dataloader,
    populate_action_labels,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="游戏日志基础版 Transformer 训练脚本")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--train-tar", type=str, help="初赛训练数据.tar 路径")
    source_group.add_argument("--train-dir", type=str, help="已解压训练目录")
    parser.add_argument("--output-dir", type=str, required=True, help="模型输出目录")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-lines", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=50000)
    parser.add_argument("--vocab-samples", type=int, default=8000)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_samples(samples, val_ratio: float, seed: int):
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    val_size = int(len(shuffled) * val_ratio)
    if val_size == 0:
        return shuffled, []
    return shuffled[val_size:], shuffled[:val_size]


def evaluate(model, dataloader, device):
    model.eval()
    kind_correct = 0
    kind_total = 0
    action_correct = 0
    action_total = 0
    total_loss = 0.0

    criterion_kind = nn.CrossEntropyLoss()
    criterion_action = nn.CrossEntropyLoss(ignore_index=-100)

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

    return {
        "loss": total_loss / max(len(dataloader), 1),
        "kind_acc": kind_correct / max(kind_total, 1),
        "action_acc": action_correct / max(action_total, 1),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.train_tar:
        samples = build_train_samples_from_tar(args.train_tar)
    else:
        samples = build_train_samples_from_dir(args.train_dir)

    if not samples:
        raise ValueError("没有找到任何训练样本，请检查训练路径是否正确。")

    action_labels = populate_action_labels(samples)
    train_samples, val_samples = split_samples(samples, val_ratio=args.val_ratio, seed=args.seed)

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
    train_loader = create_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    val_loader = None
    if val_samples:
        val_dataset = GameLogDataset(
            val_samples,
            tokenizer=tokenizer,
            kind_to_id=kind_to_id,
            action_to_id=action_to_id,
            max_lines=args.max_lines,
            max_tokens=args.max_tokens,
            include_targets=True,
        )
        val_loader = create_dataloader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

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

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    criterion_kind = nn.CrossEntropyLoss()
    criterion_action = nn.CrossEntropyLoss(ignore_index=-100)

    best_score = -1.0
    history = []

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

        metrics = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(train_loader), 1),
        }

        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, args.device)
            metrics.update(
                {
                    "val_loss": val_metrics["loss"],
                    "val_kind_acc": val_metrics["kind_acc"],
                    "val_action_acc": val_metrics["action_acc"],
                }
            )
            score = val_metrics["kind_acc"] + val_metrics["action_acc"]
        else:
            score = -metrics["train_loss"]

        history.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False))

        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "tokenizer": tokenizer.state_dict(),
                    "kind_labels": KIND_LABELS,
                    "action_labels": action_labels,
                    "config": {
                        "d_model": args.d_model,
                        "nhead": args.nhead,
                        "num_layers": args.num_layers,
                        "dim_feedforward": args.dim_feedforward,
                        "dropout": args.dropout,
                        "max_tokens": args.max_tokens,
                        "max_lines": args.max_lines,
                    },
                },
                output_dir / "best_model.pt",
            )

    with (output_dir / "train_history.json").open("w", encoding="utf-8") as fp:
        json.dump(history, fp, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
