from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

import advanced_submit as adv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="初赛双视角集成提交脚本")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--train-per-class", type=int, default=1200)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=2)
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
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def build_raw_tail_texts(samples: list[adv.Sample], keep_lines: int = 180) -> list[str]:
    texts = []
    tar_handles = {}
    try:
        for sample in samples:
            if sample.source_type == "tar" and sample.source_path not in tar_handles:
                tar_handles[sample.source_path] = adv.tarfile.open(sample.source_path, "r")
            lines = adv.read_lines(sample, tar_handles if sample.source_type == "tar" else None)
            context_lines, _ = adv.normalize_label_block(lines)
            texts.append("\n".join(context_lines[-keep_lines:]))
    finally:
        for handle in tar_handles.values():
            handle.close()
    return texts


def make_loader(encoded_texts, labels, question_ids, pad_id, batch_size, shuffle):
    dataset = adv.TextDataset(encoded_texts, labels, pad_id, question_ids)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: adv.collate(batch, pad_id),
    )


def train_single_view(
    train_texts,
    val_texts,
    train_labels,
    val_labels,
    args,
    max_tokens: int,
    seed_offset: int,
):
    adv.set_seed(args.seed + seed_offset)
    tokenizer = adv.SimpleTokenizer.build(
        train_texts,
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size,
    )
    train_ids = [tokenizer.encode(text, max_length=max_tokens) for text in train_texts]
    val_ids = [tokenizer.encode(text, max_length=max_tokens) for text in val_texts]

    train_loader = make_loader(train_ids, train_labels, [None] * len(train_ids), tokenizer.pad_id, args.batch_size, True)
    val_loader = make_loader(val_ids, val_labels, [None] * len(val_ids), tokenizer.pad_id, args.batch_size, False)

    model = adv.TransformerClassifier(
        vocab_size=tokenizer.vocab_size,
        num_kind_labels=len(adv.KIND_LABELS),
        num_action_labels=1,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_len=max_tokens,
    ).to(args.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_state = None
    best_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            logits, _ = model(batch["input_ids"].to(args.device), batch["attention_mask"].to(args.device))
            loss = criterion(logits, batch["label"].to(args.device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

        metrics = adv.evaluate(model, val_loader, args.device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = running_loss / max(len(train_loader), 1)
        history.append(metrics)
        if metrics["class_acc"] > best_acc:
            best_acc = metrics["class_acc"]
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, tokenizer, history, best_acc


def predict_probs(model, tokenizer, texts, question_ids, max_tokens, args):
    encoded = [tokenizer.encode(text, max_length=max_tokens) for text in texts]
    loader = make_loader(encoded, None, question_ids, tokenizer.pad_id, args.batch_size, False)
    probs = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits, _ = model(batch["input_ids"].to(args.device), batch["attention_mask"].to(args.device))
            probs.append(torch.softmax(logits, dim=-1).cpu())
    return torch.cat(probs, dim=0)


def score_probs(probs: torch.Tensor, labels: list[int]) -> float:
    preds = probs.argmax(dim=-1)
    target = torch.tensor(labels, dtype=torch.long)
    return float((preds == target).float().mean().item())


def find_best_weight(structured_probs: torch.Tensor, raw_probs: torch.Tensor, labels: list[int]):
    best_weight = 0.5
    best_acc = -1.0
    for step in range(0, 21):
        weight = step / 20.0
        mixed = weight * structured_probs + (1.0 - weight) * raw_probs
        acc = score_probs(mixed, labels)
        if acc > best_acc:
            best_acc = acc
            best_weight = weight
    return best_weight, best_acc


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
    test_samples = adv.build_test_samples(args.test_dir)

    train_labels = [adv.KIND_LABELS.index(sample.kind_label) for sample in train_samples]
    val_labels = [adv.KIND_LABELS.index(sample.kind_label) for sample in val_samples]

    structured_train = adv.build_serialized_texts(train_samples)
    structured_val = adv.build_serialized_texts(val_samples)
    structured_test = adv.build_serialized_texts(test_samples)

    raw_train = build_raw_tail_texts(train_samples)
    raw_val = build_raw_tail_texts(val_samples)
    raw_test = build_raw_tail_texts(test_samples)

    structured_model, structured_tokenizer, structured_history, structured_acc = train_single_view(
        structured_train,
        structured_val,
        train_labels,
        val_labels,
        args,
        args.max_tokens_structured,
        seed_offset=0,
    )
    raw_model, raw_tokenizer, raw_history, raw_acc = train_single_view(
        raw_train,
        raw_val,
        train_labels,
        val_labels,
        args,
        args.max_tokens_raw,
        seed_offset=97,
    )

    structured_val_probs = predict_probs(
        structured_model,
        structured_tokenizer,
        structured_val,
        [None] * len(structured_val),
        args.max_tokens_structured,
        args,
    )
    raw_val_probs = predict_probs(
        raw_model,
        raw_tokenizer,
        raw_val,
        [None] * len(raw_val),
        args.max_tokens_raw,
        args,
    )

    best_weight, ensemble_acc = find_best_weight(structured_val_probs, raw_val_probs, val_labels)

    structured_test_probs = predict_probs(
        structured_model,
        structured_tokenizer,
        structured_test,
        [sample.question_id for sample in test_samples],
        args.max_tokens_structured,
        args,
    )
    raw_test_probs = predict_probs(
        raw_model,
        raw_tokenizer,
        raw_test,
        [sample.question_id for sample in test_samples],
        args.max_tokens_raw,
        args,
    )
    ensemble_test_probs = best_weight * structured_test_probs + (1.0 - best_weight) * raw_test_probs
    ensemble_pred_indices = ensemble_test_probs.argmax(dim=-1).tolist()
    question_ids = [sample.question_id for sample in test_samples]

    adv.save_submission(question_ids, ensemble_pred_indices, output_dir / "submission.xlsx")

    with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig") as fp:
        fp.write("题目序号,意图决策,动作行为,预测类别\n")
        for qid, kind_idx in zip(question_ids, ensemble_pred_indices):
            kind = adv.KIND_LABELS[kind_idx]
            fp.write(
                f"{qid},{adv.INTENT_TEXT_BY_KIND[kind]},{adv.ACTION_TEXT_BY_KIND[kind]},{kind}\n"
            )

    summary = {
        "sample_stats": stats,
        "structured_best_val_acc": structured_acc,
        "raw_best_val_acc": raw_acc,
        "ensemble_val_acc": ensemble_acc,
        "structured_history": structured_history,
        "raw_history": raw_history,
        "weights": {"structured": best_weight, "raw": 1.0 - best_weight},
        "test_count": len(question_ids),
    }
    with (output_dir / "ensemble_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
