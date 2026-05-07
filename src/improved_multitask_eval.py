from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import advanced_submit as adv
import ensemble_submit as ens


DECISION_LABELS = ["avoid", "combat"]
KIND_TO_DECISION = {
    "Action": "combat",
    "BeingResuce": "avoid",
    "Fire": "combat",
    "Grenade": "combat",
    "Looting": "avoid",
    "SkillStart": "combat",
}
COMBAT_KIND_IDS = {
    adv.KIND_LABELS.index(kind)
    for kind, decision in KIND_TO_DECISION.items()
    if decision == "combat"
}
AVOID_KIND_IDS = {
    adv.KIND_LABELS.index(kind)
    for kind, decision in KIND_TO_DECISION.items()
    if decision == "avoid"
}


class MultiTaskTextDataset(Dataset):
    def __init__(
        self,
        encoded_texts: list[list[int]],
        behavior_labels: list[int] | None,
        decision_labels: list[int] | None,
        pad_id: int,
    ) -> None:
        self.encoded_texts = encoded_texts
        self.behavior_labels = behavior_labels
        self.decision_labels = decision_labels
        self.pad_id = pad_id

    def __len__(self) -> int:
        return len(self.encoded_texts)

    def __getitem__(self, index: int):
        item = {"input_ids": self.encoded_texts[index]}
        if self.behavior_labels is not None:
            item["behavior_label"] = self.behavior_labels[index]
            item["decision_label"] = self.decision_labels[index]
        return item


def collate_multitask(batch: list[dict], pad_id: int):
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
    }
    if "behavior_label" in batch[0]:
        result["behavior_label"] = torch.tensor([item["behavior_label"] for item in batch], dtype=torch.long)
        result["decision_label"] = torch.tensor([item["decision_label"] for item in batch], dtype=torch.long)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="初赛多任务双视角优化评估脚本")
    parser.add_argument("--train-tar", type=str, required=True)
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


def label_lists(samples: list[adv.Sample]) -> tuple[list[int], list[int]]:
    behavior_labels = [adv.KIND_LABELS.index(sample.kind_label) for sample in samples]
    decision_to_id = {label: idx for idx, label in enumerate(DECISION_LABELS)}
    decision_labels = [decision_to_id[KIND_TO_DECISION[sample.kind_label]] for sample in samples]
    return behavior_labels, decision_labels


def make_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=num_classes).float()
    weights = 1.0 / counts.clamp_min(1.0).sqrt()
    return weights / weights.mean()


def make_loader(encoded_texts, behavior_labels, decision_labels, pad_id, batch_size, shuffle):
    dataset = MultiTaskTextDataset(encoded_texts, behavior_labels, decision_labels, pad_id)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_multitask(batch, pad_id),
    )


def evaluate_multitask(model, dataloader, device):
    model.eval()
    behavior_correct = 0
    decision_correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            behavior_logits, decision_logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            behavior_preds = behavior_logits.argmax(dim=-1)
            decision_preds = decision_logits.argmax(dim=-1)
            behavior_targets = batch["behavior_label"].to(device)
            decision_targets = batch["decision_label"].to(device)
            behavior_correct += (behavior_preds == behavior_targets).sum().item()
            decision_correct += (decision_preds == decision_targets).sum().item()
            total += behavior_targets.size(0)
    behavior_acc = behavior_correct / max(total, 1)
    decision_acc = decision_correct / max(total, 1)
    composite = 0.7 * decision_acc + 0.3 * behavior_acc
    return {
        "behavior_acc": behavior_acc,
        "decision_acc": decision_acc,
        "composite_score": composite,
    }


def train_single_view(
    train_texts,
    val_texts,
    behavior_train,
    decision_train,
    behavior_val,
    decision_val,
    max_tokens,
    args,
    seed_offset,
):
    adv.set_seed(args.seed + seed_offset)
    tokenizer = adv.SimpleTokenizer.build(
        train_texts,
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size,
    )
    train_ids = [tokenizer.encode(text, max_length=max_tokens) for text in train_texts]
    val_ids = [tokenizer.encode(text, max_length=max_tokens) for text in val_texts]

    train_loader = make_loader(
        train_ids,
        behavior_train,
        decision_train,
        tokenizer.pad_id,
        args.batch_size,
        True,
    )
    val_loader = make_loader(
        val_ids,
        behavior_val,
        decision_val,
        tokenizer.pad_id,
        args.batch_size,
        False,
    )

    model = adv.TransformerClassifier(
        vocab_size=tokenizer.vocab_size,
        num_kind_labels=len(adv.KIND_LABELS),
        num_action_labels=len(DECISION_LABELS),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_len=max_tokens,
    ).to(args.device)

    behavior_weights = make_class_weights(behavior_train, len(adv.KIND_LABELS)).to(args.device)
    decision_weights = make_class_weights(decision_train, len(DECISION_LABELS)).to(args.device)
    behavior_criterion = nn.CrossEntropyLoss(weight=behavior_weights, label_smoothing=0.03)
    decision_criterion = nn.CrossEntropyLoss(weight=decision_weights, label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_metrics = None
    history = []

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

        metrics = evaluate_multitask(model, val_loader, args.device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = running_loss / max(len(train_loader), 1)
        history.append(metrics)
        if best_metrics is None or metrics["composite_score"] > best_metrics["composite_score"]:
            best_metrics = dict(metrics)
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, tokenizer, history, best_metrics


def predict_probs(model, tokenizer, texts, max_tokens, args):
    encoded = [tokenizer.encode(text, max_length=max_tokens) for text in texts]
    loader = make_loader(encoded, None, None, tokenizer.pad_id, args.batch_size, False)
    behavior_probs = []
    decision_probs = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            behavior_logits, decision_logits = model(
                batch["input_ids"].to(args.device),
                batch["attention_mask"].to(args.device),
            )
            behavior_probs.append(torch.softmax(behavior_logits, dim=-1).cpu())
            decision_probs.append(torch.softmax(decision_logits, dim=-1).cpu())
    return torch.cat(behavior_probs, dim=0), torch.cat(decision_probs, dim=0)


def gated_behavior_probs(behavior_probs: torch.Tensor, decision_probs: torch.Tensor) -> torch.Tensor:
    adjusted = behavior_probs.clone()
    decision_pred = decision_probs.argmax(dim=-1)
    for idx in range(adjusted.size(0)):
        if int(decision_pred[idx]) == DECISION_LABELS.index("combat"):
            mask_ids = AVOID_KIND_IDS
        else:
            mask_ids = COMBAT_KIND_IDS
        for kind_id in mask_ids:
            adjusted[idx, kind_id] *= 0.15
    adjusted = adjusted / adjusted.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return adjusted


def score_metrics(
    behavior_probs: torch.Tensor,
    decision_probs: torch.Tensor,
    behavior_labels: list[int],
    decision_labels: list[int],
) -> dict:
    adjusted_behavior = gated_behavior_probs(behavior_probs, decision_probs)
    behavior_preds = adjusted_behavior.argmax(dim=-1)
    decision_preds = decision_probs.argmax(dim=-1)
    behavior_targets = torch.tensor(behavior_labels, dtype=torch.long)
    decision_targets = torch.tensor(decision_labels, dtype=torch.long)
    behavior_acc = float((behavior_preds == behavior_targets).float().mean().item())
    decision_acc = float((decision_preds == decision_targets).float().mean().item())
    return {
        "behavior_acc": behavior_acc,
        "decision_acc": decision_acc,
        "composite_score": 0.7 * decision_acc + 0.3 * behavior_acc,
    }


def search_best_weight(
    s_behavior: torch.Tensor,
    s_decision: torch.Tensor,
    r_behavior: torch.Tensor,
    r_decision: torch.Tensor,
    behavior_labels: list[int],
    decision_labels: list[int],
):
    best_weight = 0.5
    best_metrics = None
    for step in range(0, 21):
        weight = step / 20.0
        behavior_probs = weight * s_behavior + (1.0 - weight) * r_behavior
        decision_probs = weight * s_decision + (1.0 - weight) * r_decision
        metrics = score_metrics(behavior_probs, decision_probs, behavior_labels, decision_labels)
        if best_metrics is None or metrics["composite_score"] > best_metrics["composite_score"]:
            best_weight = weight
            best_metrics = metrics
    return best_weight, best_metrics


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

    behavior_train, decision_train = label_lists(train_samples)
    behavior_val, decision_val = label_lists(val_samples)

    structured_train = adv.build_serialized_texts(train_samples)
    structured_val = adv.build_serialized_texts(val_samples)
    raw_train = ens.build_raw_tail_texts(train_samples)
    raw_val = ens.build_raw_tail_texts(val_samples)

    structured_model, structured_tokenizer, structured_history, structured_metrics = train_single_view(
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
    raw_model, raw_tokenizer, raw_history, raw_metrics = train_single_view(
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

    s_behavior, s_decision = predict_probs(
        structured_model,
        structured_tokenizer,
        structured_val,
        args.max_tokens_structured,
        args,
    )
    r_behavior, r_decision = predict_probs(
        raw_model,
        raw_tokenizer,
        raw_val,
        args.max_tokens_raw,
        args,
    )
    best_weight, ensemble_metrics = search_best_weight(
        s_behavior,
        s_decision,
        r_behavior,
        r_decision,
        behavior_val,
        decision_val,
    )

    summary = {
        "sample_stats": stats,
        "structured_metrics": structured_metrics,
        "raw_metrics": raw_metrics,
        "ensemble_metrics": ensemble_metrics,
        "weights": {"structured": best_weight, "raw": 1.0 - best_weight},
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
        "structured_history": structured_history,
        "raw_history": raw_history,
    }

    with (output_dir / "improved_eval_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
