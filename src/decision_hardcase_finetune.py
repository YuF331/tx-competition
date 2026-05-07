from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import WeightedRandomSampler

import decision_binary_train as dbt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="hard-case finetuning for cached decision-binary model")
    parser.add_argument("--train-cache", type=str, required=True)
    parser.add_argument("--val-cache", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--hard-boost", type=float, default=3.0)
    parser.add_argument("--error-boost", type=float, default=2.0)
    parser.add_argument("--hard-power", type=float, default=2.0)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    tokenizer = dbt.adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    model = dbt.DecisionBinaryClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.train()
    return checkpoint, tokenizer, model


def maybe_freeze_encoder(model: dbt.DecisionBinaryClassifier) -> None:
    for name, param in model.named_parameters():
        if name.startswith("decision_head."):
            param.requires_grad = True
        else:
            param.requires_grad = False


def collect_train_weights(
    model: dbt.DecisionBinaryClassifier,
    loader,
    device: str,
    hard_boost: float,
    error_boost: float,
    hard_power: float,
) -> list[float]:
    model.eval()
    weights: list[float] = []
    labels: list[int] = []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            probs = torch.softmax(logits, dim=-1).cpu()
            batch_labels = batch["decision_label"].tolist()
            preds = probs.argmax(dim=-1).tolist()
            for prob_row, label, pred in zip(probs.tolist(), batch_labels, preds):
                true_prob = float(prob_row[label])
                hard_score = (1.0 - true_prob) ** hard_power
                weight = 1.0 + hard_boost * hard_score
                if pred != label:
                    weight *= 1.0 + error_boost
                weights.append(weight)
                labels.append(label)
    class_weights = dbt.make_class_weights(labels, len(dbt.DECISION_LABELS)).tolist()
    final_weights = []
    for label, weight in zip(labels, weights):
        final_weights.append(weight * class_weights[label])
    model.train()
    return final_weights


def train_one_epoch(model, loader, optimizer, criterion, device: str) -> float:
    model.train()
    running_loss = 0.0
    for batch in loader:
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        loss = criterion(logits, batch["decision_label"].to(device))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += loss.item()
    return running_loss / max(len(loader), 1)


def evaluate_with_rules(model, loader, device: str) -> tuple[dict, dict, float]:
    eval_result = dbt.evaluate(model, loader, device)
    base_metrics = dbt.compute_metrics(eval_result["decision_probs"], eval_result["decision_labels"])
    best_rule = dbt.search_best_rule_alpha(
        eval_result["decision_probs"],
        eval_result["raw_texts"],
        eval_result["decision_labels"],
        alpha_max=0.6,
        alpha_step=0.05,
    )
    return base_metrics, best_rule["metrics"], best_rule["alpha"]


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint, tokenizer, model = load_model(args.checkpoint, args.device)
    if args.freeze_encoder:
        maybe_freeze_encoder(model)

    train_dataset = dbt.CachedDecisionDataset(Path(args.train_cache), tokenizer, checkpoint["model_config"]["max_len"], include_labels=True)
    val_dataset = dbt.CachedDecisionDataset(Path(args.val_cache), tokenizer, checkpoint["model_config"]["max_len"], include_labels=True)

    pre_loader = dbt.make_loader(train_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
    train_weights = collect_train_weights(
        model,
        pre_loader,
        args.device,
        args.hard_boost,
        args.error_boost,
        args.hard_power,
    )
    sampler = WeightedRandomSampler(train_weights, num_samples=len(train_weights), replacement=True)
    train_loader = dbt.make_loader(train_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers, sampler=sampler)
    val_loader = dbt.make_loader(val_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)

    train_labels = []
    with Path(args.train_cache).open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            train_labels.append(int(json.loads(line)["decision_label"]))
    class_weights = dbt.make_class_weights(train_labels, len(dbt.DECISION_LABELS)).to(args.device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    history = []
    best_state = None
    best_summary = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, args.device)
        base_metrics, rule_metrics, rule_alpha = evaluate_with_rules(model, val_loader, args.device)
        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_loss,
            "base_output": dbt.make_score_triplet(base_metrics["accuracy"]),
            "rule_output": dbt.make_score_triplet(rule_metrics["accuracy"]),
            "base_metrics": base_metrics,
            "best_rule_alpha": rule_alpha,
            "rule_metrics": rule_metrics,
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, ensure_ascii=False))
        dbt.print_score_triplet(f"epoch_{epoch}_base", epoch_summary["base_output"])
        dbt.print_score_triplet(f"epoch_{epoch}_rule", epoch_summary["rule_output"])

        if best_summary is None:
            best_summary = epoch_summary
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}
            continue
        if epoch_summary["rule_metrics"]["accuracy"] > best_summary["rule_metrics"]["accuracy"]:
            best_summary = epoch_summary
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}
            continue
        if (
            epoch_summary["rule_metrics"]["accuracy"] == best_summary["rule_metrics"]["accuracy"]
            and epoch_summary["rule_metrics"]["balanced_accuracy"] > best_summary["rule_metrics"]["balanced_accuracy"]
        ):
            best_summary = epoch_summary
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(
        {
            "model_state_dict": best_state,
            "model_config": checkpoint["model_config"],
            "tokenizer_state": checkpoint["tokenizer_state"],
            "best_epoch_summary": best_summary,
            "history": history,
            "finetune_config": vars(args),
        },
        output_dir / "best_model.pt",
    )

    summary = {
        "source_checkpoint": args.checkpoint,
        "train_cache": args.train_cache,
        "val_cache": args.val_cache,
        "best_epoch_summary": best_summary,
        "history": history,
    }
    with (output_dir / "decision_hardcase_finetune_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    dbt.print_score_triplet("best_rule_output", best_summary["rule_output"])
    print(json.dumps(summary, ensure_ascii=False))

    train_dataset.close()
    val_dataset.close()


if __name__ == "__main__":
    main()
