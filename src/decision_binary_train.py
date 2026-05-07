from __future__ import annotations

import argparse
import functools
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import advanced_submit as adv
import full_centered_train as fct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe
from game_ai_baseline.model import PositionalEncoding


DECISION_LABELS = list(ime.DECISION_LABELS)
DECISION_TO_ID = {label: idx for idx, label in enumerate(DECISION_LABELS)}


class DecisionBinaryClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        max_len: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position = PositionalEncoding(d_model=d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.decision_head = nn.Linear(d_model, len(DECISION_LABELS))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.position(x)
        x = self.dropout(x)
        encoded = self.encoder(x, src_key_padding_mask=~attention_mask.bool())
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        pooled = self.dropout(pooled)
        return self.decision_head(pooled)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="binary decision training for the preliminary round")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--init-checkpoint", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--train-limit-per-class", type=int, default=0)
    parser.add_argument("--val-limit-per-class", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--tokenizer-samples", type=int, default=20000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=40000)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--sampler-power", type=float, default=0.5)
    parser.add_argument("--raw-tail-lines", type=int, default=48)
    parser.add_argument("--raw-tail-time-min", type=float, default=17.0)
    parser.add_argument("--rule-alpha-max", type=float, default=0.6)
    parser.add_argument("--rule-alpha-step", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_decision_text(
    lines: list[str],
    main_player: str | None,
    raw_tail_lines: int,
    raw_tail_time_min: float,
) -> tuple[str, str]:
    context_lines, _ = fct.normalize_label_block(lines)
    centered_text = fct.centered_serialize(lines, main_player)
    tail_lines = [
        line
        for line in context_lines
        if adv.safe_float(line.split("|")[0], 0.0) >= raw_tail_time_min
    ]
    if raw_tail_lines > 0:
        tail_lines = tail_lines[-raw_tail_lines:]
    tail_text = "\n".join(tail_lines)
    if tail_text:
        full_text = centered_text + "\n\n[raw_tail]\n" + tail_text
    else:
        full_text = centered_text
    raw_text = "\n".join(context_lines[-180:])
    return full_text, raw_text


def make_cache_dir(args: argparse.Namespace) -> Path:
    if args.cache_dir:
        return Path(args.cache_dir)
    return Path(args.output_dir) / "cache"


def cache_meta_for_split(split_name: str, args: argparse.Namespace) -> dict:
    return {
        "split": split_name,
        "seed": args.seed,
        "val_per_class": args.val_per_class,
        "train_limit_per_class": args.train_limit_per_class,
        "val_limit_per_class": args.val_limit_per_class,
        "raw_tail_lines": args.raw_tail_lines,
        "raw_tail_time_min": args.raw_tail_time_min,
        "sample_count": None,
    }


def cache_paths(cache_dir: Path, split_name: str) -> tuple[Path, Path]:
    return cache_dir / f"{split_name}.jsonl", cache_dir / f"{split_name}.meta.json"


def should_rebuild_cache(meta_path: Path, expected: dict, rebuild: bool) -> bool:
    if rebuild or not meta_path.exists():
        return True
    try:
        actual = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return True
    for key, value in expected.items():
        if actual.get(key) != value:
            return True
    return False


def build_cached_split(
    cache_file: Path,
    meta_file: Path,
    split_name: str,
    samples: list[fct.SampleRef],
    include_labels: bool,
    args: argparse.Namespace,
) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    expected = cache_meta_for_split(split_name, args)
    expected["sample_count"] = len(samples)
    if not should_rebuild_cache(meta_file, expected, args.rebuild_cache) and cache_file.exists():
        return

    store = fct.TarTextStore()
    try:
        with cache_file.open("w", encoding="utf-8") as fp:
            for sample in samples:
                lines = store.read_lines(sample)
                context_lines, label_lines = fct.normalize_label_block(lines)
                if include_labels:
                    main_player = fct.extract_main_player(lines, label_lines)
                else:
                    main_player = fct.infer_main_player(context_lines)
                text, raw_text = build_decision_text(
                    lines,
                    main_player,
                    args.raw_tail_lines,
                    args.raw_tail_time_min,
                )
                record = {
                    "sample_id": sample.sample_id,
                    "question_id": sample.question_id,
                    "text": text,
                    "raw_text": raw_text,
                }
                if include_labels:
                    record["decision_label"] = DECISION_TO_ID[ime.KIND_TO_DECISION[sample.kind_label]]
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        store.close()
    meta_file.write_text(json.dumps(expected, ensure_ascii=False, indent=2), encoding="utf-8")


def build_line_offsets(cache_file: Path) -> list[int]:
    offsets = []
    offset = 0
    with cache_file.open("rb") as fp:
        while True:
            line = fp.readline()
            if not line:
                break
            offsets.append(offset)
            offset += len(line)
    return offsets


def read_cache_record(fp, offset: int) -> dict:
    fp.seek(offset)
    return json.loads(fp.readline())


class CachedDecisionDataset(Dataset):
    def __init__(self, cache_file: Path, tokenizer, max_tokens: int, include_labels: bool) -> None:
        self.cache_file = cache_file
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.include_labels = include_labels
        self.offsets = build_line_offsets(cache_file)
        self._fp = None

    def __len__(self) -> int:
        return len(self.offsets)

    def _handle(self):
        if self._fp is None:
            self._fp = self.cache_file.open("r", encoding="utf-8")
        return self._fp

    def __getitem__(self, index: int):
        record = read_cache_record(self._handle(), self.offsets[index])
        item = {
            "input_ids": self.tokenizer.encode(record["text"], max_length=self.max_tokens),
            "question_id": record["question_id"],
            "raw_text": record["raw_text"],
        }
        if self.include_labels:
            item["decision_label"] = int(record["decision_label"])
        return item

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


class DecisionDataset(Dataset):
    def __init__(
        self,
        samples: list[fct.SampleRef],
        tokenizer,
        max_tokens: int,
        raw_tail_lines: int,
        raw_tail_time_min: float,
        include_labels: bool,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.raw_tail_lines = raw_tail_lines
        self.raw_tail_time_min = raw_tail_time_min
        self.include_labels = include_labels
        self.store = fct.TarTextStore()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        lines = self.store.read_lines(sample)
        context_lines, label_lines = fct.normalize_label_block(lines)
        if self.include_labels:
            main_player = fct.extract_main_player(lines, label_lines)
        else:
            main_player = fct.infer_main_player(context_lines)
        text, raw_text = build_decision_text(
            lines,
            main_player,
            self.raw_tail_lines,
            self.raw_tail_time_min,
        )
        item = {
            "input_ids": self.tokenizer.encode(text, max_length=self.max_tokens),
            "question_id": sample.question_id,
            "raw_text": raw_text,
        }
        if self.include_labels:
            decision_label = DECISION_TO_ID[ime.KIND_TO_DECISION[sample.kind_label]]
            item["decision_label"] = decision_label
        return item

    def close(self) -> None:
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
    if "decision_label" in batch[0]:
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


def build_balanced_sampler(labels: list[int], power: float):
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long)).float().clamp_min(1.0)
    class_weights = counts.pow(-power)
    sample_weights = class_weights[torch.tensor(labels, dtype=torch.long)]
    return WeightedRandomSampler(
        weights=sample_weights.tolist(),
        num_samples=len(labels),
        replacement=True,
    )


def make_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=num_classes).float()
    weights = 1.0 / counts.clamp_min(1.0).sqrt()
    return weights / weights.mean()


def build_tokenizer_from_cache(
    cache_file: Path,
    seed: int,
    tokenizer_samples: int,
    min_freq: int,
    max_vocab_size: int,
):
    offsets = build_line_offsets(cache_file)
    rng = random.Random(seed)
    selected_offsets = rng.sample(offsets, min(tokenizer_samples, len(offsets)))
    texts = []
    with cache_file.open("r", encoding="utf-8") as fp:
        for offset in selected_offsets:
            record = read_cache_record(fp, offset)
            texts.append(record["text"])
    return adv.SimpleTokenizer.build(texts, min_freq=min_freq, max_vocab_size=max_vocab_size)


def init_from_checkpoint(model: DecisionBinaryClassifier, tokenizer, checkpoint_path: str) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    copied = {
        "shared_embeddings": 0,
        "partial_embeddings": 0,
        "encoder_blocks": 0,
        "decision_head": False,
    }
    if "tokenizer_state" not in checkpoint or "model_state_dict" not in checkpoint or "model_config" not in checkpoint:
        return copied

    old_tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    old_model = adv.TransformerClassifier(**checkpoint["model_config"])
    old_model.load_state_dict(checkpoint["model_state_dict"])

    new_state = model.state_dict()
    old_state = old_model.state_dict()

    for key, value in old_state.items():
        if (key.startswith("encoder.") or key.startswith("position.")) and key in new_state:
            if new_state[key].shape == value.shape:
                new_state[key] = value.clone()
                copied["encoder_blocks"] += 1

    if "embedding.weight" in old_state:
        embedding = new_state["embedding.weight"]
        old_embedding = old_state["embedding.weight"]
        shared_dim = min(embedding.size(1), old_embedding.size(1))
        for token, new_id in tokenizer.token_to_id.items():
            old_id = old_tokenizer.token_to_id.get(token)
            if old_id is None or old_id >= old_embedding.size(0):
                continue
            embedding[new_id, :shared_dim] = old_embedding[old_id, :shared_dim]
            if embedding.size(1) == old_embedding.size(1):
                copied["shared_embeddings"] += 1
            else:
                copied["partial_embeddings"] += 1
        new_state["embedding.weight"] = embedding

    if "action_head.weight" in old_state and "action_head.bias" in old_state:
        if new_state["decision_head.weight"].shape == old_state["action_head.weight"].shape:
            new_state["decision_head.weight"] = old_state["action_head.weight"].clone()
            new_state["decision_head.bias"] = old_state["action_head.bias"].clone()
            copied["decision_head"] = True

    model.load_state_dict(new_state)
    return copied


def evaluate(model, dataloader, device: str):
    model.eval()
    correct = 0
    total = 0
    all_probs = []
    all_labels = []
    all_raw_texts = []
    with torch.no_grad():
        for batch in dataloader:
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            probs = torch.softmax(logits, dim=-1).cpu()
            preds = probs.argmax(dim=-1)
            labels = batch["decision_label"]
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_probs.append(probs)
            all_labels.extend(labels.tolist())
            all_raw_texts.extend(batch["raw_text"])
    return {
        "accuracy": correct / max(total, 1),
        "decision_probs": torch.cat(all_probs, dim=0),
        "decision_labels": all_labels,
        "raw_texts": all_raw_texts,
    }


def compute_metrics(decision_probs: torch.Tensor, decision_labels: list[int]) -> dict:
    preds = decision_probs.argmax(dim=-1).tolist()
    total = len(decision_labels)
    correct = sum(int(pred == label) for pred, label in zip(preds, decision_labels))
    recalls = []
    summary = {
        "accuracy": correct / max(total, 1),
    }
    for label_name, label_id in DECISION_TO_ID.items():
        tp = sum(1 for pred, label in zip(preds, decision_labels) if pred == label_id and label == label_id)
        fp = sum(1 for pred, label in zip(preds, decision_labels) if pred == label_id and label != label_id)
        fn = sum(1 for pred, label in zip(preds, decision_labels) if pred != label_id and label == label_id)
        support = sum(1 for label in decision_labels if label == label_id)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        recalls.append(recall)
        summary[f"{label_name}_precision"] = precision
        summary[f"{label_name}_recall"] = recall
        summary[f"{label_name}_support"] = support
    summary["balanced_accuracy"] = sum(recalls) / max(len(recalls), 1)
    return summary


def make_score_triplet(decision_acc: float | None, behavior_acc: float | None = None, composite_score: float | None = None) -> dict:
    return {
        "decision_acc": decision_acc,
        "behavior_acc": behavior_acc,
        "composite_score": composite_score,
    }


def print_score_triplet(tag: str, scores: dict) -> None:
    def fmt(value):
        return "N/A" if value is None else f"{value:.6f}"

    print(
        f"{tag}: "
        f"decision_acc={fmt(scores['decision_acc'])} / "
        f"behavior_acc={fmt(scores['behavior_acc'])} / "
        f"composite_score={fmt(scores['composite_score'])}"
    )


def apply_decision_rules(decision_probs: torch.Tensor, decision_rules: torch.Tensor, alpha: float) -> torch.Tensor:
    adjusted = decision_probs + alpha * decision_rules
    return adjusted / adjusted.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def search_best_rule_alpha(
    decision_probs: torch.Tensor,
    raw_texts: list[str],
    decision_labels: list[int],
    alpha_max: float,
    alpha_step: float,
) -> dict:
    _, decision_rules = rpe.build_rule_tensors(raw_texts)
    best = None
    max_steps = int(round(alpha_max / alpha_step)) if alpha_step > 0 else 0
    for step in range(max_steps + 1):
        alpha = round(step * alpha_step, 6)
        adjusted = apply_decision_rules(decision_probs, decision_rules, alpha)
        metrics = compute_metrics(adjusted, decision_labels)
        if best is None:
            best = {"alpha": alpha, "metrics": metrics}
            continue
        if metrics["accuracy"] > best["metrics"]["accuracy"]:
            best = {"alpha": alpha, "metrics": metrics}
            continue
        if metrics["accuracy"] == best["metrics"]["accuracy"] and metrics["balanced_accuracy"] > best["metrics"]["balanced_accuracy"]:
            best = {"alpha": alpha, "metrics": metrics}
    return best


def predict(model, dataloader, device: str) -> tuple[torch.Tensor, list[str], list[int | None]]:
    model.eval()
    probs = []
    raw_texts = []
    question_ids = []
    with torch.no_grad():
        for batch in dataloader:
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            probs.append(torch.softmax(logits, dim=-1).cpu())
            raw_texts.extend(batch["raw_text"])
            question_ids.extend(batch["question_id"])
    return torch.cat(probs, dim=0), raw_texts, question_ids


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = make_cache_dir(args)

    all_samples = fct.build_train_samples(args.train_tar)
    train_samples, val_samples, stats = fct.split_full_train(all_samples, args.val_per_class, args.seed)
    train_samples = fct.limit_per_class(train_samples, args.train_limit_per_class, args.seed + 11)
    val_samples = fct.limit_per_class(val_samples, args.val_limit_per_class, args.seed + 29)

    train_cache_file, train_meta_file = cache_paths(cache_dir, "train")
    val_cache_file, val_meta_file = cache_paths(cache_dir, "val")
    build_cached_split(train_cache_file, train_meta_file, "train", train_samples, True, args)
    build_cached_split(val_cache_file, val_meta_file, "val", val_samples, True, args)

    tokenizer = build_tokenizer_from_cache(
        train_cache_file,
        args.seed,
        args.tokenizer_samples,
        args.min_freq,
        args.max_vocab_size,
    )

    train_dataset = CachedDecisionDataset(
        train_cache_file,
        tokenizer,
        args.max_tokens,
        include_labels=True,
    )
    val_dataset = CachedDecisionDataset(
        val_cache_file,
        tokenizer,
        args.max_tokens,
        include_labels=True,
    )

    decision_train = [DECISION_TO_ID[ime.KIND_TO_DECISION[sample.kind_label]] for sample in train_samples]
    sampler = build_balanced_sampler(decision_train, args.sampler_power)
    train_loader = make_loader(train_dataset, args.batch_size, True, tokenizer.pad_id, args.num_workers, sampler)
    val_loader = make_loader(val_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)

    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "max_len": args.max_tokens,
    }
    model = DecisionBinaryClassifier(**model_config).to(args.device)
    init_info = None
    if args.init_checkpoint:
        init_info = init_from_checkpoint(model, tokenizer, args.init_checkpoint)

    class_weights = make_class_weights(decision_train, len(DECISION_LABELS)).to(args.device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = []
    best_state = None
    best_summary = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            logits = model(batch["input_ids"].to(args.device), batch["attention_mask"].to(args.device))
            loss = criterion(logits, batch["decision_label"].to(args.device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

        eval_result = evaluate(model, val_loader, args.device)
        base_metrics = compute_metrics(eval_result["decision_probs"], eval_result["decision_labels"])
        best_rule = search_best_rule_alpha(
            eval_result["decision_probs"],
            eval_result["raw_texts"],
            eval_result["decision_labels"],
            args.rule_alpha_max,
            args.rule_alpha_step,
        )
        base_output = make_score_triplet(base_metrics["accuracy"])
        rule_output = make_score_triplet(best_rule["metrics"]["accuracy"])
        epoch_summary = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(train_loader), 1),
            "base_metrics": base_metrics,
            "base_output": base_output,
            "best_rule_alpha": best_rule["alpha"],
            "rule_metrics": best_rule["metrics"],
            "rule_output": rule_output,
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, ensure_ascii=False))
        print_score_triplet(f"epoch_{epoch}_base", base_output)
        print_score_triplet(f"epoch_{epoch}_rule", rule_output)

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

    checkpoint = {
        "model_state_dict": best_state,
        "model_config": model_config,
        "tokenizer_state": tokenizer.state_dict(),
        "best_epoch_summary": best_summary,
        "history": history,
        "sample_stats": stats,
        "train_config": vars(args),
        "init_info": init_info,
        "decision_labels": DECISION_LABELS,
    }
    torch.save(checkpoint, output_dir / "best_model.pt")

    with (output_dir / "train_config.json").open("w", encoding="utf-8") as fp:
        json.dump(vars(args), fp, ensure_ascii=False, indent=2)

    summary = {
        "sample_stats": stats,
        "init_info": init_info,
        "cache_dir": str(cache_dir),
        "best_epoch_summary": best_summary,
        "best_output": best_summary["rule_output"],
        "history": history,
    }
    with (output_dir / "decision_binary_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    if args.test_dir:
        test_samples = fct.build_test_samples(args.test_dir)
        test_cache_file, test_meta_file = cache_paths(cache_dir, "test")
        build_cached_split(test_cache_file, test_meta_file, "test", test_samples, False, args)
        test_dataset = CachedDecisionDataset(
            test_cache_file,
            tokenizer,
            args.max_tokens,
            include_labels=False,
        )
        test_loader = make_loader(test_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
        decision_probs, raw_texts, question_ids = predict(model, test_loader, args.device)
        adjusted_probs = apply_decision_rules(
            decision_probs,
            rpe.build_rule_tensors(raw_texts)[1],
            best_summary["best_rule_alpha"],
        )
        predictions = adjusted_probs.argmax(dim=-1).tolist()
        with (output_dir / "decision_predictions.csv").open("w", encoding="utf-8-sig") as fp:
            fp.write("题目序号,预测决策,avoid_prob,combat_prob\n")
            for question_id, pred_id, probs in zip(question_ids, predictions, adjusted_probs.tolist()):
                fp.write(f"{question_id},{DECISION_LABELS[pred_id]},{probs[0]:.6f},{probs[1]:.6f}\n")
        test_dataset.close()

    train_dataset.close()
    val_dataset.close()
    print_score_triplet("best_rule_output", summary["best_output"])
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
