from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import advanced_submit as adv
import full_centered_train as fct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe
from game_ai_baseline.model import PositionalEncoding


AVOID_KINDS = [kind for kind in adv.KIND_LABELS if ime.KIND_TO_DECISION[kind] == "avoid"]
COMBAT_KINDS = [kind for kind in adv.KIND_LABELS if ime.KIND_TO_DECISION[kind] == "combat"]
AVOID_KIND_IDS = [adv.KIND_LABELS.index(kind) for kind in AVOID_KINDS]
COMBAT_KIND_IDS = [adv.KIND_LABELS.index(kind) for kind in COMBAT_KINDS]
AVOID_LOCAL_ID = {kind_id: idx for idx, kind_id in enumerate(AVOID_KIND_IDS)}
COMBAT_LOCAL_ID = {kind_id: idx for idx, kind_id in enumerate(COMBAT_KIND_IDS)}


def log_event(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


class HierarchicalClassifier(nn.Module):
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
        self.decision_head = nn.Linear(d_model, len(ime.DECISION_LABELS))
        self.avoid_head = nn.Linear(d_model, len(AVOID_KINDS))
        self.combat_head = nn.Linear(d_model, len(COMBAT_KINDS))

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.position(x)
        x = self.dropout(x)
        encoded = self.encoder(x, src_key_padding_mask=~attention_mask.bool())
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.dropout(pooled)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = self.encode(input_ids, attention_mask)
        return self.decision_head(pooled), self.avoid_head(pooled), self.combat_head(pooled)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="hierarchical full-centered training")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--resume-checkpoint", type=str, default=None)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--train-limit-per-class", type=int, default=0)
    parser.add_argument("--val-limit-per-class", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--tokenizer-samples", type=int, default=20000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=40000)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--decision-loss-weight", type=float, default=0.7)
    parser.add_argument("--subclass-loss-weight", type=float, default=0.7)
    parser.add_argument("--kind-loss-weight", type=float, default=0.6)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--sampler-power", type=float, default=0.8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def build_tokenizer(args: argparse.Namespace, train_samples):
    log_event(f"build_tokenizer start samples={len(train_samples)}")
    sample_text_source = fct.random.Random(args.seed).sample(
        train_samples,
        min(args.tokenizer_samples, len(train_samples)),
    )
    sample_store = fct.TarTextStore()
    vocab_texts = []
    started_at = time.perf_counter()
    try:
        total = len(sample_text_source)
        for idx, sample in enumerate(sample_text_source, start=1):
            lines = sample_store.read_lines(sample)
            _, label_lines = fct.normalize_label_block(lines)
            main_player = fct.extract_main_player(lines, label_lines)
            vocab_texts.append(fct.centered_serialize(lines, main_player))
            if idx % 2000 == 0 or idx == total:
                elapsed = time.perf_counter() - started_at
                log_event(f"build_tokenizer progress {idx}/{total} elapsed={elapsed:.1f}s")
    finally:
        sample_store.close()
    tokenizer = adv.SimpleTokenizer.build(
        vocab_texts,
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size,
    )
    elapsed = time.perf_counter() - started_at
    log_event(f"build_tokenizer done vocab_size={tokenizer.vocab_size} elapsed={elapsed:.1f}s")
    return tokenizer


def build_kind_probs(
    decision_logits: torch.Tensor,
    avoid_logits: torch.Tensor,
    combat_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    decision_probs = torch.softmax(decision_logits, dim=-1)
    avoid_probs = torch.softmax(avoid_logits, dim=-1)
    combat_probs = torch.softmax(combat_logits, dim=-1)
    kind_probs = torch.zeros(
        decision_probs.size(0),
        len(adv.KIND_LABELS),
        device=decision_probs.device,
        dtype=decision_probs.dtype,
    )
    avoid_decision_id = ime.DECISION_LABELS.index("avoid")
    combat_decision_id = ime.DECISION_LABELS.index("combat")
    for local_idx, kind_id in enumerate(AVOID_KIND_IDS):
        kind_probs[:, kind_id] = decision_probs[:, avoid_decision_id] * avoid_probs[:, local_idx]
    for local_idx, kind_id in enumerate(COMBAT_KIND_IDS):
        kind_probs[:, kind_id] = decision_probs[:, combat_decision_id] * combat_probs[:, local_idx]
    return kind_probs, decision_probs


def init_from_checkpoint(model: HierarchicalClassifier, checkpoint_path: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    old_state = checkpoint["model_state_dict"]
    new_state = model.state_dict()
    copied = {}
    for key, value in old_state.items():
        if key.startswith("kind_head.") or key.startswith("action_head."):
            continue
        if key in new_state and new_state[key].shape == value.shape:
            copied[key] = value
    new_state.update(copied)
    if "action_head.weight" in old_state and "action_head.bias" in old_state:
        new_state["decision_head.weight"] = old_state["action_head.weight"].clone()
        new_state["decision_head.bias"] = old_state["action_head.bias"].clone()
    if "kind_head.weight" in old_state and "kind_head.bias" in old_state:
        kind_weight = old_state["kind_head.weight"]
        kind_bias = old_state["kind_head.bias"]
        new_state["avoid_head.weight"] = torch.stack([kind_weight[idx] for idx in AVOID_KIND_IDS], dim=0)
        new_state["avoid_head.bias"] = torch.stack([kind_bias[idx] for idx in AVOID_KIND_IDS], dim=0)
        new_state["combat_head.weight"] = torch.stack([kind_weight[idx] for idx in COMBAT_KIND_IDS], dim=0)
        new_state["combat_head.bias"] = torch.stack([kind_bias[idx] for idx in COMBAT_KIND_IDS], dim=0)
    model.load_state_dict(new_state)


def masked_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if int(mask.sum().item()) == 0:
        return logits.new_tensor(0.0)
    return F.cross_entropy(logits[mask], targets[mask], weight=weight)


def make_local_targets(behavior_labels: torch.Tensor):
    avoid_targets = torch.full_like(behavior_labels, fill_value=-1)
    combat_targets = torch.full_like(behavior_labels, fill_value=-1)
    avoid_mask = torch.zeros_like(behavior_labels, dtype=torch.bool)
    combat_mask = torch.zeros_like(behavior_labels, dtype=torch.bool)
    for kind_id, local_id in AVOID_LOCAL_ID.items():
        mask = behavior_labels == kind_id
        avoid_targets[mask] = local_id
        avoid_mask |= mask
    for kind_id, local_id in COMBAT_LOCAL_ID.items():
        mask = behavior_labels == kind_id
        combat_targets[mask] = local_id
        combat_mask |= mask
    return avoid_targets, combat_targets, avoid_mask, combat_mask


def evaluate(model, dataloader, device):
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
            decision_logits, avoid_logits, combat_logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            behavior_probs, decision_probs = build_kind_probs(decision_logits, avoid_logits, combat_logits)
            behavior_probs = behavior_probs.cpu()
            decision_probs = decision_probs.cpu()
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
    behavior_acc = behavior_correct / max(total, 1)
    decision_acc = decision_correct / max(total, 1)
    return {
        "behavior_acc": behavior_acc,
        "decision_acc": decision_acc,
        "composite_score": 0.7 * decision_acc + 0.3 * behavior_acc,
        "behavior_probs": torch.cat(all_behavior_probs, dim=0),
        "decision_probs": torch.cat(all_decision_probs, dim=0),
        "behavior_labels": all_behavior_labels,
        "decision_labels": all_decision_labels,
        "raw_texts": all_raw_texts,
    }


def main() -> None:
    args = parse_args()
    fct.set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_event("training start")
    log_event(f"output_dir={output_dir}")
    log_event(f"device={args.device}")
    phase_started = time.perf_counter()
    all_samples = fct.build_train_samples(args.train_tar)
    log_event(f"build_train_samples done count={len(all_samples)} elapsed={time.perf_counter() - phase_started:.1f}s")

    phase_started = time.perf_counter()
    train_samples, val_samples, stats = fct.split_full_train(all_samples, args.val_per_class, args.seed)
    train_samples = fct.limit_per_class(train_samples, args.train_limit_per_class, args.seed + 11)
    val_samples = fct.limit_per_class(val_samples, args.val_limit_per_class, args.seed + 29)
    log_event(
        "split_full_train done "
        f"train={len(train_samples)} val={len(val_samples)} elapsed={time.perf_counter() - phase_started:.1f}s"
    )

    if args.resume_checkpoint:
        phase_started = time.perf_counter()
        resume_checkpoint = torch.load(args.resume_checkpoint, map_location="cpu")
        tokenizer = adv.SimpleTokenizer.from_state_dict(resume_checkpoint["tokenizer_state"])
        base_config = dict(resume_checkpoint["model_config"])
        model_config = {
            "vocab_size": int(base_config["vocab_size"]),
            "d_model": int(base_config["d_model"]),
            "nhead": int(base_config["nhead"]),
            "num_layers": int(base_config["num_layers"]),
            "dim_feedforward": int(base_config["dim_feedforward"]),
            "dropout": float(base_config["dropout"]),
            "max_len": int(base_config["max_len"]),
        }
        max_tokens = int(model_config["max_len"])
        log_event(
            f"resume_checkpoint loaded path={args.resume_checkpoint} "
            f"vocab_size={model_config['vocab_size']} elapsed={time.perf_counter() - phase_started:.1f}s"
        )
    else:
        tokenizer = build_tokenizer(args, train_samples)
        max_tokens = args.max_tokens
        model_config = {
            "vocab_size": tokenizer.vocab_size,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "max_len": max_tokens,
        }

    phase_started = time.perf_counter()
    train_dataset = fct.LazyCenteredDataset(train_samples, tokenizer, max_tokens, include_labels=True)
    val_dataset = fct.LazyCenteredDataset(val_samples, tokenizer, max_tokens, include_labels=True)
    behavior_train = [adv.KIND_LABELS.index(sample.kind_label) for sample in train_samples]
    decision_train = [ime.DECISION_LABELS.index(ime.KIND_TO_DECISION[sample.kind_label]) for sample in train_samples]
    train_sampler = fct.build_balanced_sampler(behavior_train, args.sampler_power) if args.balanced_sampler else None
    train_loader = fct.make_loader(train_dataset, args.batch_size, True, tokenizer.pad_id, args.num_workers, train_sampler)
    val_loader = fct.make_loader(val_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
    log_event(
        "dataloaders ready "
        f"train_batches={len(train_loader)} val_batches={len(val_loader)} "
        f"elapsed={time.perf_counter() - phase_started:.1f}s"
    )

    phase_started = time.perf_counter()
    model = HierarchicalClassifier(**model_config).to(args.device)
    if args.resume_checkpoint:
        init_from_checkpoint(model, args.resume_checkpoint)
    log_event(f"model ready elapsed={time.perf_counter() - phase_started:.1f}s")

    decision_weights = ime.make_class_weights(decision_train, len(ime.DECISION_LABELS)).to(args.device)
    behavior_weights = ime.make_class_weights(behavior_train, len(adv.KIND_LABELS)).to(args.device)
    avoid_labels_train = [AVOID_LOCAL_ID[label] for label in behavior_train if label in AVOID_LOCAL_ID]
    combat_labels_train = [COMBAT_LOCAL_ID[label] for label in behavior_train if label in COMBAT_LOCAL_ID]
    avoid_weights = ime.make_class_weights(avoid_labels_train, len(AVOID_KINDS)).to(args.device)
    combat_weights = ime.make_class_weights(combat_labels_train, len(COMBAT_KINDS)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = []
    best_state = None
    best_summary = None
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        log_event(f"epoch {epoch} start")
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            behavior_targets = batch["behavior_label"].to(args.device)
            decision_targets = batch["decision_label"].to(args.device)
            decision_logits, avoid_logits, combat_logits = model(input_ids, attention_mask)
            kind_probs, _ = build_kind_probs(decision_logits, avoid_logits, combat_logits)

            avoid_targets, combat_targets, avoid_mask, combat_mask = make_local_targets(behavior_targets)
            decision_loss = F.cross_entropy(decision_logits, decision_targets, weight=decision_weights, label_smoothing=0.02)
            avoid_loss = masked_ce(avoid_logits, avoid_targets, avoid_mask, avoid_weights)
            combat_loss = masked_ce(combat_logits, combat_targets, combat_mask, combat_weights)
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
            if step % 250 == 0 or step == len(train_loader):
                elapsed = time.perf_counter() - epoch_started
                avg_loss = running_loss / step
                log_event(
                    f"epoch {epoch} train_progress step={step}/{len(train_loader)} "
                    f"avg_loss={avg_loss:.4f} elapsed={elapsed:.1f}s"
                )

        eval_started = time.perf_counter()
        metrics = evaluate(model, val_loader, args.device)
        log_event(f"epoch {epoch} evaluate done elapsed={time.perf_counter() - eval_started:.1f}s")
        rule_started = time.perf_counter()
        behavior_rules, decision_rules = rpe.build_rule_tensors(metrics["raw_texts"])
        best_rule = rpe.search_best_rule_params(
            metrics["behavior_probs"],
            metrics["decision_probs"],
            behavior_rules,
            decision_rules,
            metrics["behavior_labels"],
            metrics["decision_labels"],
        )
        log_event(f"epoch {epoch} rule_search done elapsed={time.perf_counter() - rule_started:.1f}s")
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
        log_event(f"epoch {epoch} done total_elapsed={time.perf_counter() - epoch_started:.1f}s")
        if best_summary is None or best_rule["metrics"]["composite_score"] > best_summary["rule_metrics"]["composite_score"]:
            best_summary = epoch_summary
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)

    checkpoint = {
        "arch": "hierarchical_centered_v1",
        "model_state_dict": best_state,
        "tokenizer_state": tokenizer.state_dict(),
        "model_config": model_config,
        "rule_config": {
            "behavior_alpha": best_summary["rule_behavior_alpha"],
            "decision_alpha": best_summary["rule_decision_alpha"],
        },
        "best_epoch_summary": best_summary,
        "initialized_from": args.resume_checkpoint,
    }
    torch.save(checkpoint, output_dir / "best_model.pt")
    with (output_dir / "tokenizer.json").open("w", encoding="utf-8") as fp:
        json.dump(tokenizer.state_dict(), fp, ensure_ascii=False, indent=2)
    with (output_dir / "train_config.json").open("w", encoding="utf-8") as fp:
        json.dump(vars(args), fp, ensure_ascii=False, indent=2)

    result = {
        "sample_stats": stats,
        "effective_train_size": len(train_samples),
        "effective_val_size": len(val_samples),
        "resume_checkpoint": args.resume_checkpoint,
        "balanced_sampler": args.balanced_sampler,
        "sampler_power": args.sampler_power,
        "history": history,
        "best_epoch_summary": best_summary,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }
    with (output_dir / "hierarchical_summary.json").open("w", encoding="utf-8") as fp:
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
                behavior_probs, decision_probs = build_kind_probs(decision_logits, avoid_logits, combat_logits)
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

    train_dataset.close()
    val_dataset.close()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
