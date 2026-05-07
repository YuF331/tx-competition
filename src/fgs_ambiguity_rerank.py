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
import combat_specialist_rerank as csr
import full_centered_train as fct
import hierarchical_centered_train as hct
import hierarchical_combat_train as hcombat
import improved_multitask_eval as ime
import multiview_fusion_eval as mvf
import raw_tail_multitask_train as rtt
import rule_postprocess_eval as rpe
from game_ai_baseline.model import PositionalEncoding


TARGET_KINDS = ["Fire", "Grenade", "SkillStart"]
TARGET_KIND_IDS = [adv.KIND_LABELS.index(kind) for kind in TARGET_KINDS]
LOCAL_ID = {kind_id: idx for idx, kind_id in enumerate(TARGET_KIND_IDS)}


class FGSClassifier(nn.Module):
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
        self.head = nn.Linear(d_model, 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids) * (self.d_model ** 0.5)
        x = self.position(x)
        x = self.dropout(x)
        encoded = self.encoder(x, src_key_padding_mask=~attention_mask.bool())
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        pooled = self.dropout(pooled)
        return self.head(pooled)


class FGSDataset(Dataset):
    def __init__(self, samples, tokenizer, max_tokens: int, include_labels: bool) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.include_labels = include_labels
        self.store = fct.TarTextStore()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        lines = self.store.read_lines(sample)
        context_lines, label_lines = fct.normalize_label_block(lines)
        main_player = fct.extract_main_player(lines, label_lines) if self.include_labels else fct.infer_main_player(context_lines)
        text = hcombat.combat_centered_serialize(lines, main_player)
        item = {
            "input_ids": self.tokenizer.encode(text, max_length=self.max_tokens),
            "question_id": sample.question_id,
        }
        if self.include_labels:
            item["label"] = LOCAL_ID[adv.KIND_LABELS.index(sample.kind_label)]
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
    }
    if "label" in batch[0]:
        result["label"] = torch.tensor([item["label"] for item in batch], dtype=torch.long)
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


def build_tokenizer(samples, seed: int, tokenizer_samples: int, min_freq: int, max_vocab_size: int):
    rng = random.Random(seed)
    selected = rng.sample(samples, min(tokenizer_samples, len(samples)))
    store = fct.TarTextStore()
    texts = []
    try:
        for sample in selected:
            lines = store.read_lines(sample)
            _, label_lines = fct.normalize_label_block(lines)
            main_player = fct.extract_main_player(lines, label_lines)
            texts.append(hcombat.combat_centered_serialize(lines, main_player))
    finally:
        store.close()
    return adv.SimpleTokenizer.build(texts, min_freq=min_freq, max_vocab_size=max_vocab_size)


def init_from_hier(model, tokenizer, checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    old_tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    old_model = hct.HierarchicalClassifier(**checkpoint["model_config"])
    old_model.load_state_dict(checkpoint["model_state_dict"])
    new_state = model.state_dict()
    old_state = old_model.state_dict()
    for key in ["encoder", "position"]:
        for sub_key, value in old_state.items():
            if sub_key.startswith(key + ".") and sub_key in new_state and new_state[sub_key].shape == value.shape:
                new_state[sub_key] = value.clone()
    embedding = new_state["embedding.weight"]
    old_embedding = old_state["embedding.weight"]
    copied = 0
    for token, new_id in tokenizer.token_to_id.items():
        old_id = old_tokenizer.token_to_id.get(token)
        if old_id is not None and old_id < old_embedding.size(0):
            embedding[new_id] = old_embedding[old_id]
            copied += 1
    new_state["embedding.weight"] = embedding
    kind_weight = old_state["combat_head.weight"] if "combat_head.weight" in old_state else None
    if kind_weight is not None:
        new_state["head.weight"][:2] = kind_weight
        new_state["head.bias"][:2] = old_state["combat_head.bias"]
    model.load_state_dict(new_state)
    return copied


def predict_probs(model, dataloader, device: str):
    probs = []
    with torch.no_grad():
        for batch in dataloader:
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            probs.append(torch.softmax(logits, dim=-1).cpu())
    return torch.cat(probs, dim=0)


def search_best_rerank(base_behavior_probs, decision_probs, specialist_probs, behavior_labels, decision_labels):
    fire_id = adv.KIND_LABELS.index("Fire")
    grenade_id = adv.KIND_LABELS.index("Grenade")
    skill_id = adv.KIND_LABELS.index("SkillStart")
    best = None
    for alpha in [i / 20.0 for i in range(8, 21)]:
        for threshold in [0.3, 0.35, 0.4, 0.45]:
            behavior_probs = base_behavior_probs.clone()
            tri_mass = behavior_probs[:, fire_id] + behavior_probs[:, grenade_id] + behavior_probs[:, skill_id]
            base_split = torch.stack(
                [
                    behavior_probs[:, fire_id] / tri_mass.clamp_min(1e-8),
                    behavior_probs[:, grenade_id] / tri_mass.clamp_min(1e-8),
                    behavior_probs[:, skill_id] / tri_mass.clamp_min(1e-8),
                ],
                dim=-1,
            )
            mixed = alpha * base_split + (1.0 - alpha) * specialist_probs
            mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            mask = tri_mass >= threshold
            behavior_probs[mask, fire_id] = tri_mass[mask] * mixed[mask, 0]
            behavior_probs[mask, grenade_id] = tri_mass[mask] * mixed[mask, 1]
            behavior_probs[mask, skill_id] = tri_mass[mask] * mixed[mask, 2]
            metrics = ime.score_metrics(behavior_probs, decision_probs, behavior_labels, decision_labels)
            if best is None or metrics["composite_score"] > best["metrics"]["composite_score"]:
                best = {"alpha": alpha, "threshold": threshold, "metrics": metrics}
    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fire/Grenade/SkillStart ambiguity reranker")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-checkpoint", type=str, required=True)
    parser.add_argument("--specialist-checkpoint", type=str, required=True)
    parser.add_argument("--raw-checkpoint", type=str, required=True)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer-samples", type=int, default=12000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=36000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_chain = mvf.load_best_chain_probs(
        args.base_checkpoint,
        args.specialist_checkpoint,
        args.train_tar,
        args.val_per_class,
        args.batch_size,
        args.num_workers,
        args.device,
    )
    raw_view = mvf.load_raw_probs(
        args.raw_checkpoint,
        args.train_tar,
        args.val_per_class,
        args.batch_size,
        args.num_workers,
        args.device,
    )
    fusion = mvf.search_best_fusion(best_chain, raw_view)
    bw = fusion["behavior_weight_best_chain"]
    dw = fusion["decision_weight_best_chain"]
    fused_behavior_probs = bw * best_chain["behavior_probs"] + (1.0 - bw) * raw_view["behavior_probs"]
    fused_decision_probs = dw * best_chain["decision_probs"] + (1.0 - dw) * raw_view["decision_probs"]
    fused_behavior_probs = fused_behavior_probs / fused_behavior_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    fused_decision_probs = fused_decision_probs / fused_decision_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    fused_behavior_probs = ime.gated_behavior_probs(fused_behavior_probs, fused_decision_probs)

    all_samples = fct.build_train_samples(args.train_tar)
    train_samples, val_samples, stats = fct.split_full_train(all_samples, args.val_per_class, args.seed)
    target_train = [sample for sample in train_samples if sample.kind_label in TARGET_KINDS]
    tokenizer = build_tokenizer(target_train, args.seed, args.tokenizer_samples, args.min_freq, args.max_vocab_size)
    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": int(best_chain["base_checkpoint"]["model_config"]["d_model"]),
        "nhead": int(best_chain["base_checkpoint"]["model_config"]["nhead"]),
        "num_layers": int(best_chain["base_checkpoint"]["model_config"]["num_layers"]),
        "dim_feedforward": int(best_chain["base_checkpoint"]["model_config"]["dim_feedforward"]),
        "dropout": float(best_chain["base_checkpoint"]["model_config"]["dropout"]),
        "max_len": int(best_chain["base_checkpoint"]["model_config"]["max_len"]),
    }

    train_dataset = FGSDataset(target_train, tokenizer, model_config["max_len"], include_labels=True)
    val_dataset = FGSDataset(val_samples, tokenizer, model_config["max_len"], include_labels=False)
    train_labels = [LOCAL_ID[adv.KIND_LABELS.index(sample.kind_label)] for sample in target_train]
    counts = torch.bincount(torch.tensor(train_labels, dtype=torch.long), minlength=3).float().clamp_min(1.0)
    class_weights = (1.0 / counts.sqrt()).tolist()
    sampler = WeightedRandomSampler([class_weights[label] for label in train_labels], num_samples=len(train_labels), replacement=True)
    train_loader = make_loader(train_dataset, args.batch_size, True, tokenizer.pad_id, args.num_workers, sampler)
    val_loader = make_loader(val_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)
    model = FGSClassifier(**model_config).to(args.device)
    copied = init_from_hier(model, tokenizer, args.base_checkpoint)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=args.device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = []
    best_state = None
    best_loss = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            logits = model(batch["input_ids"].to(args.device), batch["attention_mask"].to(args.device))
            loss = criterion(logits, batch["label"].to(args.device))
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

    specialist_probs = predict_probs(model, val_loader, args.device)
    rerank = search_best_rerank(
        fused_behavior_probs,
        fused_decision_probs,
        specialist_probs,
        best_chain["behavior_labels"],
        best_chain["decision_labels"],
    )

    summary = {
        "sample_stats": stats,
        "copied_token_count": copied,
        "fusion": fusion,
        "history": history,
        "rerank": rerank,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }
    with (output_dir / "fgs_rerank_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)
    torch.save(
        {
            "arch": "fgs_ambiguity_v1",
            "model_state_dict": best_state,
            "tokenizer_state": tokenizer.state_dict(),
            "model_config": model_config,
            "fusion": fusion,
            "rerank": rerank,
        },
        output_dir / "best_model.pt",
    )

    if args.test_dir:
        test_samples = fct.build_test_samples(args.test_dir)
        base_checkpoint = best_chain["base_checkpoint"]
        specialist_checkpoint = best_chain["specialist_checkpoint"]
        base_model = best_chain["base_model"]
        specialist_model = best_chain["specialist_model"]
        base_tokenizer = best_chain["base_tokenizer"]
        specialist_tokenizer = best_chain["specialist_tokenizer"]
        raw_checkpoint = raw_view["checkpoint"]
        raw_model = raw_view["model"]
        raw_tokenizer = raw_view["tokenizer"]
        base_test_dataset = fct.LazyCenteredDataset(test_samples, base_tokenizer, base_checkpoint["model_config"]["max_len"], include_labels=False)
        base_test_loader = fct.make_loader(base_test_dataset, args.batch_size, False, base_tokenizer.pad_id, args.num_workers)
        combat_test_dataset = csr.CombatDataset(test_samples, specialist_tokenizer, specialist_checkpoint["model_config"]["max_len"], include_labels=False)
        combat_test_loader = csr.make_loader(combat_test_dataset, args.batch_size, False, specialist_tokenizer.pad_id, args.num_workers)
        raw_test_dataset = rtt.RawTailDataset(test_samples, raw_tokenizer, raw_checkpoint["model_config"]["max_len"], include_labels=False)
        raw_test_loader = rtt.make_loader(raw_test_dataset, args.batch_size, False, raw_tokenizer.pad_id, args.num_workers)
        fgs_test_dataset = FGSDataset(test_samples, tokenizer, model_config["max_len"], include_labels=False)
        fgs_test_loader = make_loader(fgs_test_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)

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
            best_chain["base_rule"]["behavior_alpha"],
            best_chain["base_rule"]["decision_alpha"],
        )
        behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)

        specialist_probs = csr.predict_specialist_probs(specialist_model, combat_test_loader, args.device)
        rerank_cfg = best_chain["specialist_checkpoint"]["rerank"]
        combat_mass = behavior_probs[:, csr.FIRE_ID] + behavior_probs[:, csr.GRENADE_ID]
        base_split = torch.stack(
            [
                behavior_probs[:, csr.FIRE_ID] / combat_mass.clamp_min(1e-8),
                behavior_probs[:, csr.GRENADE_ID] / combat_mass.clamp_min(1e-8),
            ],
            dim=-1,
        )
        mixed = rerank_cfg["alpha"] * base_split + (1.0 - rerank_cfg["alpha"]) * specialist_probs
        mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        mask = combat_mass >= rerank_cfg["threshold"]
        behavior_probs[mask, csr.FIRE_ID] = combat_mass[mask] * mixed[mask, 0]
        behavior_probs[mask, csr.GRENADE_ID] = combat_mass[mask] * mixed[mask, 1]

        raw_behavior_probs = []
        raw_decision_probs = []
        raw_texts = []
        with torch.no_grad():
            for batch in raw_test_loader:
                bl, dl = raw_model(batch["input_ids"].to(args.device), batch["attention_mask"].to(args.device))
                raw_behavior_probs.append(torch.softmax(bl, dim=-1).cpu())
                raw_decision_probs.append(torch.softmax(dl, dim=-1).cpu())
                raw_texts.extend(batch["raw_text"])
        raw_behavior_probs = torch.cat(raw_behavior_probs, dim=0)
        raw_decision_probs = torch.cat(raw_decision_probs, dim=0)
        raw_rules_b, raw_rules_d = rpe.build_rule_tensors(raw_texts)
        raw_behavior_probs, raw_decision_probs = rpe.apply_rules(
            raw_behavior_probs,
            raw_decision_probs,
            raw_rules_b,
            raw_rules_d,
            raw_view["rule"]["behavior_alpha"],
            raw_view["rule"]["decision_alpha"],
        )
        raw_behavior_probs = ime.gated_behavior_probs(raw_behavior_probs, raw_decision_probs)

        fused_behavior_probs = bw * behavior_probs + (1.0 - bw) * raw_behavior_probs
        fused_decision_probs = dw * decision_probs + (1.0 - dw) * raw_decision_probs
        fused_behavior_probs = fused_behavior_probs / fused_behavior_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        fused_decision_probs = fused_decision_probs / fused_decision_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        fused_behavior_probs = ime.gated_behavior_probs(fused_behavior_probs, fused_decision_probs)

        tri_probs = predict_probs(model, fgs_test_loader, args.device)
        fire_id = adv.KIND_LABELS.index("Fire")
        grenade_id = adv.KIND_LABELS.index("Grenade")
        skill_id = adv.KIND_LABELS.index("SkillStart")
        tri_mass = fused_behavior_probs[:, fire_id] + fused_behavior_probs[:, grenade_id] + fused_behavior_probs[:, skill_id]
        base_split = torch.stack(
            [
                fused_behavior_probs[:, fire_id] / tri_mass.clamp_min(1e-8),
                fused_behavior_probs[:, grenade_id] / tri_mass.clamp_min(1e-8),
                fused_behavior_probs[:, skill_id] / tri_mass.clamp_min(1e-8),
            ],
            dim=-1,
        )
        mixed = rerank["alpha"] * base_split + (1.0 - rerank["alpha"]) * tri_probs
        mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        mask = tri_mass >= rerank["threshold"]
        fused_behavior_probs[mask, fire_id] = tri_mass[mask] * mixed[mask, 0]
        fused_behavior_probs[mask, grenade_id] = tri_mass[mask] * mixed[mask, 1]
        fused_behavior_probs[mask, skill_id] = tri_mass[mask] * mixed[mask, 2]

        pred_kind_indices = fused_behavior_probs.argmax(dim=-1).tolist()
        adv.save_submission(question_ids, pred_kind_indices, output_dir / "submission.xlsx")
        with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig") as fp:
            fp.write("题目序号,意图决策,动作行为,预测类别\n")
            for qid, kind_idx in zip(question_ids, pred_kind_indices):
                kind = adv.KIND_LABELS[kind_idx]
                fp.write(f"{qid},{adv.INTENT_TEXT_BY_KIND[kind]},{adv.ACTION_TEXT_BY_KIND[kind]},{kind}\n")

        base_test_dataset.close()
        combat_test_dataset.close()
        raw_test_dataset.close()
        fgs_test_dataset.close()

    train_dataset.close()
    val_dataset.close()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
