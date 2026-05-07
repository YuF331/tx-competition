from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

import advanced_submit as adv
import full_centered_train as fct
import hierarchical_centered_train as hct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


COMBAT_SKILL_KEYWORDS = [
    "\u624b\u70ae\u7206\u70b8",
    "\u8033\u9e23",
    "\u95ea\u5149\u547d\u4e2d",
    "\u7206\u70b8",
    "\u9707\u7206",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="hierarchical training with combat-focused summary")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--resume-checkpoint", type=str, required=True)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--train-limit-per-class", type=int, default=0)
    parser.add_argument("--val-limit-per-class", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer-samples", type=int, default=20000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=45000)
    parser.add_argument("--decision-loss-weight", type=float, default=0.7)
    parser.add_argument("--subclass-loss-weight", type=float, default=0.7)
    parser.add_argument("--kind-loss-weight", type=float, default=0.6)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--sampler-power", type=float, default=0.8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def combat_centered_serialize(lines: list[str], main_player: str | None) -> str:
    base = fct.centered_serialize(lines, main_player)
    context_lines, label_lines = fct.normalize_label_block(lines)
    main_player = main_player or fct.extract_main_player(lines, label_lines) or fct.infer_main_player(context_lines)
    recent = []
    last_half = []
    for line in context_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue
        t = adv.safe_float(parts[0], 0.0)
        if t >= 18.0:
            recent.append((t, parts))
        if t >= 19.5:
            last_half.append((t, parts))

    counters = Counter()
    damage_out = 0.0
    damage_in = 0.0
    half_damage_out = 0.0
    half_damage_in = 0.0
    combat_tail: list[str] = []
    for t, parts in recent:
        log_type = parts[1]
        tag = f"c{int(round(t * 20)):03d}"
        if log_type == "\u73a9\u5bb6\u9020\u6210\u4f24\u5bb3" and len(parts) >= 17:
            atk = parts[2]
            vic = parts[3]
            damage = adv.safe_float(parts[12], 0.0)
            if atk == main_player:
                counters["out_hits"] += 1
                damage_out += damage
                if t >= 19.5:
                    half_damage_out += damage
                combat_tail.append(f"{tag} out_hit dmg={fct.q(damage,10)} rem={fct.q(adv.safe_float(parts[13],0.0),20)}")
            elif vic == main_player:
                counters["in_hits"] += 1
                damage_in += damage
                if t >= 19.5:
                    half_damage_in += damage
                combat_tail.append(f"{tag} in_hit dmg={fct.q(damage,10)}")
        elif log_type == "\u73a9\u5bb6\u51fb\u5012" and len(parts) >= 4:
            if parts[2] == main_player:
                counters["knock_out"] += 1
                combat_tail.append(f"{tag} knock_out")
            elif parts[3] == main_player:
                counters["knock_in"] += 1
                combat_tail.append(f"{tag} knock_in")
        elif log_type == "\u73a9\u5bb6\u6b7b\u4ea1" and len(parts) >= 4:
            if parts[2] == main_player:
                counters["death"] += 1
                combat_tail.append(f"{tag} death")
        elif log_type == "\u6280\u80fd\u751f\u6548" and len(parts) >= 5:
            skill_name = parts[4]
            if any(keyword in skill_name for keyword in COMBAT_SKILL_KEYWORDS):
                counters["combat_skill"] += 1
                if "\u8033\u9e23" in skill_name:
                    counters["ear"] += 1
                if "\u95ea\u5149\u547d\u4e2d" in skill_name:
                    counters["flash"] += 1
                if "\u7206\u70b8" in skill_name or "\u9707\u7206" in skill_name:
                    counters["explosion"] += 1
                role = "self" if parts[3] == main_player else "other"
                combat_tail.append(f"{tag} combat_skill {role} {skill_name}")
        elif log_type == "\u52a8\u4f5c" and len(parts) >= 4 and parts[2] == main_player:
            action_name = parts[3]
            if action_name in {"\u5f00\u955c", "\u5173\u955c", "\u56de\u6b63\u63a2\u5934"}:
                counters[f"action_{action_name}"] += 1
                combat_tail.append(f"{tag} combat_action {action_name}")

    for t, parts in last_half:
        if parts[1] == "\u73a9\u5bb6\u9020\u6210\u4f24\u5bb3" and len(parts) >= 17 and parts[2] == main_player:
            counters["half_out_hits"] += 1
        elif parts[1] == "\u6280\u80fd\u751f\u6548" and len(parts) >= 5 and any(
            keyword in parts[4] for keyword in COMBAT_SKILL_KEYWORDS
        ):
            counters["half_combat_skill"] += 1

    extra = [
        "combat_summary "
        f"out_hits={counters['out_hits']} in_hits={counters['in_hits']} "
        f"out_dmg={fct.q(damage_out,20)} in_dmg={fct.q(damage_in,20)} "
        f"half_out_dmg={fct.q(half_damage_out,20)} half_in_dmg={fct.q(half_damage_in,20)} "
        f"knock_out={counters['knock_out']} knock_in={counters['knock_in']}",
        "combat_flags "
        f"explosion={counters['explosion']} ear={counters['ear']} flash={counters['flash']} "
        f"combat_skill={counters['combat_skill']} half_combat_skill={counters['half_combat_skill']} "
        f"half_out_hits={counters['half_out_hits']}",
    ]
    extra.extend(combat_tail[-18:])
    return base + "\n" + "\n".join(extra)


class CombatFocusedDataset(fct.LazyCenteredDataset):
    def __getitem__(self, index: int):
        sample = self.samples[index]
        lines = self.store.read_lines(sample)
        context_lines, label_lines = fct.normalize_label_block(lines)
        main_player = fct.extract_main_player(lines, label_lines) if self.include_labels else fct.infer_main_player(context_lines)
        text = combat_centered_serialize(lines, main_player)
        item = {
            "input_ids": self.tokenizer.encode(text, max_length=self.max_tokens),
            "question_id": sample.question_id,
        }
        if self.include_labels:
            behavior_label = adv.KIND_LABELS.index(sample.kind_label)
            decision_label = self.decision_to_id[ime.KIND_TO_DECISION[sample.kind_label]]
            item["behavior_label"] = behavior_label
            item["decision_label"] = decision_label
            item["raw_text"] = "\n".join(context_lines[-180:])
        else:
            item["raw_text"] = "\n".join(context_lines[-180:])
        return item


def build_tokenizer(train_samples, args):
    rng = random.Random(args.seed)
    sampled = rng.sample(train_samples, min(args.tokenizer_samples, len(train_samples)))
    store = fct.TarTextStore()
    texts = []
    try:
        for sample in sampled:
            lines = store.read_lines(sample)
            _, label_lines = fct.normalize_label_block(lines)
            main_player = fct.extract_main_player(lines, label_lines)
            texts.append(combat_centered_serialize(lines, main_player))
    finally:
        store.close()
    return adv.SimpleTokenizer.build(
        texts,
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size,
    )


def init_with_token_overlap(model, new_tokenizer, checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    old_tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    old_model = hct.HierarchicalClassifier(**checkpoint["model_config"])
    old_model.load_state_dict(checkpoint["model_state_dict"])

    new_state = model.state_dict()
    old_state = old_model.state_dict()
    for key, value in old_state.items():
        if key != "embedding.weight" and key in new_state and new_state[key].shape == value.shape:
            new_state[key] = value.clone()

    embedding = new_state["embedding.weight"]
    old_embedding = old_state["embedding.weight"]
    copied = 0
    for token, new_id in new_tokenizer.token_to_id.items():
        old_id = old_tokenizer.token_to_id.get(token)
        if old_id is not None and old_id < old_embedding.size(0):
            embedding[new_id] = old_embedding[old_id]
            copied += 1
    new_state["embedding.weight"] = embedding
    model.load_state_dict(new_state)
    return copied


def evaluate(model, dataloader, device):
    return hct.evaluate(model, dataloader, device)


def main() -> None:
    args = parse_args()
    fct.set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resume_checkpoint = torch.load(args.resume_checkpoint, map_location="cpu")
    base_config = dict(resume_checkpoint["model_config"])
    model_config = {
        "vocab_size": None,
        "d_model": int(base_config["d_model"]),
        "nhead": int(base_config["nhead"]),
        "num_layers": int(base_config["num_layers"]),
        "dim_feedforward": int(base_config["dim_feedforward"]),
        "dropout": float(base_config["dropout"]),
        "max_len": int(base_config["max_len"]),
    }

    all_samples = fct.build_train_samples(args.train_tar)
    train_samples, val_samples, stats = fct.split_full_train(all_samples, args.val_per_class, args.seed)
    train_samples = fct.limit_per_class(train_samples, args.train_limit_per_class, args.seed + 11)
    val_samples = fct.limit_per_class(val_samples, args.val_limit_per_class, args.seed + 29)

    tokenizer = build_tokenizer(train_samples, args)
    model_config["vocab_size"] = tokenizer.vocab_size
    train_dataset = CombatFocusedDataset(train_samples, tokenizer, model_config["max_len"], include_labels=True)
    val_dataset = CombatFocusedDataset(val_samples, tokenizer, model_config["max_len"], include_labels=True)
    behavior_train = [adv.KIND_LABELS.index(sample.kind_label) for sample in train_samples]
    decision_train = [ime.DECISION_LABELS.index(ime.KIND_TO_DECISION[sample.kind_label]) for sample in train_samples]
    train_sampler = fct.build_balanced_sampler(behavior_train, args.sampler_power) if args.balanced_sampler else None
    train_loader = fct.make_loader(train_dataset, args.batch_size, True, tokenizer.pad_id, args.num_workers, train_sampler)
    val_loader = fct.make_loader(val_dataset, args.batch_size, False, tokenizer.pad_id, args.num_workers)

    model = hct.HierarchicalClassifier(**model_config).to(args.device)
    copied_tokens = init_with_token_overlap(model, tokenizer, args.resume_checkpoint)

    decision_weights = ime.make_class_weights(decision_train, len(ime.DECISION_LABELS)).to(args.device)
    behavior_weights = ime.make_class_weights(behavior_train, len(adv.KIND_LABELS)).to(args.device)
    avoid_labels_train = [hct.AVOID_LOCAL_ID[label] for label in behavior_train if label in hct.AVOID_LOCAL_ID]
    combat_labels_train = [hct.COMBAT_LOCAL_ID[label] for label in behavior_train if label in hct.COMBAT_LOCAL_ID]
    avoid_weights = ime.make_class_weights(avoid_labels_train, len(hct.AVOID_KINDS)).to(args.device)
    combat_weights = ime.make_class_weights(combat_labels_train, len(hct.COMBAT_KINDS)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = []
    best_state = None
    best_summary = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            behavior_targets = batch["behavior_label"].to(args.device)
            decision_targets = batch["decision_label"].to(args.device)
            decision_logits, avoid_logits, combat_logits = model(input_ids, attention_mask)
            kind_probs, _ = hct.build_kind_probs(decision_logits, avoid_logits, combat_logits)
            avoid_targets, combat_targets, avoid_mask, combat_mask = hct.make_local_targets(behavior_targets)
            decision_loss = F.cross_entropy(decision_logits, decision_targets, weight=decision_weights, label_smoothing=0.02)
            avoid_loss = hct.masked_ce(avoid_logits, avoid_targets, avoid_mask, avoid_weights)
            combat_loss = hct.masked_ce(combat_logits, combat_targets, combat_mask, combat_weights)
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
        "arch": "hierarchical_combat_v1",
        "model_state_dict": best_state,
        "tokenizer_state": tokenizer.state_dict(),
        "model_config": model_config,
        "rule_config": {
            "behavior_alpha": best_summary["rule_behavior_alpha"],
            "decision_alpha": best_summary["rule_decision_alpha"],
        },
        "best_epoch_summary": best_summary,
        "initialized_from": args.resume_checkpoint,
        "copied_token_count": copied_tokens,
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
        "copied_token_count": copied_tokens,
        "history": history,
        "best_epoch_summary": best_summary,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }
    with (output_dir / "combat_hierarchical_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)

    if args.test_dir:
        test_samples = fct.build_test_samples(args.test_dir)
        test_dataset = CombatFocusedDataset(test_samples, tokenizer, model_config["max_len"], include_labels=False)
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
                behavior_probs, decision_probs = hct.build_kind_probs(decision_logits, avoid_logits, combat_logits)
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
    main()
