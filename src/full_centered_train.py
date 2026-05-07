from __future__ import annotations

import argparse
import functools
import json
import math
import random
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import advanced_submit as adv
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


@dataclass
class SampleRef:
    sample_id: str
    kind_label: str | None
    source_type: str
    source_path: str
    member_name: str | None = None
    question_id: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="全量训练主玩家中心多任务脚本")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--resume-checkpoint", type=str, default=None)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--train-limit-per-class", type=int, default=0)
    parser.add_argument("--val-limit-per-class", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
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
    parser.add_argument("--behavior-loss-weight", type=float, default=0.5)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--sampler-power", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def build_train_samples(train_tar: str) -> list[SampleRef]:
    samples: list[SampleRef] = []
    with tarfile.open(train_tar, "r") as tar:
        for member in tar:
            if not (member.isfile() and member.name.startswith("classified_samples_") and member.name.endswith(".txt")):
                continue
            parts = member.name.split("/")
            if len(parts) < 3 or parts[1] not in adv.KIND_LABELS:
                continue
            samples.append(
                SampleRef(
                    sample_id=Path(parts[2]).stem,
                    kind_label=parts[1],
                    source_type="tar",
                    source_path=train_tar,
                    member_name=member.name,
                )
            )
    return samples


def build_test_samples(test_dir: str) -> list[SampleRef]:
    samples: list[SampleRef] = []
    for path in sorted(Path(test_dir).glob("*.txt"), key=lambda p: int(p.stem)):
        samples.append(
            SampleRef(
                sample_id=path.stem,
                kind_label=None,
                source_type="file",
                source_path=str(path),
                question_id=int(path.stem),
            )
        )
    return samples


def split_full_train(samples: list[SampleRef], val_per_class: int, seed: int):
    rng = random.Random(seed)
    buckets: dict[str, list[SampleRef]] = defaultdict(list)
    for sample in samples:
        buckets[sample.kind_label].append(sample)

    train_samples: list[SampleRef] = []
    val_samples: list[SampleRef] = []
    stats = {}
    for kind in adv.KIND_LABELS:
        bucket = list(buckets[kind])
        rng.shuffle(bucket)
        val_take = min(val_per_class, len(bucket))
        val_samples.extend(bucket[:val_take])
        train_samples.extend(bucket[val_take:])
        stats[kind] = {"available": len(bucket), "train": len(bucket) - val_take, "val": val_take}
    return train_samples, val_samples, stats


def limit_per_class(samples: list[SampleRef], limit: int, seed: int) -> list[SampleRef]:
    if limit <= 0:
        return samples
    rng = random.Random(seed)
    buckets: dict[str, list[SampleRef]] = defaultdict(list)
    for sample in samples:
        buckets[sample.kind_label].append(sample)

    limited: list[SampleRef] = []
    for kind in adv.KIND_LABELS:
        bucket = list(buckets.get(kind, []))
        rng.shuffle(bucket)
        limited.extend(bucket[:limit])
    return limited


class TarTextStore:
    def __init__(self) -> None:
        self.tar_handles: dict[str, tarfile.TarFile] = {}

    def read_lines(self, sample: SampleRef) -> list[str]:
        if sample.source_type == "tar":
            handle = self.tar_handles.get(sample.source_path)
            if handle is None:
                handle = tarfile.open(sample.source_path, "r")
                self.tar_handles[sample.source_path] = handle
            extracted = handle.extractfile(sample.member_name or "")
            if extracted is None:
                return []
            return [line.strip() for line in decode_bytes(extracted.read()).splitlines() if line.strip()]
        return [line.strip() for line in Path(sample.source_path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]

    def close(self) -> None:
        for handle in self.tar_handles.values():
            handle.close()
        self.tar_handles.clear()


def normalize_label_block(lines: list[str]) -> tuple[list[str], list[str]]:
    idx = len(lines)
    while idx > 0:
        parts = [part.strip() for part in lines[idx - 1].split("|")]
        log_type = parts[1] if len(parts) > 1 else ""
        if log_type == "动作" or "决策" in log_type:
            idx -= 1
            continue
        break
    return lines[:idx], lines[idx:]


def extract_main_player(lines: list[str], label_lines: list[str]) -> str | None:
    for line in label_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) >= 3 and (parts[1] == "动作" or "决策" in parts[1]):
            return parts[2]
    return None


def infer_main_player(context_lines: list[str]) -> str | None:
    scores = Counter()
    recent = [line for line in context_lines if adv.safe_float(line.split("|")[0], 0.0) >= 18.0]
    for line in recent:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue
        log_type = parts[1]
        if log_type == "玩家造成伤害" and len(parts) >= 4:
            scores[parts[2]] += 5
            scores[parts[3]] += 3
        elif log_type == "动作" and len(parts) >= 4:
            scores[parts[2]] += 4
        elif log_type == "技能生效" and len(parts) >= 5:
            scores[parts[3]] += 3
            scores[parts[2]] += 1
        elif log_type == "玩家基础信息" and len(parts) >= 16:
            pid = parts[2]
            scores[pid] += 1
            if parts[-1] == "开镜":
                scores[pid] += 1
    return scores.most_common(1)[0][0] if scores else None


def get_team_hero(context_lines: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    team_by_player: dict[str, str] = {}
    hero_by_player: dict[str, str] = {}
    for line in context_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) >= 5 and parts[1] == "游戏开始":
            team_by_player[parts[2]] = parts[3]
            hero_by_player[parts[2]] = parts[4]
    return team_by_player, hero_by_player


def parse_state(parts: list[str]) -> dict:
    return {
        "pid": parts[2],
        "x": adv.safe_float(parts[3]) if len(parts) > 3 else 0.0,
        "y": adv.safe_float(parts[4]) if len(parts) > 4 else 0.0,
        "z": adv.safe_float(parts[5]) if len(parts) > 5 else 0.0,
        "yaw": adv.safe_float(parts[6]) if len(parts) > 6 else 0.0,
        "pitch": adv.safe_float(parts[7]) if len(parts) > 7 else 0.0,
        "vx": adv.safe_float(parts[8]) if len(parts) > 8 else 0.0,
        "vy": adv.safe_float(parts[9]) if len(parts) > 9 else 0.0,
        "vz": adv.safe_float(parts[10]) if len(parts) > 10 else 0.0,
        "fov": adv.safe_float(parts[14]) if len(parts) > 14 else 90.0,
        "visibility": parts[-2] if len(parts) >= 17 else "",
        "scope": parts[-1] if len(parts) >= 16 else "",
    }


def distance(a: dict, b: dict) -> float:
    return math.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 + (a["z"] - b["z"]) ** 2)


def q(v: float, step: float) -> int:
    return int(round(v / step))


def centered_serialize(lines: list[str], main_player: str | None) -> str:
    context_lines, label_lines = normalize_label_block(lines)
    main_player = main_player or extract_main_player(lines, label_lines) or infer_main_player(context_lines)
    team_by_player, hero_by_player = get_team_hero(context_lines)

    latest_state: dict[str, dict] = {}
    recent_lines = [line for line in context_lines if adv.safe_float(line.split("|")[0], 0.0) >= 18.0]
    counts = Counter()
    mp_damage_out = 0
    mp_damage_in = 0
    mp_knock = 0
    mp_down = 0
    mp_actions = Counter()
    mp_skills = Counter()
    recent_events: list[str] = []

    for line in context_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue
        if parts[1] == "玩家基础信息" and len(parts) >= 16:
            latest_state[parts[2]] = parse_state(parts)

    mp_state = latest_state.get(main_player or "", None)
    enemy_neighbors = []
    ally_neighbors = []
    if mp_state is not None:
        mp_team = team_by_player.get(main_player or "", "?")
        for pid, state in latest_state.items():
            if pid == main_player:
                continue
            dist = distance(mp_state, state)
            item = (dist, pid, state)
            if team_by_player.get(pid, "!") == mp_team:
                ally_neighbors.append(item)
            else:
                enemy_neighbors.append(item)
        ally_neighbors.sort(key=lambda x: x[0])
        enemy_neighbors.sort(key=lambda x: x[0])

    output = []
    output.append(f"main_player={main_player or 'unknown'} team={team_by_player.get(main_player or '', '?')} hero={hero_by_player.get(main_player or '', '?')}")

    if mp_state is not None:
        speed = math.sqrt(mp_state["vx"] ** 2 + mp_state["vy"] ** 2 + mp_state["vz"] ** 2)
        output.append(
            "main_state "
            f"pos={q(mp_state['x'],50)}_{q(mp_state['z'],50)} "
            f"speed={q(speed,30)} scope={mp_state['scope'] or '未知'} "
            f"yaw={q(mp_state['yaw'],30)} fov={q(mp_state['fov'],10)}"
        )

    for dist, pid, state in enemy_neighbors[:3]:
        output.append(
            f"enemy pid={pid} team={team_by_player.get(pid,'?')} hero={hero_by_player.get(pid,'?')} "
            f"dist={q(dist,50)} scope={state['scope'] or '未知'} speed={q(math.sqrt(state['vx']**2+state['vy']**2+state['vz']**2),30)}"
        )
    for dist, pid, state in ally_neighbors[:2]:
        output.append(
            f"ally pid={pid} hero={hero_by_player.get(pid,'?')} dist={q(dist,50)} scope={state['scope'] or '未知'}"
        )

    for line in recent_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue
        t = adv.safe_float(parts[0], 0.0)
        log_type = parts[1]
        counts[log_type] += 1
        tag = f"t{int(round(t * 20)):03d}"

        if log_type == "玩家造成伤害" and len(parts) >= 17:
            atk, vic = parts[2], parts[3]
            if atk == main_player:
                mp_damage_out += adv.safe_float(parts[12], 0.0)
                recent_events.append(
                    f"{tag} mp_damage_out target={vic} hpd={q(adv.safe_float(parts[12],0.0),10)} rem={q(adv.safe_float(parts[13],0.0),20)} hit={parts[16]}"
                )
            elif vic == main_player:
                mp_damage_in += adv.safe_float(parts[12], 0.0)
                recent_events.append(
                    f"{tag} mp_damage_in source={atk} hpd={q(adv.safe_float(parts[12],0.0),10)} rem={q(adv.safe_float(parts[13],0.0),20)}"
                )
        elif log_type == "玩家击倒" and len(parts) >= 4:
            if parts[2] == main_player:
                mp_knock += 1
                recent_events.append(f"{tag} mp_knock target={parts[3]}")
            elif parts[3] == main_player:
                mp_down += 1
                recent_events.append(f"{tag} mp_be_knocked source={parts[2]}")
        elif log_type == "玩家死亡" and len(parts) >= 4:
            if parts[2] == main_player:
                recent_events.append(f"{tag} mp_dead cause={parts[3]}")
        elif log_type == "动作" and len(parts) >= 4 and parts[2] == main_player:
            mp_actions[parts[3]] += 1
            recent_events.append(f"{tag} mp_action {parts[3]}")
        elif log_type == "技能生效" and len(parts) >= 5:
            if parts[3] == main_player:
                mp_skills[parts[4]] += 1
                recent_events.append(f"{tag} mp_cast_skill {parts[4]}")
            elif parts[2] == main_player:
                recent_events.append(f"{tag} mp_hit_by_skill {parts[4]}")
        elif log_type == "标点" and len(parts) >= 4 and parts[2] == main_player:
            recent_events.append(f"{tag} mp_ping {parts[3]}")

    output.append(
        f"recent_summary damage_out={q(mp_damage_out,20)} damage_in={q(mp_damage_in,20)} knock={mp_knock} down={mp_down}"
    )
    if mp_actions:
        action_bits = " ".join(f"{k}={v}" for k, v in mp_actions.most_common(4))
        output.append("action_hist " + action_bits)
    if mp_skills:
        skill_bits = " ".join(f"{k}={v}" for k, v in mp_skills.most_common(4))
        output.append("skill_hist " + skill_bits)
    output.extend(recent_events[-48:])
    return "\n".join(output)


class LazyCenteredDataset(Dataset):
    def __init__(
        self,
        samples: list[SampleRef],
        tokenizer,
        max_tokens: int,
        include_labels: bool,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.include_labels = include_labels
        self.store = TarTextStore()
        self.decision_to_id = {label: idx for idx, label in enumerate(ime.DECISION_LABELS)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        lines = self.store.read_lines(sample)
        context_lines, label_lines = normalize_label_block(lines)
        main_player = extract_main_player(lines, label_lines) if self.include_labels else infer_main_player(context_lines)
        text = centered_serialize(lines, main_player)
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


def collate_with_pad(batch: list[dict], pad_id: int):
    return collate(batch, pad_id)


def build_balanced_sampler(labels: list[int], power: float):
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long)).float().clamp_min(1.0)
    class_weights = counts.pow(-power)
    sample_weights = class_weights[torch.tensor(labels, dtype=torch.long)]
    return WeightedRandomSampler(
        weights=sample_weights.tolist(),
        num_samples=len(labels),
        replacement=True,
    )


def make_loader(dataset, batch_size: int, shuffle: bool, pad_id: int, num_workers: int, sampler=None):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        collate_fn=functools.partial(collate_with_pad, pad_id=pad_id),
    )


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


def load_resume_checkpoint(checkpoint_path: str):
    return torch.load(checkpoint_path, map_location="cpu")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_samples = build_train_samples(args.train_tar)
    train_samples, val_samples, stats = split_full_train(all_samples, args.val_per_class, args.seed)
    train_samples = limit_per_class(train_samples, args.train_limit_per_class, args.seed + 11)
    val_samples = limit_per_class(val_samples, args.val_limit_per_class, args.seed + 29)

    resume_checkpoint = None
    if args.resume_checkpoint:
        resume_checkpoint = load_resume_checkpoint(args.resume_checkpoint)
        tokenizer = adv.SimpleTokenizer.from_state_dict(resume_checkpoint["tokenizer_state"])
        max_tokens = int(resume_checkpoint["model_config"]["max_len"])
    else:
        sample_text_source = random.Random(args.seed).sample(
            train_samples,
            min(args.tokenizer_samples, len(train_samples)),
        )
        sample_store = TarTextStore()
        vocab_texts = []
        try:
            for sample in sample_text_source:
                lines = sample_store.read_lines(sample)
                _, label_lines = normalize_label_block(lines)
                main_player = extract_main_player(lines, label_lines)
                vocab_texts.append(centered_serialize(lines, main_player))
        finally:
            sample_store.close()

        tokenizer = adv.SimpleTokenizer.build(
            vocab_texts,
            min_freq=args.min_freq,
            max_vocab_size=args.max_vocab_size,
        )
        max_tokens = args.max_tokens

    train_dataset = LazyCenteredDataset(train_samples, tokenizer, max_tokens, include_labels=True)
    val_dataset = LazyCenteredDataset(val_samples, tokenizer, max_tokens, include_labels=True)
    behavior_train = [adv.KIND_LABELS.index(sample.kind_label) for sample in train_samples]
    decision_train = [ime.DECISION_LABELS.index(ime.KIND_TO_DECISION[sample.kind_label]) for sample in train_samples]
    train_sampler = build_balanced_sampler(behavior_train, args.sampler_power) if args.balanced_sampler else None
    train_loader = make_loader(
        train_dataset,
        args.batch_size,
        True,
        tokenizer.pad_id,
        args.num_workers,
        train_sampler,
    )
    val_loader = make_loader(
        val_dataset,
        args.batch_size,
        False,
        tokenizer.pad_id,
        args.num_workers,
    )

    behavior_weights = ime.make_class_weights(behavior_train, len(adv.KIND_LABELS)).to(args.device)
    decision_weights = ime.make_class_weights(decision_train, len(ime.DECISION_LABELS)).to(args.device)

    if resume_checkpoint:
        model_config = dict(resume_checkpoint["model_config"])
        model = adv.TransformerClassifier(**model_config).to(args.device)
        model.load_state_dict(resume_checkpoint["model_state_dict"])
    else:
        model_config = {
            "vocab_size": tokenizer.vocab_size,
            "num_kind_labels": len(adv.KIND_LABELS),
            "num_action_labels": len(ime.DECISION_LABELS),
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "max_len": max_tokens,
        }
        model = adv.TransformerClassifier(**model_config).to(args.device)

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
        "model_state_dict": best_state,
        "tokenizer_state": tokenizer.state_dict(),
        "model_config": model_config,
        "label_config": {
            "kind_labels": adv.KIND_LABELS,
            "decision_labels": ime.DECISION_LABELS,
            "kind_to_decision": ime.KIND_TO_DECISION,
        },
        "rule_config": {
            "behavior_alpha": best_summary["rule_behavior_alpha"],
            "decision_alpha": best_summary["rule_decision_alpha"],
        },
        "best_epoch_summary": best_summary,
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
    with (output_dir / "full_centered_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)

    if args.test_dir:
        test_samples = build_test_samples(args.test_dir)
        test_dataset = LazyCenteredDataset(test_samples, tokenizer, args.max_tokens, include_labels=False)
        test_loader = make_loader(
            test_dataset,
            args.batch_size,
            False,
            tokenizer.pad_id,
            args.num_workers,
        )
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


    train_dataset.close()
    val_dataset.close()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
