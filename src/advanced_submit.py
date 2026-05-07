from __future__ import annotations

import argparse
import json
import math
import random
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from openpyxl import Workbook
from torch import nn
from torch.utils.data import DataLoader, Dataset

from game_ai_baseline import SimpleTokenizer, TransformerClassifier


KIND_LABELS = ["Action", "BeingResuce", "Fire", "Grenade", "Looting", "SkillStart"]
ACTION_TEXT_BY_KIND = {
    "Action": "开镜",
    "BeingResuce": "救援",
    "Fire": "开火",
    "Grenade": "丢雷",
    "Looting": "搜物资",
    "SkillStart": "使用技能",
}
# 基于官方评分规则：开镜/开火/使用技能/丢雷为交战，搜物资/救援为避战
INTENT_TEXT_BY_KIND = {
    "Action": "交战",
    "BeingResuce": "避战",
    "Fire": "交战",
    "Grenade": "交战",
    "Looting": "避战",
    "SkillStart": "交战",
}


@dataclass
class Sample:
    sample_id: str
    kind_label: str | None
    source_type: str
    source_path: str
    member_name: str | None = None
    question_id: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="结构化文本化初赛提交脚本")
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--train-per-class", type=int, default=1200)
    parser.add_argument("--val-per-class", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=40000)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=640)
    parser.add_argument("--dropout", type=float, default=0.1)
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


def read_lines(sample: Sample, tar_handles: dict[str, tarfile.TarFile] | None = None) -> list[str]:
    if sample.source_type == "tar":
        handle = tar_handles[sample.source_path] if tar_handles is not None else tarfile.open(sample.source_path, "r")
        try:
            extracted = handle.extractfile(sample.member_name or "")
            if extracted is None:
                return []
            return [line.strip() for line in decode_bytes(extracted.read()).splitlines() if line.strip()]
        finally:
            if tar_handles is None:
                handle.close()
    return [line.strip() for line in Path(sample.source_path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def safe_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def safe_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def normalize_label_block(lines: list[str]) -> tuple[list[str], list[str]]:
    idx = len(lines)
    while idx > 0:
        parts = [part.strip() for part in lines[idx - 1].split("|")]
        log_type = parts[1] if len(parts) > 1 else ""
        if log_type == "动作" or log_type.startswith("（决策）") or log_type.startswith("(决策)"):
            idx -= 1
            continue
        break
    return lines[:idx], lines[idx:]


def extract_team_and_hero(context_lines: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    team_by_player: dict[str, str] = {}
    hero_by_player: dict[str, str] = {}
    for line in context_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) >= 5 and parts[1] == "游戏开始":
            team_by_player[parts[2]] = parts[3]
            hero_by_player[parts[2]] = parts[4]
    return team_by_player, hero_by_player


def compute_salience(context_lines: list[str]) -> Counter:
    salience: Counter = Counter()
    last_time = 20.0
    for line in context_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue
        t = safe_float(parts[0], 20.0)
        last_time = max(last_time, t)

    for line in context_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue
        t = safe_float(parts[0], 0.0)
        recency = 1.0 + max(0.0, t - (last_time - 3.0))
        log_type = parts[1]

        if log_type == "玩家造成伤害" and len(parts) >= 17:
            salience[parts[2]] += 5.0 * recency
            salience[parts[3]] += 4.0 * recency
        elif log_type == "玩家击倒" and len(parts) >= 4:
            salience[parts[2]] += 6.0 * recency
            salience[parts[3]] += 5.0 * recency
        elif log_type == "玩家死亡" and len(parts) >= 5:
            salience[parts[2]] += 6.0 * recency
            if len(parts) >= 9 and parts[8]:
                salience[parts[8]] += 4.0 * recency
        elif log_type == "技能生效" and len(parts) >= 5:
            salience[parts[2]] += 2.0 * recency
            salience[parts[3]] += 2.0 * recency
        elif log_type == "动作" and len(parts) >= 4:
            salience[parts[2]] += 3.5 * recency
        elif log_type == "玩家基础信息" and len(parts) >= 20 and t >= last_time - 1.0:
            pid = parts[2]
            speed = math.sqrt(
                safe_float(parts[8]) ** 2 + safe_float(parts[9]) ** 2 + safe_float(parts[10]) ** 2
            )
            if parts[19] == "开镜":
                salience[pid] += 0.8
            salience[pid] += min(speed / 100.0, 2.0)
    return salience


def build_player_aliases(context_lines: list[str]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    team_by_player, hero_by_player = extract_team_and_hero(context_lines)
    salience = compute_salience(context_lines)
    ranked_players = [player for player, _ in salience.most_common(4)]
    if not ranked_players:
        ranked_players = list(team_by_player.keys())[:4]
    alias_by_player = {player: f"P{idx}" for idx, player in enumerate(ranked_players)}
    return alias_by_player, team_by_player, hero_by_player


def qnum(value: str, step: float = 50.0) -> str:
    return str(int(round(safe_float(value) / step)))


def qspeed(vx: str, vy: str, vz: str) -> str:
    speed = math.sqrt(safe_float(vx) ** 2 + safe_float(vy) ** 2 + safe_float(vz) ** 2)
    return str(int(min(9, round(speed / 30.0))))


def player_name(pid: str, alias_by_player: dict[str, str]) -> str:
    return alias_by_player.get(pid, "PX")


def should_keep_state(time_value: float) -> bool:
    tick = int(round(time_value * 20))
    return tick % 5 == 0 or time_value >= 19.0


def serialize_context(context_lines: list[str]) -> str:
    alias_by_player, team_by_player, hero_by_player = build_player_aliases(context_lines)
    counts = Counter()
    output_lines: list[str] = []

    if alias_by_player:
        header_parts = []
        for pid, alias in sorted(alias_by_player.items(), key=lambda item: item[1]):
            header_parts.append(
                f"{alias}:team={team_by_player.get(pid, '?')}:hero={hero_by_player.get(pid, '?')}"
            )
        output_lines.append("players " + " ".join(header_parts))

    for line in context_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue
        log_type = parts[1]
        counts[log_type] += 1

    output_lines.append(
        "counts "
        + " ".join(
            f"{name}={counts[name]}"
            for name in ["玩家造成伤害", "玩家击倒", "玩家死亡", "技能生效", "动作", "标点", "可搜索的散点物资"]
            if counts[name] > 0
        )
    )

    for line in context_lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue
        t = safe_float(parts[0], 0.0)
        ttoken = f"t{int(round(t * 20)):03d}"
        log_type = parts[1]

        if log_type == "玩家基础信息" and len(parts) >= 20:
            pid = parts[2]
            if pid not in alias_by_player or not should_keep_state(t):
                continue
            output_lines.append(
                " ".join(
                    [
                        ttoken,
                        "state",
                        player_name(pid, alias_by_player),
                        f"team={team_by_player.get(pid, '?')}",
                        f"pos={qnum(parts[3])}_{qnum(parts[5])}",
                        f"speed={qspeed(parts[8], parts[9], parts[10])}",
                        f"scope={parts[19] or '未知'}",
                        f"fov={qnum(parts[15], 10.0)}",
                        f"yaw={qnum(parts[6], 30.0)}",
                        f"vis={parts[18] or '0'}",
                    ]
                )
            )
        elif log_type == "玩家造成伤害" and len(parts) >= 17:
            output_lines.append(
                " ".join(
                    [
                        ttoken,
                        "damage",
                        f"atk={player_name(parts[2], alias_by_player)}",
                        f"vic={player_name(parts[3], alias_by_player)}",
                        f"hpd={qnum(parts[12], 10.0)}",
                        f"rem={qnum(parts[13], 20.0)}",
                        f"armor={qnum(parts[14], 10.0)}",
                        f"down={parts[15] or '0'}",
                        f"hit={parts[16] or '未知'}",
                        f"vis={parts[10] or '0'}",
                    ]
                )
            )
        elif log_type == "玩家击倒" and len(parts) >= 4:
            output_lines.append(
                f"{ttoken} knock atk={player_name(parts[2], alias_by_player)} vic={player_name(parts[3], alias_by_player)}"
            )
        elif log_type == "玩家死亡" and len(parts) >= 5:
            killer = player_name(parts[8], alias_by_player) if len(parts) >= 9 else "PX"
            output_lines.append(
                f"{ttoken} death dead={player_name(parts[2], alias_by_player)} killer={killer} cause={parts[3] or '未知'}"
            )
        elif log_type == "技能生效" and len(parts) >= 5:
            output_lines.append(
                f"{ttoken} skill tgt={player_name(parts[2], alias_by_player)} caster={player_name(parts[3], alias_by_player)} buff={parts[4]}"
            )
        elif log_type == "动作" and len(parts) >= 4:
            output_lines.append(f"{ttoken} act player={player_name(parts[2], alias_by_player)} name={parts[3]}")
        elif log_type == "标点" and len(parts) >= 5:
            output_lines.append(
                f"{ttoken} ping player={player_name(parts[2], alias_by_player)} type={parts[3]} pos={qnum(parts[4])}_{qnum(parts[6]) if len(parts) > 6 else '0'}"
            )
        elif log_type == "可搜索的散点物资" and len(parts) >= 4 and t >= 18.0:
            output_lines.append(f"{ttoken} loot quality={parts[2]} pos={qnum(parts[3])}_{qnum(parts[5]) if len(parts) > 5 else '0'}")

    return "\n".join(output_lines[-180:])


def build_train_samples_from_tar(train_tar: str) -> list[Sample]:
    samples: list[Sample] = []
    with tarfile.open(train_tar, "r") as tar:
        for member in tar:
            if not (member.isfile() and member.name.startswith("classified_samples_") and member.name.endswith(".txt")):
                continue
            parts = member.name.split("/")
            if len(parts) < 3 or parts[1] not in KIND_LABELS:
                continue
            samples.append(
                Sample(
                    sample_id=Path(parts[2]).stem,
                    kind_label=parts[1],
                    source_type="tar",
                    source_path=train_tar,
                    member_name=member.name,
                )
            )
    return samples


def build_test_samples(test_dir: str) -> list[Sample]:
    samples: list[Sample] = []
    for path in sorted(Path(test_dir).glob("*.txt"), key=lambda p: int(p.stem)):
        samples.append(
            Sample(
                sample_id=path.stem,
                kind_label=None,
                source_type="file",
                source_path=str(path),
                question_id=int(path.stem),
            )
        )
    return samples


def stratified_split(samples: list[Sample], train_per_class: int, val_per_class: int, seed: int):
    rng = random.Random(seed)
    buckets: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        buckets[sample.kind_label].append(sample)

    train_samples: list[Sample] = []
    val_samples: list[Sample] = []
    stats = {}
    for kind in KIND_LABELS:
        bucket = list(buckets[kind])
        rng.shuffle(bucket)
        val_take = min(val_per_class, len(bucket))
        train_take = min(train_per_class, max(0, len(bucket) - val_take))
        val_samples.extend(bucket[:val_take])
        train_samples.extend(bucket[val_take : val_take + train_take])
        stats[kind] = {"available": len(bucket), "train": train_take, "val": val_take}
    return train_samples, val_samples, stats


class TextDataset(Dataset):
    def __init__(self, encoded_texts: list[list[int]], labels: list[int] | None, pad_id: int, question_ids: list[int | None]):
        self.encoded_texts = encoded_texts
        self.labels = labels
        self.pad_id = pad_id
        self.question_ids = question_ids

    def __len__(self) -> int:
        return len(self.encoded_texts)

    def __getitem__(self, index: int):
        item = {"input_ids": self.encoded_texts[index], "question_id": self.question_ids[index]}
        if self.labels is not None:
            item["label"] = self.labels[index]
        return item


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


def build_serialized_texts(samples: list[Sample]) -> list[str]:
    texts = []
    tar_handles: dict[str, tarfile.TarFile] = {}
    try:
        for sample in samples:
            if sample.source_type == "tar" and sample.source_path not in tar_handles:
                tar_handles[sample.source_path] = tarfile.open(sample.source_path, "r")
            lines = read_lines(sample, tar_handles if sample.source_type == "tar" else None)
            context_lines, _ = normalize_label_block(lines)
            texts.append(serialize_context(context_lines))
    finally:
        for handle in tar_handles.values():
            handle.close()
    return texts


def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in dataloader:
            logits, _ = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            labels = batch["label"].to(device)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return {"loss": total_loss / max(len(dataloader), 1), "class_acc": correct / max(total, 1)}


def save_submission(question_ids: list[int], kind_indices: list[int], output_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sheet1"
    sheet.append(["题目序号", "意图决策", "动作行为"])
    for qid, kind_idx in zip(question_ids, kind_indices):
        kind = KIND_LABELS[kind_idx]
        sheet.append([qid, INTENT_TEXT_BY_KIND[kind], ACTION_TEXT_BY_KIND[kind]])
    workbook.save(output_path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_train_samples = build_train_samples_from_tar(args.train_tar)
    train_samples, val_samples, stats = stratified_split(
        all_train_samples,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        seed=args.seed,
    )
    test_samples = build_test_samples(args.test_dir)

    train_texts = build_serialized_texts(train_samples)
    val_texts = build_serialized_texts(val_samples)
    test_texts = build_serialized_texts(test_samples)

    tokenizer = SimpleTokenizer.build(
        train_texts,
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size,
    )
    train_ids = [tokenizer.encode(text, max_length=args.max_tokens) for text in train_texts]
    val_ids = [tokenizer.encode(text, max_length=args.max_tokens) for text in val_texts]
    test_ids = [tokenizer.encode(text, max_length=args.max_tokens) for text in test_texts]

    label_to_id = {label: idx for idx, label in enumerate(KIND_LABELS)}
    train_labels = [label_to_id[s.kind_label] for s in train_samples]
    val_labels = [label_to_id[s.kind_label] for s in val_samples]

    train_loader = DataLoader(
        TextDataset(train_ids, train_labels, tokenizer.pad_id, [None] * len(train_ids)),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_id),
    )
    val_loader = DataLoader(
        TextDataset(val_ids, val_labels, tokenizer.pad_id, [None] * len(val_ids)),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_id),
    )
    test_loader = DataLoader(
        TextDataset(test_ids, None, tokenizer.pad_id, [s.question_id for s in test_samples]),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_id),
    )

    model = TransformerClassifier(
        vocab_size=tokenizer.vocab_size,
        num_kind_labels=len(KIND_LABELS),
        num_action_labels=1,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_len=args.max_tokens,
    ).to(args.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_state = None
    best_acc = -1.0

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

        metrics = evaluate(model, val_loader, args.device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = running_loss / max(len(train_loader), 1)
        history.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False))
        if metrics["class_acc"] > best_acc:
            best_acc = metrics["class_acc"]
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    question_ids: list[int] = []
    pred_kind_indices: list[int] = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            logits, _ = model(batch["input_ids"].to(args.device), batch["attention_mask"].to(args.device))
            preds = logits.argmax(dim=-1).cpu().tolist()
            pred_kind_indices.extend(preds)
            question_ids.extend(batch["question_id"])

    save_submission(question_ids, pred_kind_indices, output_dir / "submission.xlsx")

    with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig") as fp:
        fp.write("题目序号,意图决策,动作行为,预测类别\n")
        for qid, kind_idx in zip(question_ids, pred_kind_indices):
            kind = KIND_LABELS[kind_idx]
            fp.write(f"{qid},{INTENT_TEXT_BY_KIND[kind]},{ACTION_TEXT_BY_KIND[kind]},{kind}\n")

    result = {
        "sample_stats": stats,
        "history": history,
        "best_val_class_acc": best_acc,
        "intent_mapping": INTENT_TEXT_BY_KIND,
        "action_mapping": ACTION_TEXT_BY_KIND,
        "test_count": len(question_ids),
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
