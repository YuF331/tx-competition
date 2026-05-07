from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from openpyxl import Workbook

from game_ai_baseline import (
    ACTION_NONE_TOKEN,
    INTENT_TEXT_BY_KIND,
    GameLogDataset,
    SimpleTokenizer,
    TransformerClassifier,
    build_test_samples,
    create_dataloader,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="游戏日志基础版 Transformer 预测脚本")
    parser.add_argument("--checkpoint", type=str, required=True, help="train.py 产出的 best_model.pt")
    parser.add_argument("--test-dir", type=str, required=True, help="测试1000题目录")
    parser.add_argument("--output-dir", type=str, required=True, help="预测结果输出目录")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def save_submission(rows, output_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sheet1"
    sheet.append(["题目序号", "意图决策", "动作行为"])
    for row in rows:
        sheet.append([row["question_id"], row["intent"], row["action"]])
    workbook.save(output_path)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    tokenizer = SimpleTokenizer.from_state_dict(checkpoint["tokenizer"])
    kind_labels = checkpoint["kind_labels"]
    action_labels = checkpoint["action_labels"]
    kind_to_id = {label: idx for idx, label in enumerate(kind_labels)}
    action_to_id = {label: idx for idx, label in enumerate(action_labels)}

    model = TransformerClassifier(
        vocab_size=tokenizer.vocab_size,
        num_kind_labels=len(kind_labels),
        num_action_labels=len(action_labels),
        d_model=checkpoint["config"]["d_model"],
        nhead=checkpoint["config"]["nhead"],
        num_layers=checkpoint["config"]["num_layers"],
        dim_feedforward=checkpoint["config"]["dim_feedforward"],
        dropout=checkpoint["config"]["dropout"],
        max_len=checkpoint["config"]["max_tokens"],
    ).to(args.device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    test_samples = build_test_samples(args.test_dir)
    dataset = GameLogDataset(
        test_samples,
        tokenizer=tokenizer,
        kind_to_id=kind_to_id,
        action_to_id=action_to_id,
        max_lines=checkpoint["config"]["max_lines"],
        max_tokens=checkpoint["config"]["max_tokens"],
        include_targets=False,
    )
    dataloader = create_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    action_by_id = {idx: label for idx, label in enumerate(action_labels)}
    predictions = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            kind_logits, action_logits = model(input_ids, attention_mask)

            kind_preds = kind_logits.argmax(dim=-1).cpu().tolist()
            action_preds = action_logits.argmax(dim=-1).cpu().tolist()

            for question_id, sample_id, kind_idx, action_idx in zip(
                batch["question_id"],
                batch["sample_id"],
                kind_preds,
                action_preds,
            ):
                kind_label = kind_labels[kind_idx]
                action_label = action_by_id[action_idx]
                predictions.append(
                    {
                        "question_id": question_id if question_id is not None else sample_id,
                        "sample_id": sample_id,
                        "kind_label": kind_label,
                        "intent": INTENT_TEXT_BY_KIND.get(kind_label, ""),
                        "action": "" if action_label == ACTION_NONE_TOKEN or kind_label != "Action" else action_label,
                    }
                )

    predictions.sort(key=lambda row: int(row["question_id"]) if str(row["question_id"]).isdigit() else row["question_id"])

    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["question_id", "sample_id", "kind_label", "intent", "action"],
        )
        writer.writeheader()
        writer.writerows(predictions)

    save_submission(predictions, output_dir / "submission.xlsx")


if __name__ == "__main__":
    main()
