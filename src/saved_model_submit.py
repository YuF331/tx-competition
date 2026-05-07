from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import advanced_submit as adv
import full_centered_train as fct
import improved_multitask_eval as ime
import rule_postprocess_eval as rpe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="predict with a saved full-centered model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--train-tar", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    tokenizer = adv.SimpleTokenizer.from_state_dict(checkpoint["tokenizer_state"])
    model = adv.TransformerClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, tokenizer, model


def predict_probs(model, dataloader, device: str):
    all_behavior_probs = []
    all_decision_probs = []
    all_raw_texts = []
    all_question_ids = []
    with torch.no_grad():
        for batch in dataloader:
            behavior_logits, decision_logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            all_behavior_probs.append(torch.softmax(behavior_logits, dim=-1).cpu())
            all_decision_probs.append(torch.softmax(decision_logits, dim=-1).cpu())
            all_raw_texts.extend(batch["raw_text"])
            all_question_ids.extend(batch["question_id"])
    return (
        torch.cat(all_behavior_probs, dim=0),
        torch.cat(all_decision_probs, dim=0),
        all_raw_texts,
        all_question_ids,
    )


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint, tokenizer, model = load_model(args.checkpoint, args.device)

    all_train_samples = fct.build_train_samples(args.train_tar)
    _, val_samples, _ = fct.split_full_train(all_train_samples, args.val_per_class, args.seed)
    val_dataset = fct.LazyCenteredDataset(
        val_samples,
        tokenizer,
        checkpoint["model_config"]["max_len"],
        include_labels=True,
    )
    val_loader = fct.make_loader(
        val_dataset,
        args.batch_size,
        False,
        tokenizer.pad_id,
        args.num_workers,
    )

    behavior_probs, decision_probs, raw_texts, _ = predict_probs(model, val_loader, args.device)
    behavior_labels = [adv.KIND_LABELS.index(sample.kind_label) for sample in val_samples]
    decision_labels = [
        ime.DECISION_LABELS.index(ime.KIND_TO_DECISION[sample.kind_label])
        for sample in val_samples
    ]
    behavior_rules, decision_rules = rpe.build_rule_tensors(raw_texts)
    best_rule = rpe.search_best_rule_params(
        behavior_probs,
        decision_probs,
        behavior_rules,
        decision_rules,
        behavior_labels,
        decision_labels,
    )

    test_samples = fct.build_test_samples(args.test_dir)
    test_dataset = fct.LazyCenteredDataset(
        test_samples,
        tokenizer,
        checkpoint["model_config"]["max_len"],
        include_labels=False,
    )
    test_loader = fct.make_loader(
        test_dataset,
        args.batch_size,
        False,
        tokenizer.pad_id,
        args.num_workers,
    )

    behavior_probs, decision_probs, raw_texts, question_ids = predict_probs(model, test_loader, args.device)
    behavior_rules, decision_rules = rpe.build_rule_tensors(raw_texts)
    behavior_probs, decision_probs = rpe.apply_rules(
        behavior_probs,
        decision_probs,
        behavior_rules,
        decision_rules,
        best_rule["behavior_alpha"],
        best_rule["decision_alpha"],
    )
    behavior_probs = ime.gated_behavior_probs(behavior_probs, decision_probs)
    pred_kind_indices = behavior_probs.argmax(dim=-1).tolist()

    adv.save_submission(question_ids, pred_kind_indices, output_dir / "submission.xlsx")
    with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig") as fp:
        fp.write("题目序号,意图决策,动作行为,预测类别\n")
        for qid, kind_idx in zip(question_ids, pred_kind_indices):
            kind = adv.KIND_LABELS[kind_idx]
            fp.write(f"{qid},{adv.INTENT_TEXT_BY_KIND[kind]},{adv.ACTION_TEXT_BY_KIND[kind]},{kind}\n")

    summary = {
        "checkpoint": str(Path(args.checkpoint)),
        "best_rule": best_rule,
        "scoring_formula": "0.7 * decision_accuracy + 0.3 * behavior_accuracy",
    }
    with (output_dir / "submit_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    val_dataset.close()
    test_dataset.close()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
