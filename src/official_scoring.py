from __future__ import annotations

import statistics

import advanced_submit as adv


OFFICIAL_KIND_TO_DECISION = {
    "Action": "combat",
    "BeingResuce": "avoid",
    "Fire": "combat",
    "Grenade": "combat",
    "Looting": "avoid",
    "SkillStart": "combat",
}

DECISION_SCORE_WEIGHT = 0.7
BEHAVIOR_SCORE_WEIGHT = 0.3


def decision_accuracy_from_kinds(pred_kinds: list[str], true_kinds: list[str]) -> float:
    return statistics.fmean(
        1.0 if OFFICIAL_KIND_TO_DECISION[pred] == OFFICIAL_KIND_TO_DECISION[true] else 0.0
        for pred, true in zip(pred_kinds, true_kinds)
    )


def behavior_accuracy_from_kinds(pred_kinds: list[str], true_kinds: list[str]) -> float:
    return statistics.fmean(1.0 if pred == true else 0.0 for pred, true in zip(pred_kinds, true_kinds))


def score_from_kinds(pred_kinds: list[str], true_kinds: list[str]) -> dict:
    decision_acc = decision_accuracy_from_kinds(pred_kinds, true_kinds)
    behavior_acc = behavior_accuracy_from_kinds(pred_kinds, true_kinds)
    return {
        "decision_acc": decision_acc,
        "behavior_acc": behavior_acc,
        "composite_score": DECISION_SCORE_WEIGHT * decision_acc + BEHAVIOR_SCORE_WEIGHT * behavior_acc,
    }


def kind_indices_to_submission_rows(question_ids: list[int], kind_indices: list[int]) -> list[dict]:
    rows = []
    for question_id, kind_idx in zip(question_ids, kind_indices):
        kind = adv.KIND_LABELS[kind_idx]
        rows.append(
            {
                "question_id": question_id,
                "kind": kind,
                "intent": adv.INTENT_TEXT_BY_KIND[kind],
                "action": adv.ACTION_TEXT_BY_KIND[kind],
            }
        )
    return rows
