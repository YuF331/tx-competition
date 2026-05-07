from __future__ import annotations

import sys
from pathlib import Path

import torch


CONTEST_ROOT = Path(__file__).resolve().parent

LEGACY_KIND_TO_DECISION = {
    "Action": "avoid",
    "BeingResuce": "avoid",
    "Fire": "combat",
    "Grenade": "combat",
    "Looting": "avoid",
    "SkillStart": "avoid",
}

CURRENT_KIND_TO_DECISION = {
    "Action": "combat",
    "BeingResuce": "avoid",
    "Fire": "combat",
    "Grenade": "combat",
    "Looting": "avoid",
    "SkillStart": "combat",
}


def ensure_contest_on_path() -> None:
    root = str(CONTEST_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def configure_hierarchy_layout(kind_to_decision: dict[str, str]) -> str:
    ensure_contest_on_path()
    import advanced_submit as adv
    import improved_multitask_eval as ime
    import hierarchical_centered_train as hct

    avoid_kind_ids = [adv.KIND_LABELS.index(kind) for kind, decision in kind_to_decision.items() if decision == "avoid"]
    combat_kind_ids = [adv.KIND_LABELS.index(kind) for kind, decision in kind_to_decision.items() if decision == "combat"]

    ime.KIND_TO_DECISION = dict(kind_to_decision)
    ime.AVOID_KIND_IDS = set(avoid_kind_ids)
    ime.COMBAT_KIND_IDS = set(combat_kind_ids)

    hct.AVOID_KINDS = [adv.KIND_LABELS[idx] for idx in avoid_kind_ids]
    hct.COMBAT_KINDS = [adv.KIND_LABELS[idx] for idx in combat_kind_ids]
    hct.AVOID_KIND_IDS = list(avoid_kind_ids)
    hct.COMBAT_KIND_IDS = list(combat_kind_ids)
    hct.AVOID_LOCAL_ID = {kind_id: idx for idx, kind_id in enumerate(hct.AVOID_KIND_IDS)}
    hct.COMBAT_LOCAL_ID = {kind_id: idx for idx, kind_id in enumerate(hct.COMBAT_KIND_IDS)}

    if len(avoid_kind_ids) == 4:
        return "legacy_4avoid_2combat"
    return "current_2avoid_4combat"


def configure_layout_from_checkpoint(checkpoint_path: str) -> str:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    avoid_count = int(checkpoint["model_state_dict"]["avoid_head.weight"].shape[0])
    combat_count = int(checkpoint["model_state_dict"]["combat_head.weight"].shape[0])
    if (avoid_count, combat_count) == (4, 2):
        return configure_hierarchy_layout(LEGACY_KIND_TO_DECISION)
    if (avoid_count, combat_count) == (2, 4):
        return configure_hierarchy_layout(CURRENT_KIND_TO_DECISION)
    raise ValueError(f"Unsupported hierarchy head sizes avoid={avoid_count} combat={combat_count}")


def extract_arg(flag: str) -> str:
    argv = sys.argv[1:]
    for idx, token in enumerate(argv):
        if token == flag and idx + 1 < len(argv):
            return argv[idx + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    raise ValueError(f"Missing required argument {flag}")
