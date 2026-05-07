from __future__ import annotations

import random
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Dataset


KIND_LABELS = [
    "Action",
    "BeingResuce",
    "Fire",
    "Grenade",
    "Looting",
    "SkillStart",
]

INTENT_TEXT_BY_KIND = {
    "BeingResuce": "（决策）救援",
    "Fire": "（决策）开火",
    "Grenade": "（决策）丢雷",
    "Looting": "（决策）搜",
    "SkillStart": "（决策）放技能",
}

ACTION_NONE_TOKEN = "<NONE>"

TRAIN_MEMBER_PATTERN = re.compile(
    r"^classified_samples_\d+/(?P<kind>[^/]+)/(?P<name>[^/]+\.txt)$"
)


@dataclass
class SampleRef:
    sample_id: str
    source_path: str
    source_type: str
    kind_label: str | None = None
    member_name: str | None = None
    action_label: str | None = None
    question_id: int | None = None


def read_text_bytes(raw_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def clean_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def read_sample_lines(sample: SampleRef, tar_handle: tarfile.TarFile | None = None) -> list[str]:
    if sample.source_type == "tar":
        active_tar = tar_handle or tarfile.open(sample.source_path, "r")
        try:
            extracted = active_tar.extractfile(sample.member_name or "")
            if extracted is None:
                raise FileNotFoundError(f"无法读取 tar 成员: {sample.member_name}")
            return clean_lines(read_text_bytes(extracted.read()))
        finally:
            if tar_handle is None:
                active_tar.close()

    return clean_lines(read_text_bytes(Path(sample.source_path).read_bytes()))


def get_input_lines(lines: Sequence[str], has_label_line: bool) -> list[str]:
    if not has_label_line or not lines:
        return list(lines)
    return list(lines[:-1])


def extract_action_label(lines: Sequence[str]) -> str:
    if not lines:
        return ACTION_NONE_TOKEN
    parts = [part.strip() for part in lines[-1].split("|")]
    if len(parts) >= 4 and parts[1] == "动作":
        return parts[3] or ACTION_NONE_TOKEN
    return ACTION_NONE_TOKEN


def build_model_text(lines: Sequence[str], max_lines: int) -> str:
    sliced = lines[-max_lines:] if max_lines > 0 else list(lines)
    return "\n".join(sliced)


def build_train_samples_from_tar(tar_path: str | Path) -> list[SampleRef]:
    tar_path = str(tar_path)
    samples: list[SampleRef] = []
    with tarfile.open(tar_path, "r") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            match = TRAIN_MEMBER_PATTERN.match(member.name)
            if not match:
                continue
            kind = match.group("kind")
            if kind not in KIND_LABELS:
                continue
            samples.append(
                SampleRef(
                    sample_id=Path(match.group("name")).stem,
                    source_path=tar_path,
                    source_type="tar",
                    kind_label=kind,
                    member_name=member.name,
                )
            )
    return samples


def build_train_samples_from_dir(root_dir: str | Path) -> list[SampleRef]:
    root = Path(root_dir)
    samples: list[SampleRef] = []
    for file_path in root.rglob("*.txt"):
        kind = next((part for part in file_path.parts if part in KIND_LABELS), None)
        if kind is None:
            continue
        samples.append(
            SampleRef(
                sample_id=file_path.stem,
                source_path=str(file_path),
                source_type="file",
                kind_label=kind,
            )
        )
    return samples


def build_test_samples(test_dir: str | Path) -> list[SampleRef]:
    test_root = Path(test_dir)
    samples: list[SampleRef] = []
    for file_path in sorted(
        test_root.glob("*.txt"),
        key=lambda path: int(path.stem) if path.stem.isdigit() else path.stem,
    ):
        samples.append(
            SampleRef(
                sample_id=file_path.stem,
                source_path=str(file_path),
                source_type="file",
                question_id=int(file_path.stem) if file_path.stem.isdigit() else None,
            )
        )
    return samples


def populate_action_labels(samples: Sequence[SampleRef]) -> list[str]:
    action_labels = {ACTION_NONE_TOKEN}
    tar_cache: dict[str, tarfile.TarFile] = {}
    try:
        for sample in samples:
            if sample.kind_label != "Action":
                sample.action_label = ACTION_NONE_TOKEN
                continue
            tar_handle = None
            if sample.source_type == "tar":
                tar_handle = tar_cache.setdefault(sample.source_path, tarfile.open(sample.source_path, "r"))
            lines = read_sample_lines(sample, tar_handle=tar_handle)
            sample.action_label = extract_action_label(lines)
            action_labels.add(sample.action_label)
    finally:
        for tar_handle in tar_cache.values():
            tar_handle.close()
    return sorted(action_labels)


def build_vocab_texts(
    samples: Sequence[SampleRef],
    max_lines: int,
    limit: int | None = None,
    seed: int = 42,
) -> list[str]:
    pool = list(samples)
    random.Random(seed).shuffle(pool)
    if limit is not None:
        pool = pool[:limit]

    texts: list[str] = []
    tar_cache: dict[str, tarfile.TarFile] = {}
    try:
        for sample in pool:
            tar_handle = None
            if sample.source_type == "tar":
                tar_handle = tar_cache.setdefault(sample.source_path, tarfile.open(sample.source_path, "r"))
            lines = read_sample_lines(sample, tar_handle=tar_handle)
            texts.append(build_model_text(get_input_lines(lines, has_label_line=True), max_lines=max_lines))
    finally:
        for tar_handle in tar_cache.values():
            tar_handle.close()
    return texts


class GameLogDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[SampleRef],
        tokenizer,
        kind_to_id: dict[str, int],
        action_to_id: dict[str, int],
        max_lines: int,
        max_tokens: int,
        include_targets: bool,
    ) -> None:
        self.samples = list(samples)
        self.tokenizer = tokenizer
        self.kind_to_id = kind_to_id
        self.action_to_id = action_to_id
        self.max_lines = max_lines
        self.max_tokens = max_tokens
        self.include_targets = include_targets
        self._tar_handles: dict[str, tarfile.TarFile] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _get_tar_handle(self, tar_path: str) -> tarfile.TarFile:
        handle = self._tar_handles.get(tar_path)
        if handle is None:
            handle = tarfile.open(tar_path, "r")
            self._tar_handles[tar_path] = handle
        return handle

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        tar_handle = self._get_tar_handle(sample.source_path) if sample.source_type == "tar" else None
        lines = read_sample_lines(sample, tar_handle=tar_handle)
        input_lines = get_input_lines(lines, has_label_line=self.include_targets)
        input_ids = self.tokenizer.encode(
            build_model_text(input_lines, max_lines=self.max_lines),
            max_length=self.max_tokens,
        )

        item = {
            "input_ids": input_ids,
            "sample_id": sample.sample_id,
            "question_id": sample.question_id,
        }

        if self.include_targets:
            item["kind_id"] = self.kind_to_id[sample.kind_label]
            item["action_id"] = (
                self.action_to_id[sample.action_label or ACTION_NONE_TOKEN]
                if sample.kind_label == "Action"
                else -100
            )

        return item

    def close(self) -> None:
        for handle in self._tar_handles.values():
            handle.close()
        self._tar_handles.clear()

    def __del__(self) -> None:
        self.close()


def collate_batch(batch: Sequence[dict], pad_id: int) -> dict[str, torch.Tensor | list]:
    max_length = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    attention_mask = []
    for item in batch:
        token_ids = item["input_ids"]
        padding = [pad_id] * (max_length - len(token_ids))
        input_ids.append(token_ids + padding)
        attention_mask.append([1] * len(token_ids) + [0] * len(padding))

    collated: dict[str, torch.Tensor | list] = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.bool),
        "sample_id": [item["sample_id"] for item in batch],
        "question_id": [item["question_id"] for item in batch],
    }

    if "kind_id" in batch[0]:
        collated["kind_id"] = torch.tensor([item["kind_id"] for item in batch], dtype=torch.long)
        collated["action_id"] = torch.tensor([item["action_id"] for item in batch], dtype=torch.long)

    return collated


def create_dataloader(
    dataset: GameLogDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_batch(batch, pad_id=dataset.tokenizer.pad_id),
    )
