"""Multimodal MNER dataset with text + image + caption."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from .multimodal_dataset import (
    DEFAULT_TF, MMBatchOut, MultimodalMNERDataset, mm_collate,
)


def _load_caption_index(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out = {}
    with open(path) as f:
        for line in f:
            try:
                obj = json.loads(line)
                out[obj["img_id"]] = obj.get("caption", "")
            except Exception:
                continue
    return out


class MMCaptionDataset(MultimodalMNERDataset):
    def __init__(self, path, tokenizer, image_root, caption_path,
                 max_seq_len=128, max_words=60, max_caption_len=32,
                 image_transform=DEFAULT_TF, fallback_caption="a photo"):
        super().__init__(path, tokenizer, image_root, max_seq_len, max_words,
                         image_transform)
        self.cap_index = _load_caption_index(Path(caption_path))
        self.max_caption_len = max_caption_len
        self.fallback = fallback_caption

    def _encode_caption(self, img_id: str):
        text = self.cap_index.get(img_id, self.fallback) or self.fallback
        enc = self.tok(text, padding="max_length", truncation=True,
                       max_length=self.max_caption_len, return_tensors="pt")
        return enc["input_ids"][0], enc["attention_mask"][0]

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        cid, cam = self._encode_caption(item["img_id"])
        item["caption_input_ids"] = cid
        item["caption_attention_mask"] = cam
        return item


@dataclass
class MM3BatchOut(MMBatchOut):
    caption_input_ids: torch.Tensor = None
    caption_attention_mask: torch.Tensor = None


def mm3_collate(batch) -> MM3BatchOut:
    base = mm_collate(batch)
    cap_ids = torch.stack([b["caption_input_ids"] for b in batch])
    cap_am = torch.stack([b["caption_attention_mask"] for b in batch])
    return MM3BatchOut(
        input_ids=base.input_ids,
        attention_mask=base.attention_mask,
        word_first_mask=base.word_first_mask,
        word_label_ids=base.word_label_ids,
        word_mask=base.word_mask,
        images=base.images,
        img_ids=base.img_ids,
        caption_input_ids=cap_ids,
        caption_attention_mask=cap_am,
    )
