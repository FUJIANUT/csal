"""Multimodal MNER dataset: text + image."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from .dataset import LABEL2ID, MNERDataset, collate as text_collate

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class MultimodalMNERDataset(MNERDataset):
    def __init__(self, path, tokenizer, image_root, max_seq_len=128, max_words=60,
                 image_transform=DEFAULT_TF):
        super().__init__(path, tokenizer, max_seq_len, max_words)
        self.image_root = Path(image_root)
        self.tf = image_transform
        # blank fallback (matches DSE-HOF's missing-image strategy)
        self._blank = torch.zeros(3, 224, 224)

    def _load_image(self, img_id: str) -> torch.Tensor:
        for ext in (".jpg", ".jpeg", ".png", ".gif"):
            p = self.image_root / f"{img_id}{ext}"
            if p.exists():
                try:
                    return self.tf(Image.open(p).convert("RGB"))
                except Exception:
                    return self._blank
        return self._blank

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item["image"] = self._load_image(item["img_id"])
        return item


@dataclass
class MMBatchOut:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    word_first_mask: torch.Tensor
    word_label_ids: torch.Tensor
    word_mask: torch.Tensor
    images: torch.Tensor
    img_ids: list[str]


def mm_collate(batch) -> MMBatchOut:
    base = text_collate(batch)
    images = torch.stack([b["image"] for b in batch])
    return MMBatchOut(
        input_ids=base.input_ids,
        attention_mask=base.attention_mask,
        word_first_mask=base.word_first_mask,
        word_label_ids=base.word_label_ids,
        word_mask=base.word_mask,
        images=images,
        img_ids=base.img_ids,
    )
