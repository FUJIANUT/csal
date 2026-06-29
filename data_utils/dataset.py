"""BERT-tokenized MNER dataset with subword→word alignment."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .conll_reader import MNERSample, read_conll

LABEL_LIST = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC",
              "B-ORG", "I-ORG", "B-MISC", "I-MISC"]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
NUM_LABELS = len(LABEL_LIST)


class MNERDataset(Dataset):
    """Each item: input_ids, attention_mask, word_label_ids, word_first_mask.

    word_first_mask[i]=1 marks the first sub-token of an original word.
    Word-level labels are gathered from those positions during model forward.
    """

    def __init__(self, path, tokenizer, max_seq_len: int = 128, max_words: int = 60):
        self.samples: list[MNERSample] = read_conll(path)
        self.tok = tokenizer
        self.max_seq_len = max_seq_len
        self.max_words = max_words

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        cls, sep = self.tok.cls_token_id, self.tok.sep_token_id
        input_ids = [cls]
        first_pos = []  # positions in input_ids that are the first subtoken of each word
        word_label_ids = []
        for tok, tag in zip(s.tokens, s.tags):
            sub = self.tok.encode(tok, add_special_tokens=False)
            if not sub:
                sub = [self.tok.unk_token_id]
            if len(input_ids) + len(sub) + 1 > self.max_seq_len:
                break
            first_pos.append(len(input_ids))
            input_ids.extend(sub)
            word_label_ids.append(LABEL2ID.get(tag, 0))
            if len(first_pos) >= self.max_words:
                break
        input_ids.append(sep)

        attn = [1] * len(input_ids)
        # pad to max_seq_len
        pad_len = self.max_seq_len - len(input_ids)
        input_ids = input_ids + [0] * pad_len
        attn = attn + [0] * pad_len

        word_first_mask = [0] * self.max_seq_len
        for p in first_pos:
            word_first_mask[p] = 1

        # word-level label tensor padded with 0 (=O); we'll mask via word_count
        word_count = len(word_label_ids)
        wpad = self.max_words - word_count
        word_label_ids = word_label_ids + [0] * wpad

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "word_first_mask": torch.tensor(word_first_mask, dtype=torch.long),
            "word_label_ids": torch.tensor(word_label_ids, dtype=torch.long),
            "word_count": torch.tensor(word_count, dtype=torch.long),
            "img_id": s.img_id,
        }


@dataclass
class BatchOut:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    word_first_mask: torch.Tensor
    word_label_ids: torch.Tensor
    word_mask: torch.Tensor  # (B, max_words) bool, True for valid word positions
    img_ids: list[str]


def collate(batch) -> BatchOut:
    keys = ["input_ids", "attention_mask", "word_first_mask", "word_label_ids"]
    stacked = {k: torch.stack([b[k] for b in batch]) for k in keys}
    word_count = torch.stack([b["word_count"] for b in batch])
    max_w = stacked["word_label_ids"].size(1)
    word_mask = torch.arange(max_w).unsqueeze(0) < word_count.unsqueeze(1)
    return BatchOut(
        input_ids=stacked["input_ids"],
        attention_mask=stacked["attention_mask"],
        word_first_mask=stacked["word_first_mask"],
        word_label_ids=stacked["word_label_ids"],
        word_mask=word_mask,
        img_ids=[b["img_id"] for b in batch],
    )
