"""BERT + linear + CRF baseline for MNER."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchcrf import CRF
from transformers import AutoModel


class BertCRF(nn.Module):
    def __init__(self, bert_name: str, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_name)
        h = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(h, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def _emissions(self, input_ids, attention_mask, word_first_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.dropout(out.last_hidden_state)        # (B, L, H)
        logits = self.classifier(seq)                    # (B, L, C)

        B, L, C = logits.shape
        max_w = word_first_mask.sum(dim=1).max().item()
        max_w = max(int(max_w), 1)
        word_emis = logits.new_zeros((B, max_w, C))
        for i in range(B):
            pos = word_first_mask[i].nonzero(as_tuple=False).squeeze(-1)
            n = pos.size(0)
            if n > 0:
                word_emis[i, :n] = logits[i, pos]
        return word_emis  # (B, max_w, C)

    def forward(self, input_ids, attention_mask, word_first_mask,
                word_label_ids, word_mask):
        emis = self._emissions(input_ids, attention_mask, word_first_mask)
        # CRF wants mask[:,0] == 1 for every batch item; ensure that's the case.
        # Since each tweet has at least one word, word_mask[:,0] is always True.
        max_w = emis.size(1)
        labels = word_label_ids[:, :max_w]
        mask = word_mask[:, :max_w].bool()
        log_lik = self.crf(emis, labels, mask=mask, reduction="mean")
        return -log_lik

    @torch.no_grad()
    def decode(self, input_ids, attention_mask, word_first_mask, word_mask):
        emis = self._emissions(input_ids, attention_mask, word_first_mask)
        max_w = emis.size(1)
        mask = word_mask[:, :max_w].bool()
        return self.crf.decode(emis, mask=mask)  # list of list[int]
