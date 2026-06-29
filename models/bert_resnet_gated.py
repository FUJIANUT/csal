"""BERT + ResNet-50 + cross-attention + gated fusion + CRF (multimodal MNER baseline).

Pipeline per batch:
    text  : BERT  -> (B, L, H)
    image : ResNet50 last conv -> (B, 49, 2048) -> linear -> (B, 49, H)
    fuse  : multi-head cross-attn (text Q, image K/V) -> (B, L, H)
            gate g = sigmoid(W [text || attn]); h = text + g * attn
    label : gather first-subword positions -> linear -> CRF
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchcrf import CRF
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoModel


class BertResNetGated(nn.Module):
    def __init__(self, bert_name: str, num_labels: int,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        # text
        self.bert = AutoModel.from_pretrained(bert_name)
        H = self.bert.config.hidden_size

        # image: resnet50 up to layer4 (drop avgpool & fc)
        rn = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.resnet = nn.Sequential(*list(rn.children())[:-2])  # -> (B, 2048, 7, 7)
        self.img_proj = nn.Linear(2048, H)

        # cross-attention + gate
        self.cross_attn = nn.MultiheadAttention(H, num_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(2 * H, H), nn.Sigmoid())

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(H, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def _emissions(self, input_ids, attention_mask, word_first_mask, images):
        text = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        feat = self.resnet(images)                       # (B, 2048, 7, 7)
        B = feat.size(0)
        img = feat.flatten(2).transpose(1, 2)            # (B, 49, 2048)
        img = self.img_proj(img)                         # (B, 49, H)

        attn_out, _ = self.cross_attn(text, img, img,
                                      key_padding_mask=None, need_weights=False)
        g = self.gate(torch.cat([text, attn_out], dim=-1))   # (B, L, H)
        fused = text + g * attn_out
        fused = self.dropout(fused)
        logits = self.classifier(fused)                  # (B, L, C)

        max_w = int(word_first_mask.sum(dim=1).max().item())
        max_w = max(max_w, 1)
        word_emis = logits.new_zeros((B, max_w, logits.size(-1)))
        for i in range(B):
            pos = word_first_mask[i].nonzero(as_tuple=False).squeeze(-1)
            n = pos.size(0)
            if n > 0:
                word_emis[i, :n] = logits[i, pos]
        return word_emis

    def forward(self, input_ids, attention_mask, word_first_mask,
                word_label_ids, word_mask, images):
        emis = self._emissions(input_ids, attention_mask, word_first_mask, images)
        max_w = emis.size(1)
        labels = word_label_ids[:, :max_w]
        mask = word_mask[:, :max_w].bool()
        return -self.crf(emis, labels, mask=mask, reduction="mean")

    @torch.no_grad()
    def decode(self, input_ids, attention_mask, word_first_mask, word_mask, images):
        emis = self._emissions(input_ids, attention_mask, word_first_mask, images)
        max_w = emis.size(1)
        mask = word_mask[:, :max_w].bool()
        return self.crf.decode(emis, mask=mask)
