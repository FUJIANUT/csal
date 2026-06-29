"""Adaptive Co-Attention MNER (Zhang et al., AAAI 2018), modernized.

A faithful re-implementation of the adaptive co-attention fusion of
Zhang et al. (2018), "Adaptive Co-Attention Network for Named Entity
Recognition in Tweets", on a backbone-swappable transformer encoder.
This is an INDEPENDENT, published fusion design (distinct from our
gated cross-attention baseline and our caption-bridged ASCG model),
used as an external architectural witness for the backbone-strength
dose-response study: the ONLY component swapped across backbones is the
text encoder; the co-attention + dual-gate fusion is held fixed.

Pipeline per batch:
    text   : AutoModel -> W (B, L, H)        [the swap point]
    image  : ResNet50 conv -> V (B, 49, 2048) -> linear -> (B, 49, H)
    word-guided visual attention:  per token, attend over 49 regions -> vhat
    gated multimodal fusion (GMF):  g = sigmoid(W_g[w; vhat])
                                    m = g * tanh(W_v vhat) + (1-g) * tanh(W_w w)
    filtration gate:                s = sigmoid(W_s[w; m])
                                    u = s * tanh(W_u[w; m])
                                    h = w + u            (residual form)
    label  : gather first-subword positions -> linear -> CRF
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchcrf import CRF
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoModel


class CoAttnMNER(nn.Module):
    def __init__(self, bert_name: str, num_labels: int,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        # text encoder -- the only backbone-swapped component
        self.bert = AutoModel.from_pretrained(bert_name)
        H = self.bert.config.hidden_size

        # image: resnet50 conv map (drop avgpool & fc)
        rn = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.resnet = nn.Sequential(*list(rn.children())[:-2])   # (B, 2048, 7, 7)
        self.img_proj = nn.Linear(2048, H)

        # word-guided visual attention (text Q, image K/V)
        self.word2region = nn.MultiheadAttention(H, num_heads, dropout=dropout,
                                                 batch_first=True)
        # gated multimodal fusion (GMF)
        self.gmf_gate = nn.Sequential(nn.Linear(2 * H, H), nn.Sigmoid())
        self.gmf_v = nn.Linear(H, H)
        self.gmf_w = nn.Linear(H, H)
        # filtration gate
        self.filt_gate = nn.Sequential(nn.Linear(2 * H, H), nn.Sigmoid())
        self.filt_u = nn.Linear(2 * H, H)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(H, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def _emissions(self, input_ids, attention_mask, word_first_mask, images):
        w = self.bert(input_ids=input_ids,
                      attention_mask=attention_mask).last_hidden_state  # (B, L, H)
        B = w.size(0)
        feat = self.resnet(images)                       # (B, 2048, 7, 7)
        v = feat.flatten(2).transpose(1, 2)              # (B, 49, 2048)
        v = self.img_proj(v)                             # (B, 49, H)

        # word-guided visual attention: each token attends over image regions
        vhat, _ = self.word2region(w, v, v, need_weights=False)  # (B, L, H)

        # gated multimodal fusion
        g = self.gmf_gate(torch.cat([w, vhat], dim=-1))          # (B, L, H)
        m = g * torch.tanh(self.gmf_v(vhat)) + (1.0 - g) * torch.tanh(self.gmf_w(w))

        # filtration gate (how much fused signal to keep over pure text)
        s = self.filt_gate(torch.cat([w, m], dim=-1))            # (B, L, H)
        u = s * torch.tanh(self.filt_u(torch.cat([w, m], dim=-1)))
        h = w + u                                                # residual

        h = self.dropout(h)
        logits = self.classifier(h)                              # (B, L, C)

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
