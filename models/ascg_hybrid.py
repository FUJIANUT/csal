"""ASCG-Hybrid: ASCG-v1 (LSG-gated cross-attention) + 1 HGAT layer on top.

Pipeline:
    text_h, cap_h, img_h = encoders(.)
    fused1 = text + g_tc * MHA(text, cap) + g_ti * MHA(text, img)        # ASCG-v1 path
    joint  = [fused1 || cap_h || img_h]
    fused2 = HGAT_layer(joint)[:Lt]                                      # one HGAT layer
    logits = classifier(fused2)
    CRF + KL.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcrf import CRF
from torchvision.models import ResNet50_Weights, resnet50
from transformers import BertModel

from .ascg_mner import LSG, _masked_mean
from .ascg_hgat import HGATBlock


class ASCGHybrid(nn.Module):
    def __init__(self, bert_name: str, num_labels: int,
                 num_heads: int = 8, dropout: float = 0.1, share_bert: bool = True):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_name)
        H = self.bert.config.hidden_size
        self.cap_bert = self.bert if share_bert else BertModel.from_pretrained(bert_name)

        rn = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.resnet = nn.Sequential(*list(rn.children())[:-2])
        self.img_proj = nn.Linear(2048, H)

        self.attn_cap = nn.MultiheadAttention(H, num_heads, dropout=dropout, batch_first=True)
        self.attn_img = nn.MultiheadAttention(H, num_heads, dropout=dropout, batch_first=True)
        self.lsg_cap = LSG()
        self.lsg_img = LSG()

        self.hgat = HGATBlock(H, n_heads=num_heads, n_types=3, dropout=dropout)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(H, num_labels)
        self.text_classifier = nn.Linear(H, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def _gather(self, logits, word_first_mask):
        B, _, C = logits.shape
        max_w = max(int(word_first_mask.sum(dim=1).max().item()), 1)
        out = logits.new_zeros((B, max_w, C))
        for i in range(B):
            pos = word_first_mask[i].nonzero(as_tuple=False).squeeze(-1)
            n = pos.size(0)
            if n > 0:
                out[i, :n] = logits[i, pos]
        return out

    def _encode(self, ids, am, cap_ids, cap_am, images):
        text = self.bert(input_ids=ids, attention_mask=am).last_hidden_state
        cap = self.cap_bert(input_ids=cap_ids, attention_mask=cap_am).last_hidden_state
        feat = self.resnet(images)
        img = self.img_proj(feat.flatten(2).transpose(1, 2))
        return text, cap, img

    def _fuse(self, text, cap, cap_mask, img, attention_mask):
        B, Lt, H = text.shape
        Lc = cap.shape[1]; Lr = img.shape[1]
        device = text.device

        # Stage 1: ASCG-v1 LSG-gated cross-attention
        attn_c, _ = self.attn_cap(text, cap, cap, key_padding_mask=~cap_mask.bool())
        attn_i, _ = self.attn_img(text, img, img,
                                  key_padding_mask=torch.zeros(B, Lr, dtype=torch.bool, device=device))
        text_pool = _masked_mean(text, attention_mask)
        cap_pool = _masked_mean(cap, cap_mask)
        img_pool = img.mean(dim=1)
        g_tc = self.lsg_cap(text_pool, cap_pool).view(-1, 1, 1)
        g_ti = self.lsg_img(text_pool, img_pool).view(-1, 1, 1)
        fused1 = text + g_tc * attn_c + g_ti * attn_i

        # Stage 2: one HGAT layer over (fused1 || cap || img)
        joint = torch.cat([fused1, cap, img], dim=1)
        type_ids = torch.cat([
            torch.zeros(B, Lt, dtype=torch.long, device=device),
            torch.ones(B, Lc, dtype=torch.long, device=device),
            torch.full((B, Lr), 2, dtype=torch.long, device=device),
        ], dim=1)
        pad_mask = torch.cat([
            ~attention_mask.bool(),
            ~cap_mask.bool(),
            torch.zeros(B, Lr, dtype=torch.bool, device=device),
        ], dim=1)
        h = self.hgat(joint, type_ids, pad_mask)
        return h[:, :Lt]

    def _kl(self, t_logits, f_logits, wfm):
        m = wfm.bool().unsqueeze(-1)
        log_p = F.log_softmax(t_logits, dim=-1)
        log_q = F.log_softmax(f_logits, dim=-1)
        kl = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
        return (kl * m.squeeze(-1).float()).sum() / m.sum().clamp(min=1)

    def forward(self, ids, am, wfm, wli, wm, cap_ids, cap_am, imgs, lambda_kl=0.3, **_):
        text, cap, img = self._encode(ids, am, cap_ids, cap_am, imgs)
        fused = self._fuse(text, cap, cap_am, img, am)
        fused = self.dropout(fused)
        logits_f = self.classifier(fused)
        logits_t = self.text_classifier(self.dropout(text))
        emis = self._gather(logits_f, wfm)
        max_w = emis.size(1)
        labels = wli[:, :max_w]
        mask = wm[:, :max_w].bool()
        crf = -self.crf(emis, labels, mask=mask, reduction="mean")
        kl = self._kl(logits_t, logits_f, wfm)
        return crf + lambda_kl * kl, {"crf": float(crf), "kl": float(kl)}

    @torch.no_grad()
    def decode(self, ids, am, wfm, wm, cap_ids, cap_am, imgs):
        text, cap, img = self._encode(ids, am, cap_ids, cap_am, imgs)
        fused = self._fuse(text, cap, cap_am, img, am)
        logits = self.classifier(fused)
        emis = self._gather(logits, wfm)
        max_w = emis.size(1)
        return self.crf.decode(emis, mask=wm[:, :max_w].bool())
