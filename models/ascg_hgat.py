"""ASCG-HGAT (v3): Heterogeneous-graph attention over Word + Caption + Region nodes.

All three modalities are projected into one shared space and concatenated into a
single token sequence with per-token *type* embeddings (0=word, 1=cap, 2=region).
Two transformer blocks then perform self-attention over the joint sequence,
allowing every node to attend to every other node, weighted by both content and
type. After propagation, the word-position outputs are gathered and fed to the
CRF.

Key differences vs ASCG v1:
  - Cross-attention layers (text→cap, text→img) are replaced by joint
    heterogeneous self-attention.
  - LSG modality-level gates are dropped; instead the model learns per-node-pair
    attention weights, naturally giving fine-grained control.
  - KL constraint between text-only and HGAT-fused logits is kept for semantic
    preservation (matches DSE-HOF idea).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcrf import CRF
from torchvision.models import ResNet50_Weights, resnet50
from transformers import BertModel


class HGATBlock(nn.Module):
    """One transformer block with additive type embedding (heterogeneous)."""

    def __init__(self, dim: int, n_heads: int = 8, n_types: int = 3,
                 ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.type_emb = nn.Embedding(n_types, dim)
        nn.init.normal_(self.type_emb.weight, std=0.02)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout,
                                          batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_mult * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * dim, dim),
        )
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, type_ids: torch.Tensor,
                key_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = x + self.type_emb(type_ids)
        a, _ = self.attn(h, h, h, key_padding_mask=key_pad_mask, need_weights=False)
        x = self.ln1(x + self.drop(a))
        f = self.ff(x)
        x = self.ln2(x + self.drop(f))
        return x


class ASCGHGAT(nn.Module):
    """ASCG with heterogeneous graph attention fusion."""

    def __init__(self, bert_name: str, num_labels: int,
                 n_hgat_layers: int = 2, n_heads: int = 8,
                 dropout: float = 0.1, share_bert: bool = True,
                 use_caption: bool = True):
        super().__init__()
        self.use_caption = use_caption
        self.bert = BertModel.from_pretrained(bert_name)
        H = self.bert.config.hidden_size
        if use_caption:
            self.cap_bert = self.bert if share_bert else BertModel.from_pretrained(bert_name)
        else:
            self.cap_bert = None

        rn = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.resnet = nn.Sequential(*list(rn.children())[:-2])
        self.img_proj = nn.Linear(2048, H)

        n_types = 3 if use_caption else 2
        self.hgat = nn.ModuleList([
            HGATBlock(H, n_heads=n_heads, n_types=n_types, dropout=dropout)
            for _ in range(n_hgat_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(H, num_labels)
        self.text_classifier = nn.Linear(H, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    # ---------- helpers ----------
    def _gather_word_emissions(self, logits, word_first_mask):
        B, _, C = logits.shape
        max_w = int(word_first_mask.sum(dim=1).max().item())
        max_w = max(max_w, 1)
        out = logits.new_zeros((B, max_w, C))
        for i in range(B):
            pos = word_first_mask[i].nonzero(as_tuple=False).squeeze(-1)
            n = pos.size(0)
            if n > 0:
                out[i, :n] = logits[i, pos]
        return out

    def _encode(self, input_ids, attention_mask, caption_ids, caption_mask, images):
        text = self.bert(input_ids=input_ids,
                         attention_mask=attention_mask).last_hidden_state
        if self.use_caption:
            cap = self.cap_bert(input_ids=caption_ids,
                                attention_mask=caption_mask).last_hidden_state
        else:
            cap = None
        feat = self.resnet(images)
        img = self.img_proj(feat.flatten(2).transpose(1, 2))   # (B, 49, H)
        return text, cap, img

    def _hgat_fuse(self, text, cap, cap_mask, img, attention_mask):
        """Joint self-attention over (text || cap || img) tokens.

        Returns the propagated text-position output (same shape as text).
        """
        B, Lt, H = text.shape
        Lr = img.shape[1]
        device = text.device

        chunks = [text]
        type_ids_chunks = [torch.zeros(B, Lt, dtype=torch.long, device=device)]
        pad_mask_chunks = [~attention_mask.bool()]

        if self.use_caption and cap is not None:
            Lc = cap.shape[1]
            chunks.append(cap)
            type_ids_chunks.append(torch.ones(B, Lc, dtype=torch.long, device=device))
            pad_mask_chunks.append(~cap_mask.bool())

        chunks.append(img)
        img_type = 2 if self.use_caption else 1
        type_ids_chunks.append(torch.full((B, Lr), img_type,
                                          dtype=torch.long, device=device))
        pad_mask_chunks.append(torch.zeros(B, Lr, dtype=torch.bool, device=device))

        joint = torch.cat(chunks, dim=1)
        type_ids = torch.cat(type_ids_chunks, dim=1)
        pad_mask = torch.cat(pad_mask_chunks, dim=1)

        h = joint
        for blk in self.hgat:
            h = blk(h, type_ids, pad_mask)
        return h[:, :Lt]                                       # text-position outputs

    def _kl_loss(self, text_logits, fused_logits, word_first_mask):
        mask = word_first_mask.bool().unsqueeze(-1)
        log_p = F.log_softmax(text_logits, dim=-1)
        log_q = F.log_softmax(fused_logits, dim=-1)
        kl = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
        kl = (kl * mask.squeeze(-1).float()).sum() / mask.sum().clamp(min=1)
        return kl

    def forward(self, input_ids, attention_mask, word_first_mask,
                word_label_ids, word_mask,
                caption_input_ids, caption_attention_mask, images,
                lambda_kl: float = 0.3):
        text, cap, img = self._encode(input_ids, attention_mask,
                                      caption_input_ids, caption_attention_mask, images)
        fused = self._hgat_fuse(text, cap, caption_attention_mask, img, attention_mask)
        fused = self.dropout(fused)
        logits_fused = self.classifier(fused)
        logits_text = self.text_classifier(self.dropout(text))

        emis = self._gather_word_emissions(logits_fused, word_first_mask)
        max_w = emis.size(1)
        labels = word_label_ids[:, :max_w]
        mask = word_mask[:, :max_w].bool()
        crf_loss = -self.crf(emis, labels, mask=mask, reduction="mean")
        kl = self._kl_loss(logits_text, logits_fused, word_first_mask)
        return crf_loss + lambda_kl * kl, {
            "crf": float(crf_loss), "kl": float(kl),
        }

    @torch.no_grad()
    def decode(self, input_ids, attention_mask, word_first_mask, word_mask,
               caption_input_ids, caption_attention_mask, images):
        text, cap, img = self._encode(input_ids, attention_mask,
                                      caption_input_ids, caption_attention_mask, images)
        fused = self._hgat_fuse(text, cap, caption_attention_mask, img, attention_mask)
        logits = self.classifier(fused)
        emis = self._gather_word_emissions(logits, word_first_mask)
        max_w = emis.size(1)
        return self.crf.decode(emis, mask=word_mask[:, :max_w].bool())
