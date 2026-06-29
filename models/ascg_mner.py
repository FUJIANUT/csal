"""ASCG-MNER v1: three-modal MNER with Learnable Similarity Gating (LSG).

Modalities (encoded by a SHARED BERT to save params):
    text     -> (B, Lt, H)
    caption  -> (B, Lc, H)
    image    -> ResNet50 -> (B, 49, H)  [linear-projected]

Learnable Similarity Gate (LSG):
    sim_cos    = cos(pooled_text, pooled_other)
    sim_pearson = pearson(pooled_text, pooled_other)
    g = sigmoid(MLP([sim_cos, sim_pearson]))   # (B,) per modality pair

Cross-attention:
    attn_c = MHA(text, caption)            # text attends to caption
    attn_i = MHA(text, image_regions)      # text attends to image grid
    fused  = text + g_tc * attn_c + g_ti * attn_i

Loss:
    L = -CRF(emissions, labels) + λ_kl * KL(text_dist || fused_dist)
        (KL applied on token-level softmax over labels for semantic
         preservation, mirroring DSE-HOF.)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcrf import CRF
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoModel


def _masked_mean(seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """seq: (B, L, H), mask: (B, L) bool/0-1 -> (B, H)"""
    m = mask.float().unsqueeze(-1)
    return (seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def _pearson(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-row Pearson correlation. x, y: (B, H) -> (B,)"""
    xc = x - x.mean(dim=1, keepdim=True)
    yc = y - y.mean(dim=1, keepdim=True)
    num = (xc * yc).sum(dim=1)
    den = xc.norm(dim=1) * yc.norm(dim=1) + 1e-8
    return num / den


class LSG(nn.Module):
    """Learnable Similarity Gate: maps (cos, pearson) -> gate in [0,1]."""

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_pool: torch.Tensor, y_pool: torch.Tensor) -> torch.Tensor:
        cos = F.cosine_similarity(x_pool, y_pool, dim=-1)         # (B,)
        pcc = _pearson(x_pool, y_pool)                            # (B,)
        feat = torch.stack([cos, pcc], dim=-1)                    # (B, 2)
        return torch.sigmoid(self.mlp(feat)).squeeze(-1)          # (B,)


class _ScalarGate(nn.Module):
    """A single trainable scalar that is sigmoid-projected to [0,1] and
    broadcast over the batch. Replaces LSG to test whether the per-sample
    similarity input matters."""
    def __init__(self):
        super().__init__()
        self.logit = nn.Parameter(torch.tensor(0.0))   # sigmoid(0) = 0.5

    def forward(self, x_pool, y_pool):
        return torch.sigmoid(self.logit).expand(x_pool.size(0))


class _ConstantGate(nn.Module):
    def __init__(self, value: float = 1.0):
        super().__init__()
        self.value = float(value)
    def forward(self, x_pool, y_pool):
        return torch.full((x_pool.size(0),), self.value, device=x_pool.device)


class ASCGMNER(nn.Module):
    def __init__(self, bert_name: str, num_labels: int,
                 num_heads: int = 8, dropout: float = 0.1,
                 share_bert: bool = True, use_caption: bool = True,
                 use_image: bool = True, gate_type: str = "lsg",
                 contrast_dim: int = 128):
        """
        gate_type: "lsg" (default; 2-layer MLP over cosine+Pearson),
                   "scalar" (single trainable sigmoid scalar per modality;
                             diagnostic variant for testing whether LSG
                             reduces to a learned constant),
                   "one" (gate fixed at 1.0; no gating).
        use_image:  if False, drop the image branch entirely.
        share_bert: if False, use a SEPARATE BERT for the caption branch.
        """
        super().__init__()
        assert gate_type in ("lsg", "scalar", "one")
        self.use_caption = use_caption
        self.use_image = use_image
        self.gate_type = gate_type
        self.bert = AutoModel.from_pretrained(bert_name)
        H = self.bert.config.hidden_size
        if use_caption:
            self.cap_bert = self.bert if share_bert else AutoModel.from_pretrained(bert_name)
        else:
            self.cap_bert = None

        if use_image:
            rn = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            self.resnet = nn.Sequential(*list(rn.children())[:-2])
            self.img_proj = nn.Linear(2048, H)
            self.attn_img = nn.MultiheadAttention(H, num_heads, dropout=dropout,
                                                  batch_first=True)
            self.lsg_img = self._build_gate()
        else:
            self.resnet = self.img_proj = self.attn_img = self.lsg_img = None

        if use_caption:
            self.attn_cap = nn.MultiheadAttention(H, num_heads, dropout=dropout,
                                                  batch_first=True)
            self.lsg_cap = self._build_gate()

        # InfoNCE projection heads (used only when lambda_ctr > 0)
        self.proj_text = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, contrast_dim))
        self.proj_cap = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, contrast_dim)) \
            if use_caption else None
        self.proj_img = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, contrast_dim))
        self.log_temperature = nn.Parameter(torch.tensor(0.0))  # learnable τ

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(H, num_labels)
        self.text_classifier = nn.Linear(H, num_labels)  # for KL on text-only branch
        self.crf = CRF(num_labels, batch_first=True)

    def _build_gate(self):
        if self.gate_type == "lsg":
            return LSG()
        if self.gate_type == "scalar":
            return _ScalarGate()
        if self.gate_type == "one":
            return _ConstantGate(1.0)
        raise ValueError(self.gate_type)

    # ---------- helpers ----------
    def _gather_word_emissions(self, logits: torch.Tensor,
                               word_first_mask: torch.Tensor) -> torch.Tensor:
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
        if self.use_image:
            feat = self.resnet(images)                          # (B, 2048, 7, 7)
            img = self.img_proj(feat.flatten(2).transpose(1, 2))  # (B, 49, H)
            img_mask = torch.ones(img.shape[:2], dtype=torch.bool, device=img.device)
        else:
            img = None
            img_mask = None
        return text, cap, img, img_mask

    def _fuse(self, text, cap, cap_mask, img, img_mask, attention_mask):
        text_pool = _masked_mean(text, attention_mask)
        fused = text
        img_pool = cap_pool = None
        if self.use_image:
            img_pool = img.mean(dim=1)
            attn_i, _ = self.attn_img(text, img, img, key_padding_mask=~img_mask)
            g_ti = self.lsg_img(text_pool, img_pool).view(-1, 1, 1)
            fused = fused + g_ti * attn_i
        if self.use_caption:
            attn_c, _ = self.attn_cap(text, cap, cap, key_padding_mask=~cap_mask.bool())
            cap_pool = _masked_mean(cap, cap_mask)
            g_tc = self.lsg_cap(text_pool, cap_pool).view(-1, 1, 1)
            fused = fused + g_tc * attn_c
        return fused, text_pool, cap_pool, img_pool

    def _info_nce(self, anchor_pool, target_pool):
        """Symmetric InfoNCE between anchor and target after projection.

        Both pools: (B, H). Returns scalar loss.
        """
        a = F.normalize(self.proj_text(anchor_pool), dim=-1)
        t_proj_layer = self.proj_cap if target_pool is None or False else None  # placeholder
        return a, t_proj_layer  # not used directly; see _ctr_loss

    def _ctr_loss(self, text_pool, cap_pool, img_pool):
        tau = self.log_temperature.exp().clamp(0.05, 5.0)
        a = F.normalize(self.proj_text(text_pool), dim=-1)             # (B, D)
        losses = []
        targets = torch.arange(a.size(0), device=a.device)
        if cap_pool is not None and self.proj_cap is not None:
            c = F.normalize(self.proj_cap(cap_pool), dim=-1)
            sim = a @ c.t() / tau                                      # (B, B)
            losses.append(F.cross_entropy(sim, targets))
            losses.append(F.cross_entropy(sim.t(), targets))
        if img_pool is not None:
            v = F.normalize(self.proj_img(img_pool), dim=-1)
            sim = a @ v.t() / tau
            losses.append(F.cross_entropy(sim, targets))
            losses.append(F.cross_entropy(sim.t(), targets))
        if not losses:
            return torch.zeros((), device=text_pool.device)
        return torch.stack(losses).mean()

    def _kl_loss(self, text_logits, fused_logits, word_first_mask):
        """KL(softmax(text) || softmax(fused)) at first-subword positions."""
        mask = word_first_mask.bool().unsqueeze(-1)                   # (B, L, 1)
        log_p = F.log_softmax(text_logits, dim=-1)
        log_q = F.log_softmax(fused_logits, dim=-1)
        kl = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
        kl = (kl * mask.squeeze(-1).float()).sum() / mask.sum().clamp(min=1)
        return kl

    # ---------- public API ----------
    def forward(self, input_ids, attention_mask, word_first_mask,
                word_label_ids, word_mask,
                caption_input_ids, caption_attention_mask, images,
                lambda_kl: float = 0.3, lambda_ctr: float = 0.0):
        text, cap, img, img_mask = self._encode(
            input_ids, attention_mask, caption_input_ids,
            caption_attention_mask, images)
        fused, text_pool, cap_pool, img_pool = self._fuse(
            text, cap, caption_attention_mask, img, img_mask, attention_mask)
        fused = self.dropout(fused)
        logits_fused = self.classifier(fused)
        logits_text = self.text_classifier(self.dropout(text))

        emis = self._gather_word_emissions(logits_fused, word_first_mask)
        max_w = emis.size(1)
        labels = word_label_ids[:, :max_w]
        mask = word_mask[:, :max_w].bool()
        crf_loss = -self.crf(emis, labels, mask=mask, reduction="mean")
        kl = self._kl_loss(logits_text, logits_fused, word_first_mask)
        if lambda_ctr > 0:
            ctr = self._ctr_loss(text_pool, cap_pool, img_pool)
        else:
            ctr = torch.zeros((), device=text.device)
        total = crf_loss + lambda_kl * kl + lambda_ctr * ctr
        return total, {
            "crf": float(crf_loss), "kl": float(kl), "ctr": float(ctr),
        }

    @torch.no_grad()
    def decode(self, input_ids, attention_mask, word_first_mask, word_mask,
               caption_input_ids, caption_attention_mask, images):
        text, cap, img, img_mask = self._encode(
            input_ids, attention_mask, caption_input_ids,
            caption_attention_mask, images)
        fused, *_ = self._fuse(
            text, cap, caption_attention_mask, img, img_mask, attention_mask)
        logits = self.classifier(fused)
        emis = self._gather_word_emissions(logits, word_first_mask)
        max_w = emis.size(1)
        return self.crf.decode(emis, mask=word_mask[:, :max_w].bool())
