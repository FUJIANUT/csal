"""Empirical analysis of the Learnable Similarity Gate (LSG).

Outputs (all to results/gates/):
    {dataset}_gates.csv   : per-sample (img_id, g_cap, g_img, cap_len, tweet_len,
                            cap_tweet_overlap, clip_cos, has_caption_fallback)
    {dataset}_constant_gate.txt: counterfactual: replace LSG with constant means
                            and re-evaluate test F1.
Usage: python scripts/lsg_analysis.py --dataset twitter2017 --gpu 0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from seqeval.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_utils.dataset import ID2LABEL, NUM_LABELS  # noqa: E402
from data_utils.mm_caption_dataset import MMCaptionDataset, mm3_collate  # noqa: E402
from models.ascg_mner import ASCGMNER  # noqa: E402

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


@torch.no_grad()
def collect_gates(model, loader, device):
    """Run inference and capture g_cap, g_img per sample."""
    rows = []
    pred_seqs, gold_seqs = [], []
    for b in loader:
        ids = b.input_ids.to(device); am = b.attention_mask.to(device)
        wfm = b.word_first_mask.to(device); wm = b.word_mask.to(device)
        cid = b.caption_input_ids.to(device); cam = b.caption_attention_mask.to(device)
        imgs = b.images.to(device)

        # Replicate the model's encode + fuse but capture LSG outputs
        text, cap, img, img_mask = model._encode(ids, am, cid, cam, imgs)
        # Pools (mirroring _fuse)
        from models.ascg_mner import _masked_mean
        text_pool = _masked_mean(text, am)
        img_pool = img.mean(dim=1)
        cap_pool = _masked_mean(cap, cam)
        g_tc = model.lsg_cap(text_pool, cap_pool)   # (B,)
        g_ti = model.lsg_img(text_pool, img_pool)   # (B,)

        # Decode for F1 (use the standard path)
        preds = model.decode(ids, am, wfm, wm, cid, cam, imgs)
        for i, ps in enumerate(preds):
            n = int(b.word_mask[i].sum().item())
            pred_seqs.append([ID2LABEL[t] for t in ps[:n]])
            gold_seqs.append([ID2LABEL[t] for t in b.word_label_ids[i, :n].tolist()])
            rows.append({
                "img_id": b.img_ids[i],
                "g_cap": float(g_tc[i].cpu()),
                "g_img": float(g_ti[i].cpu()),
            })
    return rows, pred_seqs, gold_seqs


@torch.no_grad()
def compute_clip_similarity(img_paths, captions_or_texts, clip_model, clip_processor,
                            device, fallback="a photo"):
    """Pre-compute CLIP image-text cosine similarity for each (img, text) pair."""
    sims = []
    bs = 16
    for i in range(0, len(img_paths), bs):
        batch_imgs, batch_texts, batch_idx = [], [], []
        for j in range(i, min(i + bs, len(img_paths))):
            try:
                batch_imgs.append(Image.open(img_paths[j]).convert("RGB"))
                batch_texts.append(captions_or_texts[j] or fallback)
                batch_idx.append(j)
            except Exception:
                sims.append((j, float("nan")))
        if not batch_imgs:
            continue
        enc = clip_processor(images=batch_imgs, text=batch_texts,
                             return_tensors="pt", padding=True, truncation=True).to(device)
        out = clip_model(**enc)
        # CLIPmodel returns logits; recompute cosine in projection space
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        cos = (ie * te).sum(dim=-1).cpu().tolist()
        for j, c in zip(batch_idx, cos):
            sims.append((j, c))
    sims.sort()
    return [s for _, s in sims]


def constant_gate_eval(model, loader, device, g_cap_const, g_img_const):
    """Replace the LSG outputs with constants and re-run inference."""
    orig_lsg_cap, orig_lsg_img = model.lsg_cap, model.lsg_img

    class ConstGate(torch.nn.Module):
        def __init__(self, c): super().__init__(); self.c = float(c)
        def forward(self, a, b): return torch.full((a.size(0),), self.c, device=a.device)

    model.lsg_cap = ConstGate(g_cap_const)
    model.lsg_img = ConstGate(g_img_const)
    pred_seqs, gold_seqs = [], []
    with torch.no_grad():
        for b in loader:
            ids = b.input_ids.to(device); am = b.attention_mask.to(device)
            wfm = b.word_first_mask.to(device); wm = b.word_mask.to(device)
            cid = b.caption_input_ids.to(device); cam = b.caption_attention_mask.to(device)
            imgs = b.images.to(device)
            preds = model.decode(ids, am, wfm, wm, cid, cam, imgs)
            for i, ps in enumerate(preds):
                n = int(b.word_mask[i].sum().item())
                pred_seqs.append([ID2LABEL[t] for t in ps[:n]])
                gold_seqs.append([ID2LABEL[t] for t in b.word_label_ids[i, :n].tolist()])
    model.lsg_cap, model.lsg_img = orig_lsg_cap, orig_lsg_img
    return f1_score(gold_seqs, pred_seqs, zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["twitter2015", "twitter2017"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--skip_clip", action="store_true")
    args = ap.parse_args()

    if args.ckpt is None:
        args.ckpt = str(ROOT / f"outputs/ascg_v1/{args.dataset}/best.pt")
    out_dir = ROOT / "results" / "gates"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    tok = BertTokenizerFast.from_pretrained("bert-base-cased")
    base = DATA_ROOT / args.dataset
    img_root = DATA_ROOT / "images" / args.dataset
    cap_path = DATA_ROOT / "captions" / f"{args.dataset}.jsonl"
    ds = MMCaptionDataset(base / "test.txt", tok, img_root, cap_path)
    loader = DataLoader(ds, batch_size=24, shuffle=False, collate_fn=mm3_collate,
                        num_workers=2)

    print(f"Loading {args.ckpt}")
    model = ASCGMNER("bert-base-cased", NUM_LABELS).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device), strict=False)
    model.eval()

    # 1) collect gates and predictions
    print("Collecting gates ...")
    rows, pred_seqs, gold_seqs = collect_gates(model, loader, device)
    f1_full = f1_score(gold_seqs, pred_seqs, zero_division=0)
    print(f"  test F1 with LSG: {f1_full:.4f}")
    g_cap_mean = sum(r["g_cap"] for r in rows) / len(rows)
    g_img_mean = sum(r["g_img"] for r in rows) / len(rows)
    print(f"  mean g_cap = {g_cap_mean:.4f},  mean g_img = {g_img_mean:.4f}")
    g_cap_var = sum((r["g_cap"] - g_cap_mean) ** 2 for r in rows) / len(rows)
    g_img_var = sum((r["g_img"] - g_img_mean) ** 2 for r in rows) / len(rows)
    print(f"  std  g_cap = {g_cap_var**.5:.4f}, std  g_img = {g_img_var**.5:.4f}")

    # 2) augment with caption-tweet stats
    for r, sample in zip(rows, ds.samples):
        cap = ds.cap_index.get(sample.img_id, "")
        cap_tokens = set(cap.lower().split())
        tweet_tokens = set(t.lower() for t in sample.tokens)
        r["cap_len"] = len(cap.split())
        r["tweet_len"] = len(sample.tokens)
        r["cap_tweet_overlap"] = (len(cap_tokens & tweet_tokens)
                                  / max(len(cap_tokens), 1))
        r["fallback_caption"] = cap.strip() in ("a photo", "")

    # 3) optional CLIP image-text similarity
    if not args.skip_clip:
        from transformers import CLIPModel, CLIPProcessor
        print(f"Loading CLIP {args.clip_model} ...")
        clip = CLIPModel.from_pretrained(args.clip_model).to(device)
        clip_proc = CLIPProcessor.from_pretrained(args.clip_model)
        clip.eval()
        # Use TWEET TEXT (not caption) as the text side, this is the actual
        # image-text relevance the LSG is supposed to estimate.
        img_paths = [img_root / f"{s.img_id}.jpg" for s in ds.samples]
        tweets = [" ".join(s.tokens) for s in ds.samples]
        print("Computing CLIP image-tweet similarity ...")
        clip_sims = compute_clip_similarity(img_paths, tweets, clip, clip_proc, device)
        for r, c in zip(rows, clip_sims):
            r["clip_cos"] = c
        del clip, clip_proc
        torch.cuda.empty_cache()
    else:
        for r in rows:
            r["clip_cos"] = float("nan")

    # 4) write CSV
    csv_path = out_dir / f"{args.dataset}_gates.csv"
    keys = ["img_id", "g_cap", "g_img", "cap_len", "tweet_len",
            "cap_tweet_overlap", "fallback_caption", "clip_cos"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  wrote {csv_path}")

    # 5) constant-gate counterfactual
    print("\nCounterfactual: replace LSG with constants ...")
    f1_const_mean = constant_gate_eval(model, loader, device,
                                       g_cap_mean, g_img_mean)
    f1_const_one = constant_gate_eval(model, loader, device, 1.0, 1.0)
    f1_const_zero_cap = constant_gate_eval(model, loader, device, 0.0, g_img_mean)
    f1_const_zero_img = constant_gate_eval(model, loader, device, g_cap_mean, 0.0)
    summary_path = out_dir / f"{args.dataset}_constant_gate.txt"
    with open(summary_path, "w") as f:
        f.write(f"dataset            : {args.dataset}\n")
        f.write(f"ckpt               : {args.ckpt}\n")
        f.write(f"learned LSG F1     : {f1_full:.4f}\n")
        f.write(f"mean g_cap         : {g_cap_mean:.4f}  (std {g_cap_var**.5:.4f})\n")
        f.write(f"mean g_img         : {g_img_mean:.4f}  (std {g_img_var**.5:.4f})\n")
        f.write("--- counterfactual replacements ---\n")
        f.write(f"const  mean gates  : {f1_const_mean:.4f}\n")
        f.write(f"const  g=1, g=1    : {f1_const_one:.4f}\n")
        f.write(f"const  g_cap=0     : {f1_const_zero_cap:.4f}\n")
        f.write(f"const  g_img=0     : {f1_const_zero_img:.4f}\n")
    print(f"  wrote {summary_path}")
    print(open(summary_path).read())

    # 6) figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "serif", "font.size": 10})

        gc = [r["g_cap"] for r in rows]
        gi = [r["g_img"] for r in rows]
        clip_v = [r["clip_cos"] for r in rows if not (r["clip_cos"] != r["clip_cos"])]
        ov = [r["cap_tweet_overlap"] for r in rows]

        fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
        ax[0].hist(gc, bins=30, color="#4a90e2", edgecolor="black", linewidth=0.4)
        ax[0].set_xlabel("$g^{(c)}$ (caption gate)")
        ax[0].set_ylabel("samples")
        ax[0].set_title(f"{args.dataset}: caption gate, mean={g_cap_mean:.2f}")
        ax[1].hist(gi, bins=30, color="#7fbf7f", edgecolor="black", linewidth=0.4)
        ax[1].set_xlabel("$g^{(r)}$ (image gate)")
        ax[1].set_title(f"{args.dataset}: image gate, mean={g_img_mean:.2f}")
        fig.tight_layout()
        p = out_dir / f"{args.dataset}_gate_dist.pdf"
        fig.savefig(p); plt.close(fig)
        print(f"  wrote {p}")

        if not args.skip_clip:
            fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
            ax[0].scatter([r["clip_cos"] for r in rows], gc, s=4, alpha=0.4, color="#4a90e2")
            ax[0].set_xlabel("CLIP cos(image, tweet)")
            ax[0].set_ylabel("$g^{(c)}$")
            ax[0].set_title("Caption gate vs CLIP relevance")
            ax[1].scatter([r["clip_cos"] for r in rows], gi, s=4, alpha=0.4, color="#7fbf7f")
            ax[1].set_xlabel("CLIP cos(image, tweet)")
            ax[1].set_ylabel("$g^{(r)}$")
            ax[1].set_title("Image gate vs CLIP relevance")
            fig.tight_layout()
            p = out_dir / f"{args.dataset}_gate_vs_clip.pdf"
            fig.savefig(p); plt.close(fig)
            print(f"  wrote {p}")
    except ImportError:
        print("  matplotlib missing, skipping figures")


if __name__ == "__main__":
    main()
