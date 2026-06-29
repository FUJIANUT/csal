"""Evaluate ASCG-MNER performance gains grouped by caption quality metrics.

Tests whether the ASCG gain over the BERT-CRF baseline concentrates in
high-quality-caption subsets, without any retraining.

Groups:
    - Jaccard overlap quartiles (top-25% vs bottom-25%)
    - Fallback vs non-fallback captions (T17 only; T15 has ~0 fallbacks)
    - Caption contains person-class noun vs not
    - Caption contains location-class noun vs not

Usage:
    python scripts/caption_group_analysis.py --dataset twitter2017 --gpu 0
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from seqeval.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_utils.dataset import ID2LABEL, NUM_LABELS, MNERDataset, collate  # noqa: E402
from data_utils.mm_caption_dataset import MMCaptionDataset, mm3_collate  # noqa: E402
from models.ascg_mner import ASCGMNER  # noqa: E402
from models.bert_crf import BertCRF  # noqa: E402

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

# ---------------------------------------------------------------------------
# Noun lists (copied from caption_audit.py to stay in sync)
# ---------------------------------------------------------------------------
PERSON_NOUNS = {
    "man", "woman", "men", "women", "boy", "girl", "boys", "girls",
    "person", "people", "child", "children", "kid", "kids", "guy", "lady",
    "couple", "group", "crowd", "player", "players", "athlete", "actor",
    "actress", "musician", "singer", "speaker", "officer", "soldier",
}
LOCATION_NOUNS = {
    "city", "street", "road", "park", "beach", "ocean", "sea", "lake",
    "river", "mountain", "mountains", "field", "stadium", "building",
    "house", "office", "store", "restaurant", "kitchen", "room", "garden",
    "forest", "country", "village", "town", "neighborhood", "downtown",
    "highway", "bridge", "tower", "church", "temple", "school", "hospital",
}


# ---------------------------------------------------------------------------
# Caption metadata per sample
# ---------------------------------------------------------------------------
def load_caption_index(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            try:
                obj = json.loads(line)
                out[obj["img_id"]] = obj.get("caption", "")
            except Exception:
                continue
    return out


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def compute_sample_metadata(samples, cap_index: dict[str, str]):
    """Return a list of dicts with caption-quality metrics aligned to *samples*."""
    meta = []
    for s in samples:
        cap = cap_index.get(s.img_id, "").strip().lower()
        is_fallback = cap in ("a photo", "") or len(cap.split()) <= 2
        cap_tokens = set(re.findall(r"[a-z]+", cap))
        tweet_tokens = set(t.lower() for t in s.tokens if re.match(r"^[a-z]+$", t.lower()))
        overlap = jaccard(cap_tokens, tweet_tokens)
        has_person = bool(cap_tokens & PERSON_NOUNS)
        has_location = bool(cap_tokens & LOCATION_NOUNS)
        meta.append({
            "img_id": s.img_id,
            "cap_len": len(cap.split()),
            "overlap": overlap,
            "is_fallback": is_fallback,
            "has_person": has_person,
            "has_location": has_location,
        })
    return meta


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_ascg(model, loader, device):
    """Run ASCG-MNER inference, return (pred_seqs, gold_seqs) aligned to dataset order."""
    model.eval()
    pred_seqs, gold_seqs = [], []
    for b in loader:
        ids = b.input_ids.to(device)
        am = b.attention_mask.to(device)
        wfm = b.word_first_mask.to(device)
        wm = b.word_mask.to(device)
        cid = b.caption_input_ids.to(device)
        cam = b.caption_attention_mask.to(device)
        imgs = b.images.to(device)
        preds = model.decode(ids, am, wfm, wm, cid, cam, imgs)
        for i, ps in enumerate(preds):
            n = int(b.word_mask[i].sum().item())
            pred_seqs.append([ID2LABEL[t] for t in ps[:n]])
            gold_seqs.append([ID2LABEL[t] for t in b.word_label_ids[i, :n].tolist()])
    return pred_seqs, gold_seqs


@torch.no_grad()
def run_bert_crf(model, loader, device):
    """Run BERT-CRF inference, return (pred_seqs, gold_seqs) aligned to dataset order."""
    model.eval()
    pred_seqs, gold_seqs = [], []
    for b in loader:
        ids = b.input_ids.to(device)
        am = b.attention_mask.to(device)
        wfm = b.word_first_mask.to(device)
        wm = b.word_mask.to(device)
        preds = model.decode(ids, am, wfm, wm)
        for i, ps in enumerate(preds):
            n = int(b.word_mask[i].sum().item())
            pred_seqs.append([ID2LABEL[t] for t in ps[:n]])
            gold_seqs.append([ID2LABEL[t] for t in b.word_label_ids[i, :n].tolist()])
    return pred_seqs, gold_seqs


# ---------------------------------------------------------------------------
# Group evaluation
# ---------------------------------------------------------------------------
def subset_f1(pred_seqs, gold_seqs, indices):
    """Entity-level F1 on the subset of samples identified by *indices*."""
    if not indices:
        return 0.0, 0.0, 0.0
    sub_pred = [pred_seqs[i] for i in indices]
    sub_gold = [gold_seqs[i] for i in indices]
    p = precision_score(sub_gold, sub_pred, zero_division=0)
    r = recall_score(sub_gold, sub_pred, zero_division=0)
    f = f1_score(sub_gold, sub_pred, zero_division=0)
    return p, r, f


def build_groups(meta, dataset: str):
    """Return dict[group_name -> list[int]] of sample indices."""
    groups: dict[str, list[int]] = {}

    # --- Overlap quartiles ---
    overlaps = np.array([m["overlap"] for m in meta])
    q25 = np.percentile(overlaps, 25)
    q75 = np.percentile(overlaps, 75)
    groups["Overlap-LOW (Q1)"] = [i for i, o in enumerate(overlaps) if o <= q25]
    groups["Overlap-HIGH (Q4)"] = [i for i, o in enumerate(overlaps) if o >= q75]

    # --- Fallback vs non-fallback (meaningful mainly for T17) ---
    fb_idx = [i for i, m in enumerate(meta) if m["is_fallback"]]
    nfb_idx = [i for i, m in enumerate(meta) if not m["is_fallback"]]
    if fb_idx:  # skip if there are no fallbacks
        groups["Fallback"] = fb_idx
        groups["Non-fallback"] = nfb_idx

    # --- Person noun ---
    groups["Has-person-noun"] = [i for i, m in enumerate(meta) if m["has_person"]]
    groups["No-person-noun"] = [i for i, m in enumerate(meta) if not m["has_person"]]

    # --- Location noun ---
    groups["Has-location-noun"] = [i for i, m in enumerate(meta) if m["has_location"]]
    groups["No-location-noun"] = [i for i, m in enumerate(meta) if not m["has_location"]]

    # --- All (for reference) ---
    groups["ALL"] = list(range(len(meta)))

    return groups


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def format_table(rows: list[dict], dataset: str) -> str:
    """Pretty-print the results table."""
    lines = []
    header = (f"{'Group':<25s} {'N':>5s}  "
              f"{'BertCRF-F1':>10s}  {'ASCG-F1':>10s}  {'Delta':>8s}")
    sep = "-" * len(header)
    lines.append(f"Caption-group analysis: {dataset}")
    lines.append(sep)
    lines.append(header)
    lines.append(sep)
    for r in rows:
        delta_str = f"{r['delta']:+.2f}"
        lines.append(f"{r['group']:<25s} {r['n']:>5d}  "
                      f"{r['bert_crf_f1']:>10.2f}  {r['ascg_f1']:>10.2f}  "
                      f"{delta_str:>8s}")
    lines.append(sep)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Evaluate ASCG-MNER gains grouped by caption quality metrics.")
    ap.add_argument("--dataset", required=True,
                    choices=["twitter2015", "twitter2017"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ascg_ckpt", default=None,
                    help="Override path to ASCG-v1 checkpoint")
    ap.add_argument("--bert_crf_ckpt", default=None,
                    help="Override path to BERT-CRF checkpoint")
    ap.add_argument("--batch_size", type=int, default=24)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # Resolve checkpoint paths
    ascg_ckpt = args.ascg_ckpt or str(
        ROOT / f"outputs/ascg_v1/{args.dataset}/best.pt")
    bert_crf_ckpt = args.bert_crf_ckpt or str(
        ROOT / f"outputs/bert_crf/{args.dataset}/best.pt")

    # Paths
    base = DATA_ROOT / args.dataset
    img_root = DATA_ROOT / "images" / args.dataset
    cap_path = DATA_ROOT / "captions" / f"{args.dataset}.jsonl"

    tok = BertTokenizerFast.from_pretrained("bert-base-cased")

    # Build datasets (ASCG needs the multimodal+caption dataset; BERT-CRF is text-only)
    ascg_ds = MMCaptionDataset(base / "test.txt", tok, img_root, cap_path)
    bert_ds = MNERDataset(base / "test.txt", tok)

    ascg_loader = DataLoader(ascg_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=mm3_collate, num_workers=2)
    bert_loader = DataLoader(bert_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate, num_workers=2)

    # --- Load caption index and compute per-sample metadata ---
    cap_index = load_caption_index(cap_path)
    meta = compute_sample_metadata(ascg_ds.samples, cap_index)
    print(f"Test samples: {len(meta)}")

    # --- Load and run ASCG-MNER ---
    print(f"Loading ASCG-v1 checkpoint: {ascg_ckpt}")
    ascg_model = ASCGMNER("bert-base-cased", NUM_LABELS).to(device)
    ascg_model.load_state_dict(
        torch.load(ascg_ckpt, map_location=device), strict=False)
    ascg_model.eval()
    print("Running ASCG inference ...")
    ascg_pred, ascg_gold = run_ascg(ascg_model, ascg_loader, device)
    del ascg_model
    torch.cuda.empty_cache()

    # --- Load and run BERT-CRF ---
    print(f"Loading BERT-CRF checkpoint: {bert_crf_ckpt}")
    bert_model = BertCRF("bert-base-cased", NUM_LABELS).to(device)
    bert_model.load_state_dict(
        torch.load(bert_crf_ckpt, map_location=device), strict=False)
    bert_model.eval()
    print("Running BERT-CRF inference ...")
    bert_pred, bert_gold = run_bert_crf(bert_model, bert_loader, device)
    del bert_model
    torch.cuda.empty_cache()

    # Sanity check: gold sequences should match between the two runs
    assert len(ascg_gold) == len(bert_gold), (
        f"Mismatch: ASCG has {len(ascg_gold)} samples, BERT-CRF has {len(bert_gold)}")
    for i in range(len(ascg_gold)):
        if ascg_gold[i] != bert_gold[i]:
            print(f"WARNING: gold mismatch at sample {i}: "
                  f"ascg={ascg_gold[i]} vs bert={bert_gold[i]}")
            break

    # --- Build groups and evaluate ---
    groups = build_groups(meta, args.dataset)

    rows = []
    for gname, indices in groups.items():
        _, _, bf1 = subset_f1(bert_pred, bert_gold, indices)
        _, _, af1 = subset_f1(ascg_pred, ascg_gold, indices)
        delta = (af1 - bf1) * 100  # percentage-point delta
        rows.append({
            "group": gname,
            "n": len(indices),
            "bert_crf_f1": bf1 * 100,
            "ascg_f1": af1 * 100,
            "delta": delta,
        })

    table = format_table(rows, args.dataset)
    print("\n" + table)

    # --- Save compact subgroup summary ---
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "caption_group_analysis.txt"
    with open(out_path, "w") as f:
        f.write(table + "\n")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
