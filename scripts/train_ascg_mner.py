"""Train + evaluate ASCG-MNER v1."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_utils.dataset import ID2LABEL, NUM_LABELS  # noqa: E402
from data_utils.mm_caption_dataset import MMCaptionDataset, mm3_collate  # noqa: E402
from models.ascg_mner import ASCGMNER  # noqa: E402

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def build_loaders(args, tok):
    base = DATA_ROOT / args.dataset
    img_root = DATA_ROOT / "images" / args.dataset
    cap_path = Path(args.caption_file) if args.caption_file else \
        DATA_ROOT / "captions" / f"{args.dataset}.jsonl"
    splits = {s: MMCaptionDataset(base / f"{s}.txt", tok, img_root, cap_path,
                                  args.max_seq_len, args.max_words)
              for s in ("train", "valid", "test")}
    print(f"sizes: train={len(splits['train'])} valid={len(splits['valid'])} "
          f"test={len(splits['test'])}  captions in index="
          f"{len(splits['train'].cap_index)}")
    return {
        "train": DataLoader(splits["train"], batch_size=args.batch_size, shuffle=True,
                            num_workers=4, collate_fn=mm3_collate, pin_memory=True),
        "valid": DataLoader(splits["valid"], batch_size=args.batch_size * 2,
                            shuffle=False, num_workers=4, collate_fn=mm3_collate,
                            pin_memory=True),
        "test":  DataLoader(splits["test"],  batch_size=args.batch_size * 2,
                            shuffle=False, num_workers=4, collate_fn=mm3_collate,
                            pin_memory=True),
    }


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for b in loader:
        ids = b.input_ids.to(device); am = b.attention_mask.to(device)
        wfm = b.word_first_mask.to(device); wm = b.word_mask.to(device)
        cid = b.caption_input_ids.to(device); cam = b.caption_attention_mask.to(device)
        imgs = b.images.to(device)
        pred_seqs = model.decode(ids, am, wfm, wm, cid, cam, imgs)
        for i, ps in enumerate(pred_seqs):
            n = int(b.word_mask[i].sum().item())
            true_ids = b.word_label_ids[i, :n].tolist()
            y_true.append([ID2LABEL[t] for t in true_ids])
            y_pred.append([ID2LABEL[t] for t in ps[:n]])
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f = f1_score(y_true, y_pred, zero_division=0)
    return p, r, f, classification_report(y_true, y_pred, digits=4, zero_division=0)


@torch.no_grad()
def collect_gate_stats(model, loader, device):
    """Run inference over *loader* and collect per-sample gate values.

    Uses forward hooks on the LSG modules so the model file is untouched.
    Returns dict with g_cap and g_img arrays (may be None if branch disabled).
    """
    model.eval()
    g_cap_vals, g_img_vals = [], []

    # --- attach hooks ---------------------------------------------------
    hooks = []

    def _make_hook(store):
        def hook_fn(module, inputs, output):
            # output of LSG.forward is (B,) gate tensor
            store.append(output.detach().cpu())
        return hook_fn

    if model.use_caption and model.lsg_cap is not None:
        hooks.append(model.lsg_cap.register_forward_hook(_make_hook(g_cap_vals)))
    if model.use_image and model.lsg_img is not None:
        hooks.append(model.lsg_img.register_forward_hook(_make_hook(g_img_vals)))

    # --- inference pass --------------------------------------------------
    for b in loader:
        ids = b.input_ids.to(device)
        am = b.attention_mask.to(device)
        wfm = b.word_first_mask.to(device)
        wm = b.word_mask.to(device)
        cid = b.caption_input_ids.to(device)
        cam = b.caption_attention_mask.to(device)
        imgs = b.images.to(device)
        model.decode(ids, am, wfm, wm, cid, cam, imgs)

    # --- remove hooks ----------------------------------------------------
    for h in hooks:
        h.remove()

    # --- aggregate -------------------------------------------------------
    stats = {}
    if g_cap_vals:
        g_cap = torch.cat(g_cap_vals).numpy()
        stats["g_cap_mean"] = float(np.mean(g_cap))
        stats["g_cap_std"] = float(np.std(g_cap))
    if g_img_vals:
        g_img = torch.cat(g_img_vals).numpy()
        stats["g_img_mean"] = float(np.mean(g_img))
        stats["g_img_std"] = float(np.std(g_img))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["twitter2015", "twitter2017"], required=True)
    ap.add_argument("--bert_name", default="bert-base-cased")
    ap.add_argument("--max_seq_len", type=int, default=128)
    ap.add_argument("--max_words", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--crf_lr", type=float, default=5e-3)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--lambda_kl", type=float, default=0.3)
    ap.add_argument("--lambda_ctr", type=float, default=0.0)
    ap.add_argument("--no_caption", action="store_true")
    ap.add_argument("--no_image", action="store_true",
                    help="Disable image branch entirely (caption-only test)")
    ap.add_argument("--gate_type", default="lsg",
                    choices=["lsg", "scalar", "one"],
                    help="Replace LSG with a single scalar (from-scratch "
                         "fixed-scalar ablation) or with constant 1.")
    ap.add_argument("--separate_bert", action="store_true",
                    help="Use a separate BERT for the caption branch instead of "
                         "sharing weights with the tweet encoder")
    ap.add_argument("--caption_file", default=None,
                    help="Override caption JSONL path (default: data/captions/{dataset}.jsonl)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--output_dir", default="outputs/ascg_v1")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"device {device}")

    out_dir = ROOT / args.output_dir / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    tok = AutoTokenizer.from_pretrained(args.bert_name)
    loaders = build_loaders(args, tok)
    model = ASCGMNER(args.bert_name, NUM_LABELS,
                     use_caption=not args.no_caption,
                     use_image=not args.no_image,
                     gate_type=args.gate_type,
                     share_bert=not args.separate_bert).to(device)

    no_decay = ("bias", "LayerNorm.weight")
    crf_params = list(model.crf.named_parameters())
    other = [(n, p) for n, p in model.named_parameters() if not n.startswith("crf.")]
    grouped = [
        {"params": [p for n, p in other if not any(nd in n for nd in no_decay)],
         "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": [p for n, p in other if any(nd in n for nd in no_decay)],
         "lr": args.lr, "weight_decay": 0.0},
        {"params": [p for _, p in crf_params], "lr": args.crf_lr, "weight_decay": 0.0},
    ]
    optim = AdamW(grouped)
    total_steps = len(loaders["train"]) * args.epochs
    sched = get_linear_schedule_with_warmup(
        optim, int(total_steps * args.warmup_ratio), total_steps)

    log_path = out_dir / "train_log.txt"
    log_f = open(log_path, "w")

    def log(msg):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"args: {vars(args)}")
    best_f, best_epoch = -1.0, -1
    all_gate_stats = []  # per-epoch gate statistics (written to gate_stats.json)
    for epoch in range(1, args.epochs + 1):
        model.train(); t0 = time.time()
        loss_sum, kl_sum, n = 0.0, 0.0, 0
        bar = tqdm(loaders["train"], desc=f"ep{epoch}", ncols=110)
        for b in bar:
            ids = b.input_ids.to(device); am = b.attention_mask.to(device)
            wfm = b.word_first_mask.to(device); wli = b.word_label_ids.to(device)
            wm = b.word_mask.to(device)
            cid = b.caption_input_ids.to(device); cam = b.caption_attention_mask.to(device)
            imgs = b.images.to(device, non_blocking=True)
            optim.zero_grad()
            loss, parts = model(ids, am, wfm, wli, wm, cid, cam, imgs,
                                lambda_kl=args.lambda_kl, lambda_ctr=args.lambda_ctr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step(); sched.step()
            loss_sum += loss.item(); kl_sum += parts["kl"]; n += 1
            bar.set_postfix(loss=loss.item(), kl=parts["kl"], ctr=parts["ctr"])
        avg = loss_sum / max(n, 1); avg_kl = kl_sum / max(n, 1)
        p, r, f, _ = evaluate(model, loaders["valid"], device)
        log(f"epoch {epoch:02d} | loss={avg:.4f} kl={avg_kl:.4f} | "
            f"dev P={p:.4f} R={r:.4f} F1={f:.4f} | {time.time()-t0:.1f}s")
        # --- per-epoch gate statistics (LSG only) ---
        if args.gate_type == "lsg":
            gstats = collect_gate_stats(model, loaders["valid"], device)
            gstats["epoch"] = epoch
            all_gate_stats.append(gstats)
            parts_str = []
            if "g_cap_mean" in gstats:
                parts_str.append(f"g_cap mean={gstats['g_cap_mean']:.4f} "
                                 f"std={gstats['g_cap_std']:.4f}")
            if "g_img_mean" in gstats:
                parts_str.append(f"g_img mean={gstats['g_img_mean']:.4f} "
                                 f"std={gstats['g_img_std']:.4f}")
            if parts_str:
                log("  gates: " + " | ".join(parts_str))

        if f > best_f:
            best_f, best_epoch = f, epoch
            torch.save(model.state_dict(), out_dir / "best.pt")
            log("  ↑ new best dev F1")

    # --- save gate stats to JSON ---
    if all_gate_stats:
        gate_json_path = out_dir / "gate_stats.json"
        gate_json_path.write_text(json.dumps(all_gate_stats, indent=2))
        log(f"gate stats saved to {gate_json_path}")

    log(f"\nbest dev F1={best_f:.4f} at epoch {best_epoch}, evaluating test ...")
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    p, r, f, report = evaluate(model, loaders["test"], device)
    log(f"TEST  P={p:.4f}  R={r:.4f}  F1={f:.4f}")
    log("\nTest classification report:\n" + report)
    log_f.close()


if __name__ == "__main__":
    main()
