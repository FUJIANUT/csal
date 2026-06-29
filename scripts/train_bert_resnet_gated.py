"""Train + evaluate BERT+ResNet+gated fusion on Twitter-2015 / Twitter-2017."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_utils.dataset import ID2LABEL, NUM_LABELS  # noqa: E402
from data_utils.multimodal_dataset import (  # noqa: E402
    MultimodalMNERDataset, mm_collate,
)
from models.bert_resnet_gated import BertResNetGated  # noqa: E402

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def build_loaders(args, tok):
    base = DATA_ROOT / args.dataset
    img_root = DATA_ROOT / "images" / args.dataset
    splits = {s: MultimodalMNERDataset(base / f"{s}.txt", tok, img_root,
                                       args.max_seq_len, args.max_words)
              for s in ("train", "valid", "test")}
    print(f"sizes: train={len(splits['train'])} valid={len(splits['valid'])} "
          f"test={len(splits['test'])}")
    return {
        "train": DataLoader(splits["train"], batch_size=args.batch_size, shuffle=True,
                            num_workers=4, collate_fn=mm_collate, pin_memory=True),
        "valid": DataLoader(splits["valid"], batch_size=args.batch_size * 2,
                            shuffle=False, num_workers=4, collate_fn=mm_collate, pin_memory=True),
        "test":  DataLoader(splits["test"],  batch_size=args.batch_size * 2,
                            shuffle=False, num_workers=4, collate_fn=mm_collate, pin_memory=True),
    }


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        ids = batch.input_ids.to(device)
        am = batch.attention_mask.to(device)
        wfm = batch.word_first_mask.to(device)
        wm = batch.word_mask.to(device)
        imgs = batch.images.to(device)
        pred_seqs = model.decode(ids, am, wfm, wm, imgs)
        for i, ps in enumerate(pred_seqs):
            n = int(batch.word_mask[i].sum().item())
            true_ids = batch.word_label_ids[i, :n].tolist()
            pred_ids = ps[:n]
            y_true.append([ID2LABEL[t] for t in true_ids])
            y_pred.append([ID2LABEL[t] for t in pred_ids])
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f = f1_score(y_true, y_pred, zero_division=0)
    return p, r, f, classification_report(y_true, y_pred, digits=4, zero_division=0)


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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--output_dir", default="outputs/bert_resnet_gated")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    out_dir = ROOT / args.output_dir / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    tok = AutoTokenizer.from_pretrained(args.bert_name)
    loaders = build_loaders(args, tok)
    model = BertResNetGated(args.bert_name, NUM_LABELS).to(device)

    no_decay = ("bias", "LayerNorm.weight")
    crf_params = list(model.crf.named_parameters())
    other_params = [(n, p) for n, p in model.named_parameters() if not n.startswith("crf.")]
    grouped = [
        {"params": [p for n, p in other_params if not any(nd in n for nd in no_decay)],
         "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": [p for n, p in other_params if any(nd in n for nd in no_decay)],
         "lr": args.lr, "weight_decay": 0.0},
        {"params": [p for _, p in crf_params], "lr": args.crf_lr, "weight_decay": 0.0},
    ]
    optim = AdamW(grouped)
    total_steps = len(loaders["train"]) * args.epochs
    sched = get_linear_schedule_with_warmup(
        optim, int(total_steps * args.warmup_ratio), total_steps,
    )

    log_path = out_dir / "train_log.txt"
    log_f = open(log_path, "w")

    def log(msg: str):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"args: {vars(args)}")
    best_f, best_epoch = -1.0, -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, n = 0.0, 0
        bar = tqdm(loaders["train"], desc=f"ep{epoch}", ncols=100)
        for batch in bar:
            ids = batch.input_ids.to(device)
            am = batch.attention_mask.to(device)
            wfm = batch.word_first_mask.to(device)
            wli = batch.word_label_ids.to(device)
            wm = batch.word_mask.to(device)
            imgs = batch.images.to(device, non_blocking=True)
            optim.zero_grad()
            loss = model(ids, am, wfm, wli, wm, imgs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            loss_sum += loss.item()
            n += 1
            bar.set_postfix(loss=loss.item())
        avg_loss = loss_sum / max(n, 1)
        p, r, f, _ = evaluate(model, loaders["valid"], device)
        log(f"epoch {epoch:02d} | train_loss={avg_loss:.4f} | "
            f"dev P={p:.4f} R={r:.4f} F1={f:.4f} | {time.time()-t0:.1f}s")
        if f > best_f:
            best_f, best_epoch = f, epoch
            torch.save(model.state_dict(), out_dir / "best.pt")
            log(f"  ↑ new best dev F1; saved to best.pt")

    log(f"\nbest dev F1={best_f:.4f} at epoch {best_epoch}, evaluating test ...")
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    p, r, f, report = evaluate(model, loaders["test"], device)
    log(f"TEST  P={p:.4f}  R={r:.4f}  F1={f:.4f}")
    log("\nTest classification report:\n" + report)
    log_f.close()


if __name__ == "__main__":
    main()
