"""Aggregate every experiment's TEST P/R/F1 from training logs into a CSV.

Output: outputs/results.csv with columns:
    model, dataset, seed, lambda_kl, lambda_ctr, no_caption, P, R, F1, log
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIRS = list((ROOT / "outputs").glob("*"))


def find_args_and_log(d: Path):
    """Walk an output dir and yield (args.json path, train_log path)."""
    for sub in d.rglob("args.json"):
        log = sub.parent / "train_log.txt"
        if log.exists():
            yield sub, log


def parse_test_line(log: Path) -> dict | None:
    text = log.read_text(errors="ignore")
    m = re.search(r"TEST\s+P=([\d.]+)\s+R=([\d.]+)\s+F1=([\d.]+)", text)
    if not m:
        return None
    return {"P": float(m.group(1)), "R": float(m.group(2)), "F1": float(m.group(3))}


def model_name_from_dir(d: Path) -> str:
    """Heuristic name: directory hierarchy keys we use."""
    rel = d.relative_to(ROOT / "outputs").as_posix()
    return rel.split("/")[0]


def canonical_family(d: Path, args: dict) -> str:
    """Group seeds of the same config together, ignoring seed-tagged subdir names.

    Naming heuristic:
        bert_crf*           -> bert_crf
        bert_resnet_gated*  -> bert_resnet_gated
        ascg_hgat*          -> ascg_hgat[_nocap]
        ascg_v1*            -> ascg_v1[_kl{X}_ctr{Y}_nocap]
        ascg_nocap          -> ascg_nocap
        ascg_t15_kl0*       -> ascg_kl0[_nocap]
    """
    raw = model_name_from_dir(d)
    # strip "_seed123" / "_seed456" markers added per-seed
    raw = re.sub(r"_seed\d+$", "", raw)
    # canonical aliases for the seed=42 runs that used different out dirs
    aliases = {
        "bertcrf": "bert_crf",
        "gated": "bert_resnet_gated",
    }
    raw = aliases.get(raw, raw)
    # build a config tag for ascg variants
    def tag(args):
        bits = []
        kl = args.get("lambda_kl")
        if kl is not None:
            bits.append(f"kl{kl:g}")
        ctr = args.get("lambda_ctr")
        if ctr:
            bits.append(f"ctr{ctr:g}")
        if args.get("no_caption"):
            bits.append("nocap")
        return "+".join(bits)
    if raw.startswith("ascg"):
        t = tag(args)
        return f"{raw}[{t}]" if t else raw
    return raw


def main():
    rows: list[dict] = []
    for d in sorted(OUT_DIRS):
        if not d.is_dir():
            continue
        for args_path, log_path in find_args_and_log(d):
            try:
                args = json.loads(args_path.read_text())
            except Exception:
                continue
            res = parse_test_line(log_path)
            if not res:
                continue
            rows.append({
                "model": canonical_family(args_path.parent.parent, args),
                "dataset": args.get("dataset", "?"),
                "seed": args.get("seed", "?"),
                "epochs": args.get("epochs", "?"),
                "batch_size": args.get("batch_size", "?"),
                "lr": args.get("lr", "?"),
                "lambda_kl": args.get("lambda_kl", "-"),
                "lambda_ctr": args.get("lambda_ctr", "-"),
                "no_caption": args.get("no_caption", False),
                "P": res["P"],
                "R": res["R"],
                "F1": res["F1"],
                "log": str(log_path.relative_to(ROOT)),
            })
    rows.sort(key=lambda r: (r["dataset"], r["model"], r["seed"]))
    csv_path = ROOT / "outputs" / "results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {csv_path} ({len(rows)} rows)")

    # Markdown summary grouped by (model, dataset)
    from collections import defaultdict
    grp = defaultdict(list)
    for r in rows:
        grp[(r["model"], r["dataset"])].append(r["F1"])

    print("\n| model | dataset | n | F1 mean ± std | min | max |")
    print("|---|---|---|---|---|---|")
    for (m, ds), fs in sorted(grp.items()):
        n = len(fs)
        mean = sum(fs) / n
        var = sum((x - mean) ** 2 for x in fs) / n if n > 1 else 0.0
        std = var ** 0.5
        print(f"| {m} | {ds} | {n} | {mean:.4f} ± {std:.4f} | {min(fs):.4f} | {max(fs):.4f} |")


if __name__ == "__main__":
    main()
