"""Backbone-strength dose-response analysis for the TACL revision.

Reads the bb_<backbone>_<model>_seed<seed>/<dataset>/train_log.txt grid and
produces, per dataset:
  * per-backbone 5-seed mean+-std test F1 for {text, gated, coattn, caption}
  * multimodal gain = model_mean - text_mean, per backbone, with paired t-test
    (caption-vs-text etc.) and Holm correction across the backbone family
  * the dose-response trend: gain (y) vs text-only F1 (x), OLS slope + p + R^2
  * a tidy CSV + JSON for the dose-response figure

Thesis under test: the multimodal/caption gain decays toward statistical zero
as the text backbone strengthens (slope < 0, gain CIs include 0 at the strong
end).

Usage:
    python scripts/dose_response_analysis.py --outputs_dir <dir with bb_* dirs> --dataset twitter2017
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean, stdev

# backbone display order by expected text strength (x-axis ordering aid only;
# the real x-axis is the measured text-only F1)
BACKBONE_ORDER = ["bertbase", "roberta", "electra", "debertabase", "debertalarge"]
BACKBONE_LABEL = {
    "bertbase": "BERT-base", "roberta": "RoBERTa-base",
    "electra": "ELECTRA-base", "debertabase": "DeBERTa-v3-base",
    "debertalarge": "DeBERTa-v3-large",
}
MODELS = ["text", "gated", "coattn", "caption"]
SEEDS = [42, 123, 456, 789, 1024]


def read_test_f1(log: Path):
    if not log.exists():
        return None
    m = re.search(r"^TEST\s+P=[\d.]+\s+R=[\d.]+\s+F1=([\d.]+)", log.read_text(errors="ignore"), re.M)
    return float(m.group(1)) if m else None


def collect(outputs_dir: Path, dataset: str):
    grid = {}  # backbone -> model -> {seed: f1}
    for bb in BACKBONE_ORDER:
        for model in MODELS:
            for s in SEEDS:
                log = outputs_dir / f"bb_{bb}_{model}_seed{s}" / dataset / "train_log.txt"
                f1 = read_test_f1(log)
                if f1 is not None:
                    grid.setdefault(bb, {}).setdefault(model, {})[s] = f1
    return grid


def paired_t(a_map, b_map):
    """paired t-test over shared seeds; returns (mean_diff, t, p, n)."""
    seeds = sorted(set(a_map) & set(b_map))
    if len(seeds) < 2:
        return (None, None, None, len(seeds))
    d = [a_map[s] - b_map[s] for s in seeds]
    md = mean(d); sd = stdev(d)
    if sd == 0:
        return (md, float("inf"), 0.0, len(seeds))
    t = md / (sd / len(d) ** 0.5)
    try:
        from scipy import stats
        p = 2 * (1 - stats.t.cdf(abs(t), df=len(d) - 1))
    except Exception:
        p = None
    return (md, t, p, len(seeds))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values; input/return dict key->p."""
    items = [(k, v) for k, v in pvals.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        a = min(1.0, (m - i) * p)
        a = max(a, prev)  # enforce monotonicity
        adj[k] = a
        prev = a
    return adj


def ols(xs, ys):
    """simple linear regression y=a+bx; return slope, intercept, r2, p(slope)."""
    n = len(xs)
    if n < 3:
        return None
    mx = mean(xs); my = mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx == 0:
        return None
    b = sxy / sxx
    a = my - b * mx
    yhat = [a + b * x for x in xs]
    ss_res = sum((y - yh) ** 2 for y, yh in zip(ys, yhat))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    # slope significance
    p = None
    if n > 2 and ss_res > 0:
        se_b = (ss_res / (n - 2) / sxx) ** 0.5
        t = b / se_b if se_b else float("inf")
        try:
            from scipy import stats
            p = 2 * (1 - stats.t.cdf(abs(t), df=n - 2))
        except Exception:
            p = None
    return {"slope": b, "intercept": a, "r2": r2, "slope_p": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_dir", required=True)
    ap.add_argument("--dataset", default="twitter2017")
    ap.add_argument("--save_prefix", default=None)
    a = ap.parse_args()
    od = Path(a.outputs_dir)
    grid = collect(od, a.dataset)

    print(f"=== Dose-response: {a.dataset} ===\n")
    print(f"{'backbone':<18s} {'text F1':>14s} {'gated':>14s} {'coattn':>14s} {'caption':>14s}")
    rows = []
    raw_p = {}  # (backbone, model) -> paired p vs text
    for bb in BACKBONE_ORDER:
        if bb not in grid or "text" not in grid[bb]:
            continue
        cells = {}
        for model in MODELS:
            mm = grid[bb].get(model, {})
            if mm:
                vals = list(mm.values())
                cells[model] = (mean(vals), (stdev(vals) if len(vals) > 1 else 0.0), len(vals))
            else:
                cells[model] = None
        def fmt(c):
            return f"{100*c[0]:.2f}±{100*c[1]:.2f}(n{c[2]})" if c else "--"
        print(f"{BACKBONE_LABEL[bb]:<18s} {fmt(cells['text']):>14s} "
              f"{fmt(cells['gated']):>14s} {fmt(cells['coattn']):>14s} {fmt(cells['caption']):>14s}")
        text_mean = cells["text"][0] if cells["text"] else None
        row = {"backbone": bb, "label": BACKBONE_LABEL[bb], "text_F1": text_mean}
        for model in ["gated", "coattn", "caption"]:
            if cells[model] and cells["text"]:
                md, t, p, n = paired_t(grid[bb].get(model, {}), grid[bb]["text"])
                row[f"{model}_mean"] = cells[model][0]
                row[f"{model}_gain"] = cells[model][0] - text_mean
                row[f"{model}_paired_p"] = p
                raw_p[(bb, model)] = p
        rows.append(row)

    # Holm correction across the whole family (all backbone x model gain tests)
    adj = holm(raw_p)
    print("\n=== Paired gain vs text-only (Holm-corrected across family) ===")
    print(f"{'backbone':<18s} {'model':<9s} {'gain F1':>9s} {'raw p':>8s} {'Holm p':>8s} {'sig':>4s}")
    for (bb, model), p in raw_p.items():
        r = next(x for x in rows if x["backbone"] == bb)
        gain = 100 * r.get(f"{model}_gain", float("nan"))
        ap_ = adj.get((bb, model))
        sig = "*" if (ap_ is not None and ap_ < 0.05) else ""
        print(f"{BACKBONE_LABEL[bb]:<18s} {model:<9s} {gain:>+9.2f} "
              f"{(p if p is not None else float('nan')):>8.3f} "
              f"{(ap_ if ap_ is not None else float('nan')):>8.3f} {sig:>4s}")

    # Dose-response trend: gain vs text-F1 for each fusion model
    print("\n=== Dose-response trend: gain (F1) vs text-only F1 ===")
    trends = {}
    for model in ["gated", "coattn", "caption"]:
        pts = [(r["text_F1"], r.get(f"{model}_gain"))
               for r in rows if r.get("text_F1") is not None and r.get(f"{model}_gain") is not None]
        if len(pts) >= 3:
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            fit = ols(xs, ys)
            trends[model] = {"points": pts, "fit": fit}
            if fit:
                print(f"  {model:<9s}: slope={fit['slope']:+.3f} F1-gain per F1-text  "
                      f"R2={fit['r2']:.3f}  slope_p={fit['slope_p'] if fit['slope_p'] is not None else float('nan'):.3f}  "
                      f"(n_backbones={len(pts)})")
        else:
            print(f"  {model:<9s}: only {len(pts)} backbone points, need >=3")

    out = {"dataset": a.dataset, "rows": rows,
           "holm_adjusted_p": {f"{k[0]}/{k[1]}": v for k, v in adj.items()},
           "trends": {m: {"points": t["points"], "fit": t["fit"]} for m, t in trends.items()}}
    prefix = a.save_prefix or f"dose_response_{a.dataset}"
    save = od / f"{prefix}.json"
    save.write_text(json.dumps(out, indent=2))
    # tidy CSV for plotting
    csv_path = od / f"{prefix}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backbone", "label", "text_F1", "gated_gain", "coattn_gain", "caption_gain",
                    "gated_p", "coattn_p", "caption_p"])
        for r in rows:
            w.writerow([r["backbone"], r["label"], r.get("text_F1"),
                        r.get("gated_gain"), r.get("coattn_gain"), r.get("caption_gain"),
                        r.get("gated_paired_p"), r.get("coattn_paired_p"), r.get("caption_paired_p")])
    print(f"\nwrote {save}\nwrote {csv_path}")


if __name__ == "__main__":
    main()
