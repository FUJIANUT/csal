"""Equivalence (TOST), bootstrap CIs, power/MDE, and ladder-slope statistics for
the backbone audit -- everything needed to turn "p>0.05" into a defensible null.

All computed from the saved 5-seed test-F1 arrays in outputs_backbone/. No
retraining. Outputs a JSON + a human-readable summary.

TOST: pre-specified equivalence margin Delta = 0.5 F1 (below the smallest
published in-domain MNER gain). We test H0: |mean gain| >= Delta against
H1: |mean gain| < Delta via two one-sided paired t-tests; equivalence is
declared when p_TOST = max(p_lower, p_upper) < 0.05.
"""
from __future__ import annotations
import json, re, math
from pathlib import Path
from statistics import mean, stdev

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "outputs_backbone"
OUT_DIR = REPO_ROOT / "results" / "backbone"
SEEDS = [42, 123, 456, 789, 1024]
BACKBONES = [("bertbase", "BERT-base"), ("roberta", "RoBERTa-base"),
             ("electra", "ELECTRA-base"), ("debertabase", "DeBERTa-v3-base")]
FUSIONS = ["gated", "coattn", "caption"]
DELTA = 0.5          # equivalence margin in F1 points
ALPHA = 0.05

try:
    from scipy import stats as st
    def t_sf(t, df): return st.t.sf(t, df)
    def t_ppf(p, df): return st.t.ppf(p, df)
except Exception:                       # fallback: normal approx if scipy missing
    def t_sf(t, df): return 0.5 * math.erfc(t / math.sqrt(2))
    def t_ppf(p, df):
        # Acklam approximation (df ignored -> normal); adequate for reporting
        a=[-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,
           1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00]
        b=[-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,
           6.680131188771972e+01,-1.328068155288572e+01]
        c=[-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,
           -2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00]
        d=[7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,
           3.754408661907416e+00]
        pl=0.02425
        if p<pl:
            q=math.sqrt(-2*math.log(p)); return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        if p<=1-pl:
            q=p-0.5; r=q*q
            return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
        q=math.sqrt(-2*math.log(1-p)); return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)


def f1_of(tag, model, seed):
    p = ROOT / f"bb_{tag}_{model}_seed{seed}" / "twitter2017" / "train_log.txt"
    if not p.exists():
        return None
    m = re.findall(r"^TEST.*?F1=([0-9.]+)", p.read_text(errors="ignore"), re.M)
    return 100.0 * float(m[-1]) if m else None


def paired_gains(tag, fusion):
    g = []
    for s in SEEDS:
        a, b = f1_of(tag, fusion, s), f1_of(tag, "text", s)
        if a is not None and b is not None:
            g.append(a - b)
    return g


def boot_ci(xs, B=10000, lo=2.5, hi=97.5):
    # deterministic bootstrap: LCG so results are reproducible without Math.random
    n = len(xs); seed = 12345; out = []
    for _ in range(B):
        acc = 0.0
        for _ in range(n):
            seed = (1103515245 * seed + 12345) & 0x7fffffff
            acc += xs[seed % n]
        out.append(acc / n)
    out.sort()
    return out[int(lo/100*B)], out[int(hi/100*B)]


def _tost_p(xs, delta):
    n = len(xs); m = mean(xs); se = stdev(xs) / math.sqrt(n); df = n - 1
    p_low = t_sf((m - (-delta)) / se, df)
    p_up = t_sf(-((m - delta) / se), df)
    return max(p_low, p_up)


def tost(xs):
    n = len(xs); m = mean(xs); sd = stdev(xs); se = sd / math.sqrt(n); df = n - 1
    p_tost_05 = _tost_p(xs, 0.5)
    p_tost_10 = _tost_p(xs, 1.0)
    t0 = m / se; p_two = 2 * t_sf(abs(t0), df)
    mde = (t_ppf(1 - ALPHA/2, df) + t_ppf(0.80, df)) * se
    return dict(mean=m, sd=sd, se=se,
                p_tost_05=p_tost_05, equiv_05=bool(p_tost_05 < ALPHA),
                p_tost_10=p_tost_10, equiv_10=bool(p_tost_10 < ALPHA),
                p_two=p_two, mde=mde)


def ols_slope(xs, ys):
    n = len(xs); mx = mean(xs); my = mean(ys)
    sxx = sum((x-mx)**2 for x in xs); sxy = sum((x-mx)*(y-my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b*mx
    resid = [y - (a + b*x) for x, y in zip(xs, ys)]
    df = n - 2
    s2 = sum(r*r for r in resid) / df if df > 0 else float('nan')
    se_b = math.sqrt(s2 / sxx) if df > 0 else float('nan')
    t = b / se_b if se_b else float('nan')
    p = 2 * t_sf(abs(t), df) if df > 0 else float('nan')
    tc = t_ppf(0.975, df) if df > 0 else float('nan')
    return dict(slope=b, se=se_b, t=t, p=p, ci=(b-tc*se_b, b+tc*se_b), df=df)


def main():
    out = {"delta": DELTA, "cells": {}, "text_f1": {}, "slopes": {}}
    text_means = {}
    for tag, name in BACKBONES:
        tf = [f1_of(tag, "text", s) for s in SEEDS]
        tf = [x for x in tf if x is not None]
        text_means[tag] = mean(tf)
        out["text_f1"][tag] = dict(mean=mean(tf), sd=stdev(tf))
    print(f"{'cell':28s} {'gain':>7s} {'95% CI':>16s} {'pT.5':>6s} {'pT1':>6s} {'eq.5':>5s} {'eq1':>4s} {'MDE':>6s}")
    gains_by_fusion = {f: [] for f in FUSIONS}
    xs = [text_means[t] for t, _ in BACKBONES]
    for tag, name in BACKBONES:
        for f in FUSIONS:
            g = paired_gains(tag, f)
            if len(g) < 2:
                continue
            res = tost(g); ci = boot_ci(g)
            key = f"{name}+{f}"
            out["cells"][key] = dict(n=len(g), **res, ci=list(ci))
            gains_by_fusion[f].append(res["mean"])
            print(f"{key:28s} {res['mean']:+7.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]"
                  f" {res['p_tost_05']:6.3f} {res['p_tost_10']:6.3f}"
                  f" {str(res['equiv_05']):>5s} {str(res['equiv_10']):>4s} {res['mde']:6.2f}")
    print("\n--- backbone-ladder slope (gain vs text-F1, n=4) ---")
    for f in FUSIONS:
        ys = gains_by_fusion[f]
        if len(ys) == len(xs):
            s = ols_slope(xs, ys)
            out["slopes"][f] = s
            print(f"{f:10s} slope={s['slope']:+.3f} SE={s['se']:.3f} t={s['t']:+.2f}"
                  f" p={s['p']:.3f} 95%CI=[{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}] df={s['df']}")
    n5 = sum(1 for c in out["cells"].values() if c["equiv_05"])
    n10 = sum(1 for c in out["cells"].values() if c["equiv_10"])
    nc = len(out["cells"])
    print(f"\nequivalent at Delta=0.5: {n5}/{nc}   |   equivalent at Delta=1.0: {n10}/{nc}")
    mdes = sorted(c["mde"] for c in out["cells"].values())
    out["summary"] = dict(n_cells=nc, equiv_05=n5, equiv_10=n10,
                          median_mde=mdes[len(mdes)//2], max_mde=mdes[-1],
                          max_abs_gain=max(abs(c["mean"]) for c in out["cells"].values()))
    print(f"median MDE: {mdes[len(mdes)//2]:.2f} F1   max MDE: {mdes[-1]:.2f} F1   "
          f"max|gain|: {out['summary']['max_abs_gain']:.2f} F1")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "tost_power_twitter2017.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
