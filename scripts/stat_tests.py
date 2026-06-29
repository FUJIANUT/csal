"""Statistical tests for the multi-seed evaluation.

For each (dataset) and each pair (method_a, method_b) we report:
  - Welch's two-sample t-test on F1 across seeds (independent)
  - Paired t-test on F1 across the same set of seeds
  - Bootstrap 95% CI on the per-method mean F1 (10 000 resamples)

Outputs are written to results/stats.md.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]


def parse_test_f1(log_path: Path) -> float | None:
    if not log_path.exists():
        return None
    text = log_path.read_text(errors="ignore")
    m = re.search(r"TEST\s+P=([\d.]+)\s+R=([\d.]+)\s+F1=([\d.]+)", text)
    return float(m.group(3)) if m else None


def collect():
    """Return dict[(method, dataset)] = dict[seed] = f1."""
    data = defaultdict(dict)
    # BERT-CRF
    for d in (ROOT / "outputs").iterdir():
        if not d.is_dir():
            continue
        # canonical name
        name = d.name
        if "ascg_v2" in name or "ascg_t15_kl0" in name or "ascg_v1_kl0" in name \
           or "ascg_v1_lr3e5" in name or "ascg_hgat" in name or "ascg_hybrid" in name \
           or "ascg_nocap" in name:
            continue  # only main 3 methods
        if name == "bert_crf" or name.startswith("bertcrf_seed"):
            method = "BERT-CRF"
        elif name == "bert_resnet_gated" or name.startswith("gated_seed"):
            method = "Gated"
        elif name == "ascg_v1" or name.startswith("ascg_v1_seed"):
            method = "ASCG-v1"
        else:
            continue
        for ds_dir in d.iterdir():
            if not ds_dir.is_dir():
                continue
            log = ds_dir / "train_log.txt"
            args_file = ds_dir / "args.json"
            if not (log.exists() and args_file.exists()):
                continue
            import json
            args = json.loads(args_file.read_text())
            seed = args.get("seed", 42)
            f1 = parse_test_f1(log)
            if f1 is not None:
                data[(method, ds_dir.name)][seed] = f1
    return data


# --- statistics primitives ---------------------------------------------------

def mean(xs):
    return sum(xs) / len(xs)


def var(xs):
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / max(len(xs) - 1, 1)


def stdev(xs):
    return math.sqrt(var(xs))


def welch_t(a, b):
    """Welch's t for unequal variances."""
    ma, mb = mean(a), mean(b)
    va, vb = var(a), var(b)
    na, nb = len(a), len(b)
    if va / na + vb / nb == 0:
        return 0.0, 0.0, na + nb - 2
    t = (ma - mb) / math.sqrt(va / na + vb / nb)
    df_num = (va / na + vb / nb) ** 2
    df_den = (va / na) ** 2 / max(na - 1, 1) + (vb / nb) ** 2 / max(nb - 1, 1)
    df = df_num / df_den if df_den > 0 else na + nb - 2
    return t, df


def paired_t(a, b):
    """Paired t-test on aligned arrays a[i], b[i]."""
    diffs = [ai - bi for ai, bi in zip(a, b)]
    md = mean(diffs)
    sd = stdev(diffs)
    n = len(diffs)
    if sd == 0:
        return 0.0, n - 1
    t = md / (sd / math.sqrt(n))
    return t, n - 1


def t_to_p_two_sided(t, df):
    """Approximate two-sided p-value from t and df using a simple
    Student-t survival function (Abramowitz & Stegun)."""
    if df <= 0:
        return 1.0
    x = df / (df + t * t)
    a = df / 2
    b = 0.5
    return _incomplete_beta(x, a, b)


def _incomplete_beta(x, a, b):
    """Regularised incomplete beta via continued fraction (Numerical Recipes)."""
    if x <= 0 or x >= 1:
        return 0.0
    bt = math.exp(_log_gamma(a + b) - _log_gamma(a) - _log_gamma(b)
                  + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(x, a, b) / a
    return 1 - bt * _betacf(1 - x, b, a) / b


def _log_gamma(z):
    return math.lgamma(z)


def _betacf(x, a, b, max_iter=200, eps=1e-9):
    qab = a + b; qap = a + 1; qam = a - 1
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        if abs(d) < 1e-30: d = 1e-30
        c = 1 + aa / c
        if abs(c) < 1e-30: c = 1e-30
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        if abs(d) < 1e-30: d = 1e-30
        c = 1 + aa / c
        if abs(c) < 1e-30: c = 1e-30
        d = 1 / d
        del_ = d * c
        h *= del_
        if abs(del_ - 1) < eps:
            break
    return h


def bootstrap_ci(xs, n_boot=10_000, ci=0.95, seed=0):
    import random
    random.seed(seed)
    n = len(xs)
    boots = []
    for _ in range(n_boot):
        sample = [xs[random.randrange(n)] for _ in range(n)]
        boots.append(mean(sample))
    boots.sort()
    lo = boots[int((1 - ci) / 2 * n_boot)]
    hi = boots[int((1 - (1 - ci) / 2) * n_boot) - 1]
    return lo, hi


def paired_bootstrap_p(a, b, n_boot=10_000, seed=0):
    """Paired bootstrap test.  Resample paired differences with replacement;
    p-value = fraction of resampled means on opposite side of zero from the
    observed mean difference."""
    import random
    random.seed(seed)
    diffs = [ai - bi for ai, bi in zip(a, b)]
    obs = mean(diffs)
    if obs == 0:
        return 1.0
    n = len(diffs)
    count = 0
    for _ in range(n_boot):
        sample = [diffs[random.randrange(n)] for _ in range(n)]
        m = mean(sample)
        if obs > 0 and m <= 0:
            count += 1
        elif obs < 0 and m >= 0:
            count += 1
    return count / n_boot


def approx_randomization_p(a, b, n_perm=10_000, seed=0):
    """Approximate randomization test.  For each permutation, randomly swap
    labels for each seed independently; p-value = fraction of permuted
    differences at least as extreme (in absolute value) as the observed."""
    import random
    random.seed(seed)
    diffs = [ai - bi for ai, bi in zip(a, b)]
    obs = abs(mean(diffs))
    n = len(diffs)
    count = 0
    for _ in range(n_perm):
        perm_diffs = [d if random.random() < 0.5 else -d for d in diffs]
        if abs(mean(perm_diffs)) >= obs:
            count += 1
    return count / n_perm


def cohens_d(a, b):
    """Cohen's d = (mean_A - mean_B) / pooled_std,
    where pooled_std = sqrt((var_A + var_B) / 2)."""
    va, vb = var(a), var(b)
    pooled = math.sqrt((va + vb) / 2)
    if pooled == 0:
        return 0.0
    return (mean(a) - mean(b)) / pooled


# --- main --------------------------------------------------------------------

def main():
    data = collect()

    out = []
    out.append("# Statistical analysis of multi-seed runs\n")
    out.append("Generated by `scripts/stat_tests.py`. Each method is matched to"
               " its log via `outputs/<dir>/<dataset>/train_log.txt`.\n")

    methods = ["BERT-CRF", "Gated", "ASCG-v1"]
    datasets = ["twitter2015", "twitter2017"]

    out.append("## Per-method summary\n")
    out.append("| Method | Dataset | n | Mean F1 | Std | 95% Bootstrap CI |")
    out.append("|---|---|---:|---:|---:|---|")
    for m in methods:
        for ds in datasets:
            seeds_f1 = data.get((m, ds), {})
            xs = list(seeds_f1.values())
            if not xs:
                continue
            mu = mean(xs); sd = stdev(xs)
            lo, hi = bootstrap_ci(xs)
            out.append(f"| {m} | {ds} | {len(xs)} | {mu:.4f} | {sd:.4f} | "
                       f"[{lo:.4f}, {hi:.4f}] |")
    out.append("")

    out.append("## Pairwise tests\n")
    out.append("Welch is the two-sample t-test on the seed-level F1 arrays."
               " Paired-t requires the same seeds across both methods; if seeds"
               " do not perfectly align we restrict to the intersection.\n")
    out.append("| Dataset | A vs B | n_paired | mean(A-B) | "
               "Welch t | Welch p | Paired t | Paired p | "
               "Bootstrap p | Randomization p | Cohen's d |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds in datasets:
        for i, ma in enumerate(methods):
            for mb in methods[i + 1:]:
                a_seeds = data.get((ma, ds), {})
                b_seeds = data.get((mb, ds), {})
                # full arrays for Welch
                a_all = list(a_seeds.values()); b_all = list(b_seeds.values())
                if len(a_all) < 2 or len(b_all) < 2:
                    continue
                t_w, df_w = welch_t(a_all, b_all)
                p_w = t_to_p_two_sided(t_w, df_w)
                # paired arrays
                shared = sorted(set(a_seeds) & set(b_seeds))
                a_p = [a_seeds[s] for s in shared]
                b_p = [b_seeds[s] for s in shared]
                if len(shared) >= 2:
                    t_p, df_p = paired_t(a_p, b_p)
                    p_p = t_to_p_two_sided(t_p, df_p)
                    md = mean([ai - bi for ai, bi in zip(a_p, b_p)])
                    p_boot = paired_bootstrap_p(a_p, b_p)
                    p_rand = approx_randomization_p(a_p, b_p)
                    cd = cohens_d(a_p, b_p)
                else:
                    t_p = p_p = md = float("nan")
                    p_boot = p_rand = cd = float("nan")
                out.append(
                    f"| {ds} | {ma} vs {mb} | {len(shared)} | {md:+.4f} | "
                    f"{t_w:+.2f} | {p_w:.3f} | {t_p:+.2f} | {p_p:.3f} | "
                    f"{p_boot:.4f} | {p_rand:.4f} | {cd:+.2f} |")

    out.append("")
    out.append("## Effect sizes and non-parametric tests\n")
    out.append("- **Bootstrap p**: Paired bootstrap test (10,000 resamples). "
               "Resamples the paired differences with replacement and computes "
               "the fraction of resampled means on the opposite side of zero "
               "from the observed mean. Does not assume normality.")
    out.append("- **Randomization p**: Approximate randomization test "
               "(10,000 permutations). For each permutation, randomly swaps "
               "method labels for each seed independently. The p-value is the "
               "fraction of permuted mean differences at least as extreme "
               "(in absolute value) as the observed difference. "
               "Distribution-free.")
    out.append("- **Cohen's d**: Standardized effect size = "
               "(mean_A - mean_B) / pooled_std. Conventional thresholds: "
               "|d| < 0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, "
               "> 0.8 large.")
    out.append("")

    out.append("\n## Per-seed F1 (for transparency)\n")
    for ds in datasets:
        out.append(f"### {ds}\n")
        all_seeds = sorted({s for m in methods for s in data.get((m, ds), {})})
        out.append("| Seed | " + " | ".join(methods) + " |")
        out.append("|---|" + "|".join(["---"] * len(methods)) + "|")
        for s in all_seeds:
            row = [str(s)]
            for m in methods:
                v = data.get((m, ds), {}).get(s)
                row.append(f"{v:.4f}" if v is not None else "—")
            out.append("| " + " | ".join(row) + " |")
        out.append("")

    text = "\n".join(out)
    print(text)
    out_path = ROOT / "results" / "stats.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)


if __name__ == "__main__":
    main()
