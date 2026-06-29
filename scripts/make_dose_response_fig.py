"""Render the backbone-strength dose-response figure for the TACL revision.

Reads dose_response_twitter2017.json (produced by dose_response_analysis.py)
and plots multimodal-fusion gain (y) vs text-only F1 (x) for the three fusion
designs, with the zero line and per-design OLS trend.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/backbone/dose_response_twitter2017.json")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/backbone/fig_dose_response.pdf")
d = json.loads(src.read_text())
rows = d["rows"]
import os
_excl = os.environ.get("EXCLUDE", "")
if _excl:
    excl = set(_excl.split(","))
    rows = [r for r in rows if r["backbone"] not in excl]
    print(f"excluded {excl}; {len(rows)} backbones remain")

x = [100*r["text_F1"] for r in rows]
labels = [r["label"] for r in rows]
series = {
    "Gated cross-attn": ("gated_gain", "gated_paired_p", "o", "#1f77b4"),
    "Co-attention (Zhang'18)": ("coattn_gain", "coattn_paired_p", "s", "#ff7f0e"),
    "Caption-bridged (ASCG)": ("caption_gain", "caption_paired_p", "^", "#2ca02c"),
}

plt.rcParams.update({"font.size": 11, "figure.figsize": (7, 4.6)})
fig, ax = plt.subplots()
ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.6)

import numpy as np
for name, (gk, pk, mk, col) in series.items():
    xs, ys, sig = [], [], []
    for r in rows:
        if r.get(gk) is not None and r.get("text_F1") is not None:
            xs.append(100*r["text_F1"]); ys.append(100*r[gk])
            p = r.get(pk)
            sig.append(p is not None and p < 0.05)
    ax.plot(xs, ys, mk, color=col, label=name, ms=9, alpha=0.9, ls="none")
    # faint OLS trend line across the x-range -> conveys near-zero slope
    if len(xs) >= 2:
        b, a = np.polyfit(xs, ys, 1)
        xr = np.array([min(xs), max(xs)])
        ax.plot(xr, b*xr + a, "-", color=col, lw=1.1, alpha=0.45)
    # mark significant points with filled red edge
    for xi, yi, s in zip(xs, ys, sig):
        if s:
            ax.plot(xi, yi, mk, color=col, ms=13, mfc="none", mec="red", mew=1.8)

# annotate backbones
for xi, lab in zip(x, labels):
    ax.annotate(lab.replace("-base","").replace("-v3",""), (xi, 0.55),
                rotation=40, fontsize=8, ha="left", va="bottom", color="gray")

ax.set_xlabel("Text-only backbone F1 on Twitter-2017 (%)")
ax.set_ylabel("Multimodal fusion gain over text-only (F1 pts)")
ax.set_title(f"Multimodal-fusion gain vs. text-backbone strength\n({len(rows)} backbones × 3 fusion designs, 5 seeds each; T-2017)")
ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.25)
# red-circle legend note
ax.annotate("red ring = nominal p<0.05", (0.98, 0.03), xycoords="axes fraction",
            ha="right", va="bottom", fontsize=8, color="red")
fig.tight_layout()
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
print(f"wrote {out} and .png")
