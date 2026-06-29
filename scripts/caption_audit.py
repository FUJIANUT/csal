"""Compute caption statistics for the audit table.

Outputs caption_audit.json with:
  mean_length, median_length, mean_overlap_jaccard,
  fraction_fallback, fraction_with_person_noun,
  fraction_with_location_noun
for each dataset.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_utils.conll_reader import read_conll  # noqa: E402

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

# Lightweight noun lists for the captioner audit. These are illustrative, not
# exhaustive; we report fractions in the appendix table.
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


def load_captions(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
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


def stats_for(dataset: str) -> dict:
    captions = load_captions(DATA_ROOT / "captions" / f"{dataset}.jsonl")
    samples = read_conll(DATA_ROOT / dataset / "test.txt")
    cap_lens, overlaps = [], []
    fallback = 0
    has_person = 0
    has_loc = 0
    n = 0
    for s in samples:
        c = captions.get(s.img_id, "").strip().lower()
        if not c or c == "a photo":
            fallback += 1
            continue
        toks = re.findall(r"[a-z]+", c)
        cap_lens.append(len(toks))
        cap_set = set(toks)
        tw_set = set(t.lower() for t in s.tokens if re.match(r"^[a-z]+$", t.lower()))
        overlaps.append(jaccard(cap_set, tw_set))
        if cap_set & PERSON_NOUNS:
            has_person += 1
        if cap_set & LOCATION_NOUNS:
            has_loc += 1
        n += 1
    total = len(samples)
    return {
        "test_total": total,
        "fallback_count": fallback,
        "fallback_frac": fallback / total if total else 0,
        "captioned_count": n,
        "mean_caption_length": round(mean(cap_lens), 2) if cap_lens else 0,
        "median_caption_length": int(median(cap_lens)) if cap_lens else 0,
        "mean_overlap_jaccard": round(mean(overlaps), 4) if overlaps else 0,
        "fraction_with_person_noun": round(has_person / n, 3) if n else 0,
        "fraction_with_location_noun": round(has_loc / n, 3) if n else 0,
    }


def main():
    out = {ds: stats_for(ds) for ds in ("twitter2015", "twitter2017")}
    p = ROOT / "results" / "caption_audit.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
