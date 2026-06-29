"""Print dataset statistics for sanity checking against the original papers."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_utils.conll_reader import read_conll  # noqa: E402

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
IMG_ROOT = DATA_ROOT / "images"


def entity_counts(samples):
    c = Counter()
    for s in samples:
        for tag in s.tags:
            if tag.startswith("B-"):
                c[tag[2:]] += 1
    return c


def main() -> None:
    for ds in ("twitter2015", "twitter2017"):
        print(f"\n===== {ds} =====")
        for split in ("train", "valid", "test"):
            samples = read_conll(DATA_ROOT / ds / f"{split}.txt")
            ec = entity_counts(samples)
            total = sum(ec.values())
            tok_total = sum(len(s.tokens) for s in samples)
            img_dir = IMG_ROOT / ds
            missing = sum(
                1 for s in samples if not (img_dir / f"{s.img_id}.jpg").exists()
            )
            print(
                f"  {split:5s}  tweets={len(samples):5d}  tokens={tok_total:7d}  "
                f"entities={total:5d}  PER={ec['PER']:4d}  LOC={ec['LOC']:4d}  "
                f"ORG={ec['ORG']:4d}  MISC={ec['MISC']:4d}  "
                f"missing_img={missing}"
            )


if __name__ == "__main__":
    main()
