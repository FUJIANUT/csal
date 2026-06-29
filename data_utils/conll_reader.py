"""Read UMT-style CoNLL MNER files.

File format (one tweet = one block, blocks separated by blank line):
    IMGID:1015799
    RT          O
    @JayKenMinaj O
    ...
    Zimmerman   I-PER

Tags use BIO with entity types {PER, LOC, ORG, OTHER}.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MNERSample:
    img_id: str
    tokens: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


CANONICAL_LABELS = ("PER", "LOC", "ORG", "MISC")
TAG_ALIAS = {"OTHER": "MISC"}  # Twitter-2015 uses OTHER; Twitter-2017 uses MISC.


def _canonicalize(tag: str) -> str:
    if tag == "O":
        return tag
    prefix, _, ent = tag.partition("-")
    if prefix in ("B", "I") and ent in TAG_ALIAS:
        return f"{prefix}-{TAG_ALIAS[ent]}"
    return tag


def read_conll(path: str | Path) -> list[MNERSample]:
    samples: list[MNERSample] = []
    cur: MNERSample | None = None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip():
                if cur is not None and cur.tokens:
                    samples.append(cur)
                cur = None
                continue
            if line.startswith("IMGID:"):
                if cur is not None and cur.tokens:
                    samples.append(cur)
                cur = MNERSample(img_id=line[len("IMGID:"):])
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                parts = line.split()
                if len(parts) != 2:
                    continue
            tok, tag = parts
            if cur is None:
                cur = MNERSample(img_id="")
            cur.tokens.append(tok)
            cur.tags.append(_canonicalize(tag))
    if cur is not None and cur.tokens:
        samples.append(cur)
    return samples


def collect_label_set(samples: list[MNERSample]) -> list[str]:
    labels = set()
    for s in samples:
        labels.update(s.tags)
    return sorted(labels)
