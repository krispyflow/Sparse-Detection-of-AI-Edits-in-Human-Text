"""Sentence splitting, JSONL helpers, and the word diff used to recover k."""

import difflib
import json
import re

_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text):
    out = []
    for para in text.split("\n"):
        out.extend(s.strip() for s in _SPLIT.split(para) if s.strip())
    return out


def words(sentence):
    return sentence.split()


def word_diff(original, edited):
    """Return (k, changed) where changed are indices into the original words.

    k counts original words that were replaced or deleted, plus inserted words
    that have no original counterpart. Masked infilling only produces 1:1
    replacements, so there k is exact; for prompted polishing it is the
    standard word-level edit count.
    """
    a, b = words(original), words(edited)
    changed, k = [], 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        changed.extend(range(i1, i2))
        k += max(i2 - i1, j2 - j1)
    return k, changed


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
