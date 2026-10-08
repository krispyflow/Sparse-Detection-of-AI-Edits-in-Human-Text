"""Build the edit bank: every test sentence edited once at every strength level.

Editor: masked infilling with an MLM. For level f, k = max(1, round(f * L))
word positions are chosen at random and replaced one at a time, left to right,
by the MLM's most probable word that differs from the original. Each fill sees
the previous and next sentence as context, so the edit fits its paragraph.
Taking the top fill (not a sample) pushes the sentence toward high-likelihood
text, which mimics the direction of LLM polishing.

Infilling makes only 1:1 word swaps, so k (and `changed`) are exact by
position. The bank also stores k_diff from generation.text.word_diff, the
routine the prompted-polishing editor must rely on; comparing k_diff to k here
measures how well diff recovery works (it over-counts at high strength).

    uv run python generation/edit_bank.py --docs data/samples/human_docs.jsonl \
        --out data/samples/edit_bank.jsonl
"""

import argparse
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from generation.text import read_jsonl, word_diff, words, write_jsonl

LEVELS = {"k10": 0.10, "k25": 0.25, "k50": 0.50}
_CORE = re.compile(r"^(\W*)([A-Za-z][A-Za-z'-]*[A-Za-z]|[A-Za-z])(\W*)$")


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


class MLMEditor:
    def __init__(self, name="roberta-base"):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForMaskedLM.from_pretrained(name).to(device()).eval()
        # Vocabulary ids that start a new word and are purely alphabetic.
        vocab = self.tok.convert_ids_to_tokens(range(len(self.tok)))
        self.word_ids = torch.tensor(
            [i for i, t in enumerate(vocab) if t.startswith("Ġ") and t[1:].isalpha()],
            device=device())

    @torch.no_grad()
    def fill(self, left, original, right):
        text = f"{left}{self.tok.mask_token}{right}"
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=512).to(device())
        pos = (enc.input_ids[0] == self.tok.mask_token_id).nonzero()
        if len(pos) == 0:  # mask truncated away
            return None
        logits = self.model(**enc).logits[0, pos[0, 0]]
        cand = self.word_ids[logits[self.word_ids].argsort(descending=True)[:20]]
        for c in self.tok.convert_ids_to_tokens(cand.tolist()):
            w = c[1:]
            if w.lower() != original.lower():
                return w.capitalize() if original[0].isupper() else w
        return None

    def edit(self, sentence, k, rng, prev="", nxt=""):
        ws = words(sentence)
        editable = [i for i, w in enumerate(ws) if _CORE.match(w)]
        targets = sorted(rng.sample(editable, min(k, len(editable))))
        for i in targets:
            pre, core, post = _CORE.match(ws[i]).groups()
            left = " ".join(filter(None, [prev, " ".join(ws[:i])])) + " " + pre
            right = post + " " + " ".join(filter(None, [" ".join(ws[i + 1:]), nxt]))
            new = self.fill(left.lstrip(), core, right.rstrip())
            if new is not None:
                ws[i] = pre + new + post
        return " ".join(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/samples/human_docs.jsonl")
    ap.add_argument("--out", default="data/samples/edit_bank.jsonl")
    ap.add_argument("--editor", default="roberta-base")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    editor = MLMEditor(args.editor)
    rows = []
    docs = [d for d in read_jsonl(args.docs) if d["role"] == "test"]
    for di, d in enumerate(docs):
        sents = d["sentences"]
        for j, s in enumerate(sents):
            L = len(words(s))
            for level, f in LEVELS.items():
                rng = random.Random(f"{args.seed}|{d['doc_id']}|{j}|{level}")
                k_target = max(1, round(f * L))
                edited = editor.edit(s, k_target, rng,
                                     prev=sents[j - 1] if j else "",
                                     nxt=sents[j + 1] if j + 1 < len(sents) else "")
                k_diff, _ = word_diff(s, edited)
                changed = [i for i, (a, b) in enumerate(zip(words(s), words(edited))) if a != b]
                k = len(changed)
                rows.append({"doc_id": d["doc_id"], "idx": j, "level": level,
                             "editor": editor.name, "L": L, "k_target": k_target,
                             "k": k, "k_diff": k_diff, "changed": changed, "original": s, "edited": edited})
        print(f"[{di + 1}/{len(docs)}] {d['doc_id']}: {len(sents)} sentences", flush=True)
    write_jsonl(args.out, rows)
    print(f"wrote {len(rows)} edits to {args.out}")


if __name__ == "__main__":
    main()
