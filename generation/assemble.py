"""Assemble labelled documents at exact (theta, level) from the edit bank.

For a test document with n sentences, m = max(1, round(n ** (1 - theta)))
sentences are chosen with `seed` and swapped for their edited version at
`level`. Because every sentence already has an edit at every level, any
(theta, level, seed) is a cheap re-draw; nothing is regenerated. Null-role
documents pass through untouched (eps = 0) for p-value calibration, and each
test document also appears once at eps = 0 so detection has a matched negative.

    uv run python generation/assemble.py --thetas 0.3 0.5 0.7 --levels k10 k25 k50 \
        --seeds 0 1 2 --out data/samples/assembled.jsonl
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generation.contract import check_doc
from generation.text import read_jsonl, words, write_jsonl


def unedited(d, seed=None):
    sents = [{"idx": j, "text": s, "label": 0, "L": len(words(s)), "k": 0}
             for j, s in enumerate(d["sentences"])]
    return {"doc_id": d["doc_id"], "source": d["source"], "role": d["role"], "n": len(sents),
            "theta": None, "eps_target": 0.0, "m": 0, "eps": 0.0,
            "level": None, "editor": None, "seed": seed, "sentences": sents}


def assemble(d, bank, theta, level, seed):
    """bank maps (doc_id, idx, level) -> edit-bank row."""
    out = unedited(d, seed)
    n = out["n"]
    eps_target = n ** -theta
    m = max(1, round(n * eps_target))
    chosen = random.Random(f"{seed}|{d['doc_id']}|{theta}|{level}").sample(range(n), m)
    editor = None
    for j in chosen:
        e = bank[(d["doc_id"], j, level)]
        out["sentences"][j].update(text=e["edited"], label=1, k=e["k"])
        editor = e["editor"]
    out.update(theta=theta, eps_target=eps_target, m=m, eps=m / n, level=level, editor=editor)
    return check_doc(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/samples/human_docs.jsonl")
    ap.add_argument("--bank", default="data/samples/edit_bank.jsonl")
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--levels", nargs="+", default=["k10", "k25", "k50"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="data/samples/assembled.jsonl")
    args = ap.parse_args()

    bank = {(r["doc_id"], r["idx"], r["level"]): r for r in read_jsonl(args.bank)}
    out = []
    for d in read_jsonl(args.docs):
        out.append(check_doc(unedited(d)))
        if d["role"] != "test":
            continue
        for theta in args.thetas:
            for level in args.levels:
                for seed in args.seeds:
                    out.append(assemble(d, bank, theta, level, seed))
    write_jsonl(args.out, out)
    print(f"wrote {len(out)} documents to {args.out}")


if __name__ == "__main__":
    main()
