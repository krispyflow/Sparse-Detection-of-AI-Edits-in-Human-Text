"""Per-sentence scores from a causal LM: mean token log-probability of each
sentence given the sentences before it in the same document. Higher = more
predictable = more AI-like. This is the perplexity baseline; Fast-DetectGPT,
Binoculars and the ModernBERT classifier should write the same output shape.

Output: one row per (document, sentence), keyed by a document `uid` so that
re-draws of the same source document stay distinct.

    uv run python detection/score_lm.py --docs data/samples/assembled.jsonl \
        --out data/samples/scores_gpt2.jsonl
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from generation.text import read_jsonl, write_jsonl


def doc_uid(d):
    return f"{d['doc_id']}|{d['theta']}|{d['level']}|{d['seed']}"


class LMScorer:
    def __init__(self, name="gpt2", max_ctx=1024):
        self.name = name
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).to(self.dev).eval()
        self.max_ctx = max_ctx
        self.cache = {}  # (prefix, sentence) -> score; most sentences recur across re-draws

    @torch.no_grad()
    def score_doc(self, sentences):
        """Mean log p(token) for each sentence, conditioned on the document prefix."""
        bos = [self.tok.bos_token_id]
        pieces = [self.tok(("" if j == 0 else " ") + s).input_ids for j, s in enumerate(sentences)]
        ids, spans = list(bos), []
        for p in pieces:
            spans.append((len(ids), len(ids) + len(p)))
            ids += p
        ids = torch.tensor(ids, device=self.dev)
        logp = torch.empty(len(ids), device=self.dev)
        # Slide a window so long documents fit; each window scores its second half.
        stride = self.max_ctx // 2
        for start in range(0, max(1, len(ids) - 1), stride):
            lo = max(0, start + stride - self.max_ctx)
            window = ids[lo:start + stride + 1]
            out = self.model(window[None, :-1]).logits[0].log_softmax(-1)
            tok_lp = out.gather(1, window[1:, None])[:, 0]
            keep_from = start - lo
            logp[start + 1:start + 1 + len(tok_lp) - keep_from] = tok_lp[keep_from:]
        return [logp[a:b].mean().item() for a, b in spans], [b - a for a, b in spans]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/samples/assembled.jsonl")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--out", default="data/samples/scores_gpt2.jsonl")
    args = ap.parse_args()

    scorer = LMScorer(args.model)
    docs = read_jsonl(args.docs)
    rows, seen = [], {}
    for i, d in enumerate(docs):
        texts = tuple(s["text"] for s in d["sentences"])
        if texts not in seen:  # identical documents (e.g. eps = 0 copies) score identically
            seen[texts] = scorer.score_doc(list(texts))
        scores, ntok = seen[texts]
        uid = doc_uid(d)
        for s, sc, nt in zip(d["sentences"], scores, ntok):
            rows.append({"uid": uid, "doc_id": d["doc_id"], "role": d["role"], "n": d["n"],
                         "theta": d["theta"], "eps": d["eps"], "level": d["level"], "seed": d["seed"],
                         "idx": s["idx"], "label": s["label"], "L": s["L"], "k": s["k"],
                         "ntok": nt, "score": sc, "scorer": scorer.name})
        if (i + 1) % 100 == 0:
            print(f"[{i + 1}/{len(docs)}]", flush=True)
    write_jsonl(args.out, rows)
    print(f"wrote {len(rows)} sentence scores to {args.out}")


if __name__ == "__main__":
    main()
