"""Stream human documents from C4 (en, April 2019 Common Crawl) and split into sentences.

Documents are assigned role "null" or "test" by a hash of their URL, so the
assignment is stable no matter how many documents are fetched.

    uv run python data/fetch_c4.py --n-docs 40 --out data/samples/human_docs.jsonl
"""

import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset

from generation.text import split_sentences, words, write_jsonl


def role_for(url, null_frac):
    h = int(hashlib.sha256(url.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "null" if h < null_frac else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=40)
    ap.add_argument("--min-sents", type=int, default=15)
    ap.add_argument("--max-sents", type=int, default=60)
    ap.add_argument("--min-words", type=int, default=6, help="drop shorter sentences")
    ap.add_argument("--null-frac", type=float, default=0.5)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--out", default="data/samples/human_docs.jsonl")
    args = ap.parse_args()

    ds = load_dataset("allenai/c4", "en", split=args.split, streaming=True)
    docs = []
    for i, row in enumerate(ds):
        sents = [s for s in split_sentences(row["text"]) if len(words(s)) >= args.min_words]
        if not args.min_sents <= len(sents) <= args.max_sents:
            continue
        docs.append({
            "doc_id": f"c4-{args.split}-{i}",
            "source": "c4",
            "url": row["url"],
            "timestamp": row["timestamp"],
            "role": role_for(row["url"], args.null_frac),
            "sentences": sents,
        })
        if len(docs) == args.n_docs:
            break
    write_jsonl(args.out, docs)
    n_null = sum(d["role"] == "null" for d in docs)
    print(f"wrote {len(docs)} docs ({n_null} null, {len(docs) - n_null} test) to {args.out}")


if __name__ == "__main__":
    main()
