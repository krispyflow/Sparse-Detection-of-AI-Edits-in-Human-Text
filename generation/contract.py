"""The (epsilon, r) data contract.

Every artifact that flows downstream of generation/ is JSONL, one document per
line, and every document and sentence carries the fields below. Detection and
analysis code may assume these keys exist; if you add a stage, validate with
`check_doc` before writing.

Document-level keys
    doc_id       source document id (stable across all artifacts)
    source       "c4" | "wikipedia"
    role         "null"  -> never edited; used only to calibrate p-values
                 "test"  -> may contain edits
    n            number of sentences in the document
    theta        sparsity exponent, eps_target = n ** -theta (None for eps = 0)
    eps_target   n ** -theta, before rounding
    m            number of edited sentences = round(n * eps_target), >= 1 if theta set
    eps          realized fraction m / n  (exact; this is the one to plot)
    level        edit strength level name (e.g. "k10"), or None if m == 0
    editor       editor model id, or None if m == 0
    seed         RNG seed that chose which sentences were swapped in

Sentence-level keys (doc["sentences"] is a list of these)
    idx          position in document
    text         sentence as it appears in this artifact
    label        1 if this sentence is the edited version, else 0
    L            word count of the ORIGINAL sentence
    k            number of words changed, recovered by word diff (0 if label 0)

r is not stored: it is a property of (detector, level), estimated in
detection/ as r_hat = tau_hat**2 / (2 log n).
"""

DOC_KEYS = ("doc_id", "source", "role", "n", "theta", "eps_target", "m", "eps",
            "level", "editor", "seed", "sentences")
SENT_KEYS = ("idx", "text", "label", "L", "k")


def check_doc(doc):
    missing = [k for k in DOC_KEYS if k not in doc]
    if missing:
        raise ValueError(f"{doc.get('doc_id')}: missing doc keys {missing}")
    sents = doc["sentences"]
    if len(sents) != doc["n"]:
        raise ValueError(f"{doc['doc_id']}: n={doc['n']} but {len(sents)} sentences")
    for s in sents:
        missing = [k for k in SENT_KEYS if k not in s]
        if missing:
            raise ValueError(f"{doc['doc_id']}[{s.get('idx')}]: missing {missing}")
    m = sum(s["label"] for s in sents)
    if m != doc["m"]:
        raise ValueError(f"{doc['doc_id']}: m={doc['m']} but {m} labelled sentences")
    if doc["role"] == "null" and m:
        raise ValueError(f"{doc['doc_id']}: null document contains edits")
    if abs(doc["eps"] - m / doc["n"]) > 1e-12:
        raise ValueError(f"{doc['doc_id']}: eps does not equal m / n")
    if any(s["label"] and s["k"] < 1 for s in sents):
        raise ValueError(f"{doc['doc_id']}: edited sentence with k < 1")
    return doc
