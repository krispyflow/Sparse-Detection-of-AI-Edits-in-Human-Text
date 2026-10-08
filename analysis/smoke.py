"""End-to-end smoke test: do the true (eps, k) labels flow through to HC?

Reads sentence scores, calibrates p-values on null-role documents, and for
each (level, theta) reports
    AUC        HC on edited test docs vs the same docs at eps = 0
    tau, r     mean z shift of edited sentences; r_hat = tau^2 / (2 log n)
    loc P/R    precision / recall of HC-threshold localization
    eps_hat    Storey estimate of the edited fraction, vs true eps
then compares k/sqrt(L) and k/L as predictors of the per-sentence z shift.

    uv run python analysis/smoke.py --scores data/samples/scores_gpt2.jsonl
"""

import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from detection.hc import hc_select, higher_criticism, storey_fraction
from detection.pvalues import NullCalibrator, p_to_z
from generation.text import read_jsonl


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def r2(x, y):
    return float(np.corrcoef(x, y)[0, 1] ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="data/samples/scores_gpt2.jsonl")
    ap.add_argument("--tail", default="lower", choices=["upper", "lower"],
                    help="direction of the edit effect on the score; lower for GPT-2 vs MLM infills")
    ap.add_argument("--out", default="analysis/out/smoke.md")
    args = ap.parse_args()

    rows = read_jsonl(args.scores)
    null = [r for r in rows if r["role"] == "null"]
    test = [r for r in rows if r["role"] == "test"]
    cal = NullCalibrator([r["score"] for r in null], [r["ntok"] for r in null], args.tail)
    p = cal.pvalues([r["score"] for r in test], [r["ntok"] for r in test])
    for r, pi in zip(test, p):
        r["p"], r["z"] = float(pi), float(p_to_z(pi, len(null)))

    docs = defaultdict(list)
    for r in test:
        docs[r["uid"]].append(r)
    stats = []
    for uid, ss in docs.items():
        ps = np.array([s["p"] for s in ss])
        lab = np.array([s["label"] for s in ss], bool)
        sel = hc_select(ps)
        stats.append({"level": ss[0]["level"], "theta": ss[0]["theta"], "eps": ss[0]["eps"],
                      "n": len(ss), "hc": higher_criticism(ps)[0],
                      "tp": int((sel & lab).sum()), "fp": int((sel & ~lab).sum()), "m": int(lab.sum()),
                      "eps_hat": storey_fraction(ps)})

    clean_z = np.array([r["z"] for r in test if r["label"] == 0])
    hc0 = [s["hc"] for s in stats if s["theta"] is None]
    n_bar = np.mean([s["n"] for s in stats])
    lines = [f"# Smoke test: {rows[0]['scorer']} scores ({args.tail} tail), {len(hc0)} test docs, "
             f"{len(null)} null sentences, mean n = {n_bar:.1f}\n",
             "| level | theta | eps (mean) | m (mean) | AUC vs eps=0 | tau_hat | r_hat | loc precision | loc recall | eps_hat |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for s in stats:
        if s["theta"] is not None:
            groups[(s["level"], s["theta"])].append(s)
    for (level, theta), g in sorted(groups.items()):
        ez = np.array([r["z"] for r in test
                       if r["level"] == level and r["theta"] == theta and r["label"] == 1])
        tau = ez.mean() - clean_z.mean()
        r_hat = tau ** 2 / (2 * np.log(n_bar)) * np.sign(tau)
        tp, fp, m = (sum(s[k] for s in g) for k in ("tp", "fp", "m"))
        lines.append(f"| {level} | {theta} | {np.mean([s['eps'] for s in g]):.3f} | "
                     f"{np.mean([s['m'] for s in g]):.1f} | {auc([s['hc'] for s in g], hc0):.2f} | "
                     f"{tau:+.2f} | {r_hat:+.2f} | {tp / max(1, tp + fp):.2f} | {tp / m:.2f} | "
                     f"{np.mean([s['eps_hat'] for s in g]):.3f} |")

    # Signal scaling: does the z shift track k/sqrt(L) or k/L? One row per unique edited sentence.
    seen = {}
    for r in test:
        if r["label"] == 1:
            seen[(r["doc_id"], r["idx"], r["level"])] = r
    base = {(r["doc_id"], r["idx"]): r["z"] for r in test if r["theta"] is None}
    k = np.array([r["k"] for r in seen.values()], float)
    L = np.array([r["L"] for r in seen.values()], float)
    dz = np.array([r["z"] - base[(r["doc_id"], r["idx"])] for r in seen.values()])
    lines += ["", f"Per-sentence shift z(edited) - z(original), {len(dz)} edited sentences:",
              f"- R^2 on k/sqrt(L): {r2(k / np.sqrt(L), dz):.3f}",
              f"- R^2 on k/L:       {r2(k / L, dz):.3f}",
              f"- mean shift by level: " + ", ".join(
                  f"{lv} {np.mean([d for d, key in zip(dz, seen) if key[2] == lv]):+.2f}"
                  for lv in sorted({key[2] for key in seen}))]
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
