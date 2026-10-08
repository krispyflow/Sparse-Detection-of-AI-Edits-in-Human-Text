# Sparse Detection of AI Edits in Human Text

STAT 236 final project, Fall 2026.

## 1. Project and the frozen framing

Much of today's web text is human writing that an LLM has polished, so the AI signal is
spread thinly over a few sentences of otherwise human documents. We treat this as
**rare/weak signal detection at the sentence level**. If a fraction ε = n^−θ of a document's
sentences are edited with strength r, when can we *detect* that the document was edited,
and when can we *localize* the edited sentences? Do real detectors on real text follow the
Donoho–Jin phase diagram? We then ask whether per-sentence posterior weights keep a
pretrained LM closer to the human distribution than document-level filtering does.

**Frozen decision:** the detection study (controlled data → p-values → HC → empirical
phase diagram) is the **protected core**. It must be finished and frozen by the end of
week 3. The training experiment is an **extension** that can be cut. If its gains are
small at 125M parameters, the detection study is a complete result on its own.

## 2. The (ε, r) data contract

Every artifact after `generation/` is JSONL with one document per line. Each document
and each sentence carries its ground truth. The canonical definition, with a validator,
is [`generation/contract.py`](generation/contract.py). In short:

- **document:** `doc_id, source, role (null|test), n, theta, eps_target, m, eps (= m/n exactly), level, editor, seed`
- **sentence:** `idx, text, label (0/1), L (original word count), k (words changed)`
- `null`-role documents are never edited. They exist only to calibrate p-values.
- `r` is never stored. It belongs to a (detector, level) pair and is estimated as
  r̂ = τ̂² / (2 log n), where τ̂ is the mean z-shift of edited sentences.
- Any new stage calls `check_doc` before writing. Downstream code may assume the keys exist.

## 3. Milestones

| Week | Deliverable | Core / ext. | Status |
|---|---|---|---|
| 0 (kickoff) | End-to-end spine on 40 docs: edits → contract → GPT-2 scores → p-values → HC | core | **done**, see below |
| 1 | Corpus at scale (C4 + pre-2020 Wikipedia); masked-infill edits at every level; prompted polishing at 3 levels with word-diff labels; several editors, one held out | core | |
| 2 | Scorers: Fast-DetectGPT, Binoculars, fine-tuned ModernBERT; empirical-null p-values; HC / min-p / sum; PC-adjusted HC; innovated HC; HC-threshold + FDR localization; ε̂ | core | HC / min-p / sum / BH / Storey done |
| 3 | Empirical phase diagram per detector vs theory and a Gaussian simulation at the same n. **Freeze detection results.** | core | |
| 3 | k/√L vs k/L signal-scaling test | core | first pass in smoke test |
| 4 | Five training arms (human, mixture, doc-weights, sentence-weights, oracle) on a 125M model with 2.5B tokens; random-edit vs LLM-chooses arm | **extension** | |
| 4 | Miscalibration (α ≠ detector prior) and selection-bias analysis | core: theory; ext.: empirics | |
| 5 | Report, presentation, website | core | |

## 4. Ownership

| Area | Driver | Notes |
|---|---|---|
| `generation/`: corpus, editors, contract | **TODO** | Everything downstream depends on this. Owns `data/README.md` licensing. |
| `detection/` + `analysis/`: scorers, HC, phase diagrams, selection bias | **TODO** | The statistical core of the report. |
| `training/`: five arms | **TODO** | Riskiest part; assign to whoever has GPU access. |
| `report/` | shared | |

## Layout

```
data/         fetch scripts, licenses (README), small committed samples
generation/   contract.py, sentence/diff utilities, edit bank, assembler
detection/    scorers -> p-values -> HC family
analysis/     smoke test now; phase diagrams later
training/     (week 4)
report/       write-up
tests/        Gaussian rare/weak tests for HC; contract tests
```

## Running it

Uses [uv](https://docs.astral.sh/uv/) with Python 3.11.

```
uv sync
make test     # unit tests, ~10 s
make smoke    # committed sample -> HC table in analysis/out/smoke.md, ~3 min
make sample   # re-fetch C4 + rebuild the edit bank, ~6 min
```

## Kickoff smoke test: what it showed

Run on 20 test docs (mean n ≈ 30), 543 null sentences, GPT-2 mean log-prob, RoBERTa top-1
infills. Full table in [`analysis/out/smoke.md`](analysis/out/smoke.md).

- **Labels flow through.** The z-shift of edited sentences grows steadily with strength
  (+0.29 / +0.64 / +1.07 for k10 / k25 / k50) and stays flat across θ, as it should.
  Detection AUC rises with strength and falls as θ makes the edits sparser (best 0.75 at
  k50, θ = 0.3).
- **The sign is reversed.** RoBERTa top-1 infills make sentences *less* likely under
  GPT-2. LLM polishing is expected to do the opposite. So each detector has a tail that
  depends on the (scorer, editor) pair, and it must be fixed before looking at test data
  (`NullCalibrator(tail=...)`). Masked infilling is a good control for k, but on its own
  it is not a stand-in for AI style.
- **The signal is very weak in r units.** r̂ ≤ 0.19 for perplexity. That lies under the
  detection boundary at most θ, which matches the AUCs near 0.5.

## Open decisions (team, this week)

1. **What is n?** Documents average about 30 sentences. That is too few for the
   asymptotic boundaries to mean much (log 30 ≈ 3.4), and ε = n^−θ only takes a few
   values. Options: (a) keep n = one document and lean on the Gaussian simulation at the
   same n; (b) pool sentences into larger units (same site or author, n ≈ 500), which
   keeps the per-author factor that PC-adjusted HC targets.
2. **k50 infills often break grammar** ("Police was alerted … both direction"), because
   fills go left to right without seeing later fills. That makes detection easier in a
   way no LLM edit would. Cap infilling at k25, or refill jointly?
3. **Word-diff recovery of k is approximate at high strength.** `k_diff` matches the true
   `k` for 99.8% / 99% / 88% of edits at k10 / k25 / k50, so it can over-count. This
   matters for the prompted-polishing labels.
4. **The Wikipedia dump date** (see `data/README.md`).
