# Data

Everything large lives on the shared drive (**TODO: link**), not in git. Git holds the
scripts, plus a 40-document sample in `samples/` small enough to read by hand.

## Sources and licenses

| Source | What we use | Snapshot | License / terms | Notes |
|---|---|---|---|---|
| **C4** (`allenai/c4`, config `en`) | Human documents, sentence-split | Common Crawl, April 2019 (sample timestamps: 2019-04-18 to 2019-04-26) | ODC-BY 1.0; underlying text also subject to the [Common Crawl terms of use](https://commoncrawl.org/terms-of-use) | Built before GPT-2's full release (Nov 2019) and long before ChatGPT (Nov 2022), so close to free of LLM text. Cite Raffel et al. (2020) and Dodge et al. (2021). |
| **Wikipedia** (not yet pulled) | Human documents for a second domain | **TODO: pin a dump dated before 2020**, e.g. `20190101` from dumps.wikimedia.org. The common HF configs (`20220301`, `20231101`) are too late | CC BY-SA 4.0 (and GFDL) | Share-alike: any text we redistribute (edited sentences, released samples) must carry CC BY-SA attribution. |

## Models used to make or score data

| Model | Role | License |
|---|---|---|
| `roberta-base` | Masked-infilling editor (exact-k edits) | MIT |
| `gpt2` (124M) | Perplexity scorer (baseline detector) | MIT |

Add each prompted-polishing editor here with its license *and its terms on using
outputs for training*. Some API terms forbid using outputs to train competing models,
which matters for `training/`. Record which editor is held out for testing.

## What's in `samples/`

| File | In git? | What it is |
|---|---|---|
| `human_docs.jsonl` | yes | 40 C4 validation documents with 15–60 sentences each; sentences under 6 words dropped. `role` is set by a hash of the URL: 20 `null` (calibration only, never edited) and 20 `test`. |
| `edit_bank.jsonl` | yes | Every test sentence edited at levels `k10`/`k25`/`k50` (10/25/50% of words) by `roberta-base`: 1,830 edits. Holds `k` (exact), `k_diff` (word-diff estimate), and `changed` positions. |
| `assembled.jsonl` | no (`make smoke`) | Labelled documents at θ ∈ {0.3, 0.5, 0.7} × 3 levels × 3 seeds, plus every document at ε = 0. Follows the data contract in `generation/contract.py`. |
| `scores_gpt2.jsonl` | no (`make smoke`) | Per-sentence GPT-2 scores for `assembled.jsonl`. |

Regenerate the committed files with `make sample`. C4 streaming and RoBERTa fills are
deterministic, so you should get the same files, apart from MPS/CPU float ties.
