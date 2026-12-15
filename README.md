# Who Touched My Sentence? Detecting Sparse AI Edits in Human Writing

**Can you tell that an LLM polished three sentences of a 30-sentence essay, and which three? This project combines fine-tuned LLM detectors with sparse-signal statistics to answer both questions with a controlled false-positive rate.**

[**Project website**](https://krispyflow.github.io/ai-edit-detection/) · [**Report (PDF, 23 pages)**](./report.pdf) · [**Team code**](https://github.com/Ege-Cakar/sparse-ai-edits) · Harvard STAT 236, Fall 2026 · Ege Çakar, **Rui Huang**, Duy Thuc Nguyen

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Topics](https://img.shields.io/badge/topics-LLM%20detection%20·%20multiple%20testing%20·%20conformal%20inference-555)

---

## The problem

Most AI-assisted writing today is human-drafted and then AI-edited. Edits can be sparse (a few sentences) and weak (a few words). Whole-document detectors are built for fully generated text and miss this. We treat each edited sentence as a **rare, weak signal**. The questions are whether a document was edited at all (detection), which sentences were edited (localization), and what fraction was edited (estimation).

## Approach

```mermaid
flowchart TB
    subgraph data["1 · Data (offline)"]
        direction LR
        H["313k human sentences<br/>8 domains, written ≤ 2020"] --> E["6 LLM editors × 2 prompts<br/>~2.1M accepted edits<br/>(1 editor held out)"]
    end
    subgraph sent["2 · Each sentence"]
        direction LR
        D["Fine-tuned detectors<br/>Llama-3.1-8B, OLMo-3 7B/32B (LoRA)<br/>+ DeBERTa-v3, ensembled"] --> P["Conformal p-value<br/>vs. human calibration set<br/>(exactly uniform under H₀)"]
    end
    subgraph doc["3 · Each document"]
        direction LR
        HC["Higher Criticism test<br/>correlation-aware thresholds"] --> L["Which sentences: Benjamini–Hochberg<br/>How many: Storey / Meinshausen–Rice"]
    end
    data --> sent --> doc
```

## Results

| | Our approach | Best released detector |
| --- | --- | --- |
| Edited sentences flagged at 1% FPR | **38.6%** (36.2% on the held-out editor) | 8.7% (EditLens); zero-shot detectors 1.5–2.1% |
| Documents flagged when 65% of sentences are edited (5% false-alarm rate) | **92%** | 53% (EditLens on the whole document) |
| Documents flagged when **one** sentence is edited | **22%** | 6% |
| Document-level false-positive rate (target 5%) | **4.5%** | n/a |

- The fine-tuned detectors **generalize to an unseen LLM editor**, which falls in the middle of the training editors.
- **Human-edited vs. fully generated:** a second test labels 96% of human documents, 93% of fully generated documents and 87% of densely edited documents correctly, without retraining.
- **Effect on language models:** training on AI-edited text shifts a model toward AI phrasing while barely changing perplexity on human text, so perplexity alone would not reveal the shift. Down-weighting edited sentences removes about a tenth of the shift, and dropping them removes nearly all of it (experiments up to continued pretraining of Pythia-6.9B).

**Empirical phase diagram.** HC detection power over sparsity θ and signal strength r, compared with the Donoho–Jin theory boundaries. The left panel is a Gaussian simulation and the right is the real detector ensemble on 138,915 document draws:

![Phase diagram: Gaussian simulation vs. the detector ensemble on real documents, with detection and recovery boundaries](./assets/phase_ensemble.png)

## My role

I owned much of the **statistical inference layer**. These are my merged pull requests in the [team repo](https://github.com/Ege-Cakar/sparse-ai-edits):

- **Found and fixed a false-positive problem** ([#4](https://github.com/Ege-Cakar/sparse-ai-edits/pull/4), [#5](https://github.com/Ege-Cakar/sparse-ai-edits/pull/5)). My pilot run with off-the-shelf detectors showed that sentences from one document are correlated, which pushed the document-level tests' false-positive rates well above 5% (up to 24% for Stouffer's test). I estimated the correlation per source on calibration documents and set each test's critical values by Monte Carlo under an equicorrelated null. On the final detectors, HC's false-positive rate went from 8.3–9.5% back to 4.1–5.4% (4.5% for the ensemble).
- **Uncertainty and estimation** ([#4](https://github.com/Ege-Cakar/sparse-ai-edits/pull/4)): confidence intervals on every phase-diagram metric, edited-fraction estimators (Storey, plus a Meinshausen–Rice lower bound), a document-length filter, per-document outputs and the report figures.
- **Test variants** ([#2](https://github.com/Ege-Cakar/sparse-ai-edits/pull/2)): innovated HC and PC-adjusted HC for correlated p-values, and the exact-recovery threshold.
- **Experimental controls** ([#1](https://github.com/Ege-Cakar/sparse-ai-edits/pull/1), [#3](https://github.com/Ege-Cakar/sparse-ai-edits/pull/3)): a masked-infilling editor that changes exactly *k* words, as a control arm, and reproducible per-cell seeds for the phase-diagram simulation.
- **[Project website](https://krispyflow.github.io/ai-edit-detection/)**: design and build.

Ege Çakar led the overall pipeline, including the corpus, the LLM editors and detector training. Compute and API credits came from the Kempner Institute at Harvard and the Harvard Computer Society AI Group.

## Repository contents

This repo is a project summary. The full pipeline (data generation, detector training, scoring, testing and analysis) is in [Ege-Cakar/sparse-ai-edits](https://github.com/Ege-Cakar/sparse-ai-edits).

| File | |
| --- | --- |
| [`report.pdf`](./report.pdf) | Final report: setup, methods, results on our corpus and 7 public benchmarks, LM training study |
| [`assets/phase_ensemble.png`](./assets/phase_ensemble.png) | Empirical phase diagram (from the report) |
