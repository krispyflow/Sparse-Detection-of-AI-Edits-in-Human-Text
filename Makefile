UV ?= uv
PY  = $(UV) run python
S   = data/samples

.PHONY: test smoke sample

test:
	$(UV) run pytest -q

# Regenerate the committed 40-document sample and its edit bank (~6 min on a laptop).
sample:
	$(PY) data/fetch_c4.py --n-docs 40 --out $(S)/human_docs.jsonl
	$(PY) generation/edit_bank.py --docs $(S)/human_docs.jsonl --out $(S)/edit_bank.jsonl

# From the committed sample to an HC table (~3 min): assemble -> score -> p-values -> HC.
smoke:
	$(PY) generation/assemble.py --docs $(S)/human_docs.jsonl --bank $(S)/edit_bank.jsonl --out $(S)/assembled.jsonl
	$(PY) detection/score_lm.py --docs $(S)/assembled.jsonl --out $(S)/scores_gpt2.jsonl
	$(PY) analysis/smoke.py --scores $(S)/scores_gpt2.jsonl --out analysis/out/smoke.md
