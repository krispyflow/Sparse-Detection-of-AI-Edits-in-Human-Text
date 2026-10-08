"""The assembler must hit eps exactly and keep labels attached to the right text."""

import pytest

from generation.assemble import assemble, unedited
from generation.contract import check_doc
from generation.text import word_diff

DOC = {"doc_id": "d0", "source": "c4", "role": "test",
       "sentences": [f"Sentence number {i} is here." for i in range(40)]}
BANK = {("d0", j, "k25"): {"edited": f"Sentence count {j} is there.", "k": 2, "editor": "fake"}
        for j in range(40)}


@pytest.mark.parametrize("theta", [0.0, 0.3, 0.5, 0.7, 1.0])
def test_eps_is_exact(theta):
    d = assemble(DOC, BANK, theta, "k25", seed=0)
    assert d["m"] == max(1, round(40 ** (1 - theta)))
    assert d["eps"] == d["m"] / 40
    for s in d["sentences"]:
        assert (s["text"] != DOC["sentences"][s["idx"]]) == bool(s["label"])


def test_seed_changes_choice_only():
    a = assemble(DOC, BANK, 0.5, "k25", seed=0)
    b = assemble(DOC, BANK, 0.5, "k25", seed=1)
    assert a["m"] == b["m"]
    assert [s["label"] for s in a["sentences"]] != [s["label"] for s in b["sentences"]]


def test_check_doc_rejects_edited_null():
    d = unedited({**DOC, "role": "null"})
    d["sentences"][0]["label"] = 1
    d["m"], d["eps"] = 1, 1 / 40
    with pytest.raises(ValueError):
        check_doc(d)


def test_word_diff_counts_replacements():
    assert word_diff("the cat sat on the mat", "the dog sat on a mat")[0] == 2
