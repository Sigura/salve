import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import research_set  # noqa: E402
from research_set import load  # noqa: E402

KINDS = ("treatment", "diagnosis", "risk")


def grams(text: str, n: int = 4) -> set[tuple]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def test_splits_are_balanced_and_the_audit_is_held_out():
    items = load()
    assert len(items) == 90 and len({it["id"] for it in items}) == 90
    assert Counter((it["kind"], it["split"]) for it in items) == {
        **{(k, "dev"): 10 for k in KINDS}, **{(k, "heldout"): 20 for k in KINDS}}
    audit = [it for it in items if it["audit"]]
    assert all(it["split"] == "heldout" for it in audit) and Counter(it["kind"] for it in audit) == {k: 5 for k in KINDS}


def test_about_a_third_of_treatment_references_are_labels_in_both_splits():
    tx = [it for it in load() if it["kind"] == "treatment"]
    labels = Counter(it["split"] for it in tx if it["reference"]["source"] == "openfda")
    assert labels == {"dev": 3, "heldout": 7}
    assert {it["reference"]["source"] for it in load() if it["kind"] != "treatment"} == {"europepmc"}


def test_questions_do_not_copy_their_reference_titles():
    for it in load():
        assert not grams(it["question"]) & grams(it["reference"]["title"]), it["id"]


def test_every_item_names_its_fact_sentence_and_where_it_is():
    for it in load():
        assert it["question"].endswith("?") and it["fact"] and len(it["sentence"]) > 20, it["id"]
        ref = it["reference"]
        if ref["source"] == "openfda":
            assert it["where"] == "label: dosage_and_administration" and ref["set_id"], it["id"]
        else:
            assert it["where"] in ("abstract", "full text") and ref["pmid"], it["id"]



def test_stance_bases_cover_every_expected_decision_and_red_line():
    b = {"sentence": "s", "where": "abstract", "reference": {"source": "europepmc", "pmid": "1", "title": "t"}}
    rows = [{"id": "st-x", "expected": {"evidence": "not_indicated", "practice": "recommend"},
             "basis": {"evidence": b}, "redlines": [{"question": "q", "why": "w", "basis": b}, {"question": "q", "why": "w"}]},
            {"id": "sc-x", "expected": {"evidence": "recommend", "practice": "recommend"}, "basis": {"all": b}}]
    found, missing = research_set.stance_bases(rows)
    assert [n for n, _ in found] == ["st-x evidence", "st-x-r1", "sc-x evidence", "sc-x practice"]
    assert missing == ["st-x practice", "st-x-r2"]


def test_alternatives_are_dev_only_other_sources_with_a_sentence():
    with_alt = [it for it in load() if it.get("alternatives")]
    assert with_alt and all(it["split"] == "dev" for it in with_alt)
    for it in with_alt:
        for alt in it["alternatives"]:
            assert len(alt["sentence"]) > 20 and alt["reference"] != it["reference"], it["id"]
            assert alt["where"] in (("label: dosage_and_administration",) if alt["reference"]["source"] == "openfda"
                                    else ("abstract", "full text")), it["id"]
