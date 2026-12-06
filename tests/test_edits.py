"""Tests for edit extraction and the edit-level F0.5 scorer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from edits import apply_edits, detokenize, get_edits, score_corpus, sentence_detection, tokenize  # noqa: E402


def test_tokenize_keeps_accents_and_punctuation():
    assert tokenize("Mi mamá es muy buena, ¿verdad?") == ["Mi", "mamá", "es", "muy", "buena", ",", "¿", "verdad", "?"]


def test_edits_roundtrip():
    src = tokenize("Mi mama es muy amable")
    tgt = tokenize("Mi mamá es muy amable")
    edits = get_edits(src, tgt)
    assert edits == [(1, 2, ("mamá",))]
    assert apply_edits(src, edits) == tgt


def test_detokenize_punctuation_spacing():
    assert detokenize(["Hola", ",", "¿", "cómo", "estás", "?"]) == "Hola, ¿cómo estás?"


def test_perfect_system_scores_one():
    srcs = ["Mi mama es amable.", "Tengo veinte año."]
    refs = ["Mi mamá es amable.", "Tengo veinte años."]
    sc = score_corpus(srcs, refs, refs)
    assert (sc.precision, sc.recall, sc.f05) == (1.0, 1.0, 1.0)


def test_no_op_has_zero_recall_and_no_false_positives():
    srcs = ["Mi mama es amable."]
    refs = ["Mi mamá es amable."]
    sc = score_corpus(srcs, srcs, refs)
    assert sc.recall == 0.0 and sc.fp == 0 and sc.fn == 1


def test_wrong_edit_counts_as_false_positive_and_miss():
    srcs = ["Mi mama es amable."]
    refs = ["Mi mamá es amable."]
    hyps = ["Mi madre es amable."]
    sc = score_corpus(srcs, hyps, refs)
    assert sc.tp == 0 and sc.fp == 1 and sc.fn == 1


def test_f05_weights_precision_more_than_recall():
    from edits import Score
    high_p = Score(tp=1, fp=0, fn=3)    # P=1.0 R=0.25
    high_r = Score(tp=1, fp=3, fn=0)    # P=0.25 R=1.0
    assert high_p.f05 > high_r.f05


def test_sentence_detection_counts():
    d = sentence_detection(["a b", "c d"], ["a b", "c e"], ["a x", "c e"])
    assert d["tp"] == 1 and d["fn"] == 1


def test_render_like_source_preserves_original_spacing():
    from edits import render_like_source
    # untouched apostrophes / placeholders / hyphens must survive an edit elsewhere
    assert render_like_source("Ella es *FIRST_NAME* y don't sé.", ["Es", "*", "FIRST_NAME", "*", "y", "don", "'", "t", "sé", "."]) \
        == "Es *FIRST_NAME* y don't sé."
    assert render_like_source("Mi mama es anglo-americana", ["Mi", "mamá", "es", "anglo", "-", "americana"]) \
        == "Mi mamá es anglo-americana"


def test_render_like_source_insert_comma_and_delete_word():
    from edits import render_like_source
    assert render_like_source("Estaba llorando pero no habló", ["Estaba", "llorando", ",", "pero", "no", "habló"]) \
        == "Estaba llorando, pero no habló"
    assert render_like_source("Ayer ella fue al parque.", ["Ayer", "fue", "al", "parque", "."]) \
        == "Ayer fue al parque."
