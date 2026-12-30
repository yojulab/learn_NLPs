"""Ch01 pytest 검증."""

import importlib


def test_ch01_beginner_and_expert() -> None:
    beginner = importlib.import_module("chapters.ch01_classic_statistical_nlp_word2vec.01_beginner")
    expert = importlib.import_module("chapters.ch01_classic_statistical_nlp_word2vec.02_expert")

    b_res = beginner.run_beginner()
    assert isinstance(b_res, dict)
    assert b_res["bigram_perplexity"] > 1.0

    e_res = expert.run_expert()
    assert isinstance(e_res, dict)
    assert 0.5 < e_res["doc0_doc1_tfidf_cosine"] <= 1.0
    assert e_res["sgns"]["loss_end"] < e_res["sgns"]["loss_start"]
    assert e_res["sgns"]["num_pairs"] > 0
