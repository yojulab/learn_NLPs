"""Ch03 pytest 검증."""

import importlib


def test_ch03_beginner_and_expert() -> None:
    beginner = importlib.import_module("chapters.ch03_modern_subword_bpe_korean_cost.01_beginner")
    expert = importlib.import_module("chapters.ch03_modern_subword_bpe_korean_cost.02_expert")

    b_res = beginner.run_beginner()
    assert isinstance(b_res, dict)
    assert b_res["num_merges_learned"] > 0
    assert b_res["estimated_tokens_after"] < b_res["raw_symbol_count"]

    e_res = expert.run_expert()
    assert isinstance(e_res, dict)
    assert e_res["bpe_ko_on_en_vocab"]["fertility"] > e_res["bpe_en"]["fertility"]
    assert e_res["unigram_ko_multilingual"]["token_count"] < e_res["bpe_ko_on_en_vocab"]["token_count"]
    assert e_res["estimated_cost_10k_reqs_usd"]["ko"] > e_res["estimated_cost_10k_reqs_usd"]["en"]
