"""Ch04 pytest 검증."""

import importlib
from pathlib import Path


def test_ch04_beginner_and_expert() -> None:
    beginner = importlib.import_module("chapters.ch04_modern_decoder_rope_gqa_kvcache.01_beginner")
    expert = importlib.import_module("chapters.ch04_modern_decoder_rope_gqa_kvcache.02_expert")

    b_res = beginner.run_beginner()
    assert isinstance(b_res, dict)
    assert b_res["rope_norm_preservation_err"] < 1e-9

    e_res = expert.run_expert()
    assert isinstance(e_res, dict)
    assert e_res["gqa_kv_cache_saving"] == 0.75
    assert e_res["kv_cache_benchmark"]["speedup_factor"] > 10.0
    litm = e_res["lost_in_the_middle"]
    assert litm["start_score"] > litm["middle_score"]
    assert litm["end_score"] > litm["middle_score"]
    assert all(c["needle_present"] for c in litm["cases"])
    assert Path(e_res["output_path"]).name == "ch04_kvcache_litm.json"
    assert Path(e_res["output_path"]).exists()
