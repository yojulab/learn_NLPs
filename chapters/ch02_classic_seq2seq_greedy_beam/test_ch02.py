"""Ch02 pytest 검증."""

import importlib
from pathlib import Path


def test_ch02_beginner_and_expert() -> None:
    beginner = importlib.import_module("chapters.ch02_classic_seq2seq_greedy_beam.01_beginner")
    expert = importlib.import_module("chapters.ch02_classic_seq2seq_greedy_beam.02_expert")

    b_res = beginner.run_beginner()
    assert isinstance(b_res, dict)
    assert b_res["pe_shape"] == [16, 8]
    assert b_res["greedy_ids"] == [1, 1, 0]

    e_res = expert.run_expert()
    assert isinstance(e_res, dict)
    assert e_res["pe_sim_near"] > e_res["pe_sim_far"]
    assert e_res["context_retention"]["len_2"] > e_res["context_retention"]["len_32"]
    assert e_res["beam_beats_greedy"] is True
    mlm_ntp = e_res["mlm_vs_ntp"]
    assert mlm_ntp["mlm_future_attention_mass"] > 0.0
    assert mlm_ntp["ntp_future_attention_mass"] < 1e-6
    assert mlm_ntp["causal_leak_prevented"] is True
    assert Path(e_res["output_path"]).name == "ch02_seq2seq_mlm_ntp.json"
    assert Path(e_res["output_path"]).exists()
