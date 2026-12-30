"""Ch02 Expert: Seq2Seq 고정 컨텍스트 병목 시뮬레이션, Sinusoidal PE, Greedy vs Beam Search."""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class Seq2SeqConfig(BaseModel):
    d_model: int = Field(default=16, ge=4)
    beam_width: int = Field(default=3, ge=2, le=8)
    length_penalty_alpha: float = Field(default=0.7, ge=0.0, le=2.0)
    seed: int = Field(default=42)


def sinusoidal_pe(seq_len: int, d_model: int) -> np.ndarray:
    pos = np.arange(seq_len)[:, None]
    div = np.exp(-np.log(10000.0) * np.arange(0, d_model, 2)[None, :] / d_model)
    pe = np.zeros((seq_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


def simulate_context_bottleneck(seq_lengths: list[int], ctx_dim: int = 8) -> dict[str, float]:
    """고정 차원 컨텍스트 벡터로 압축 후 복원할 때 길이별 정보 보존율(에너지 비율)."""
    retention: dict[str, float] = {}
    for seq_len in seq_lengths:
        # seq_len x ctx_dim 시퀀스를 단일 ctx_dim 벡터로 평균 압축 시 잔여 분산 근사
        x = np.random.randn(seq_len, ctx_dim)
        flat_energy = float(np.sum(x ** 2))
        ctx_vec = np.mean(x, axis=0, keepdims=True)
        recon = np.repeat(ctx_vec, seq_len, axis=0)
        kept = float(np.sum(recon ** 2)) / max(1e-9, flat_energy)
        retention[f"len_{seq_len}"] = round(kept, 4)
    return retention


def greedy_decode(transitions: dict[tuple[int, ...], list[tuple[int, float]]], max_steps: int = 3) -> dict:
    seq: tuple[int, ...] = (0,)
    logp = 0.0
    for _ in range(max_steps):
        cands = transitions.get(seq, [])
        if not cands:
            break
        tok, p = max(cands, key=lambda x: x[1])
        seq = seq + (tok,)
        logp += math.log(max(p, 1e-12))
    return {"sequence": list(seq), "log_prob": round(logp, 4)}


def beam_search_decode(
    transitions: dict[tuple[int, ...], list[tuple[int, float]]],
    beam_width: int = 3,
    alpha: float = 0.7,
    max_steps: int = 3,
) -> dict:
    beams: list[tuple[tuple[int, ...], float]] = [((0,), 0.0)]
    for _ in range(max_steps):
        next_beams: list[tuple[tuple[int, ...], float]] = []
        for seq, score in beams:
            cands = transitions.get(seq, [])
            if not cands:
                next_beams.append((seq, score))
                continue
            for tok, p in cands:
                next_beams.append((seq + (tok,), score + math.log(max(p, 1e-12))))
        next_beams.sort(key=lambda item: item[1] / (((5.0 + len(item[0])) / 6.0) ** alpha), reverse=True)
        beams = next_beams[:beam_width]

    best_seq, best_logp = beams[0]
    norm_score = best_logp / (((5.0 + len(best_seq)) / 6.0) ** alpha)
    return {
        "sequence": list(best_seq),
        "log_prob": round(best_logp, 4),
        "length_penalized_score": round(norm_score, 4),
    }


def run_expert(config: Seq2SeqConfig | None = None) -> dict:
    cfg = config or Seq2SeqConfig()
    seed_everything(cfg.seed)

    with measure_latency("ch02_seq2seq_beam") as timer:
        pe = sinusoidal_pe(seq_len=32, d_model=cfg.d_model)
        # 가까운 위치(pos 0 vs 1)가 먼 위치(pos 0 vs 15)보다 내적 유사도가 높음을 검증
        sim_near = float(np.dot(pe[0], pe[1]) / (np.linalg.norm(pe[0]) * np.linalg.norm(pe[1])))
        sim_far = float(np.dot(pe[0], pe[15]) / (np.linalg.norm(pe[0]) * np.linalg.norm(pe[15])))

        retention = simulate_context_bottleneck([2, 8, 32], ctx_dim=8)

        # Greedy가 국소 최적에 빠지도록 설계된 확률 트리
        transitions: dict[tuple[int, ...], list[tuple[int, float]]] = {
            (0,): [(1, 0.55), (2, 0.45)],
            (0, 1): [(3, 0.40), (4, 0.35)],
            (0, 2): [(5, 0.90), (6, 0.10)],
            (0, 1, 3): [(7, 0.45)],
            (0, 1, 4): [(7, 0.30)],
            (0, 2, 5): [(8, 0.92)],
        }
        g_res = greedy_decode(transitions, max_steps=3)
        b_res = beam_search_decode(transitions, beam_width=cfg.beam_width, alpha=cfg.length_penalty_alpha, max_steps=3)

    return {
        "mode": "expert",
        "pe_sim_near": round(sim_near, 4),
        "pe_sim_far": round(sim_far, 4),
        "context_retention": retention,
        "greedy": g_res,
        "beam": b_res,
        "beam_beats_greedy": bool(b_res["log_prob"] > g_res["log_prob"]),
        "elapsed_ms": timer["elapsed_ms"],
    }


if __name__ == "__main__":
    print_report("Ch02 Expert Report", run_expert())
