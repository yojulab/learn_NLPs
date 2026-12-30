"""Ch02 Expert: Seq2Seq 병목, Sinusoidal PE, MLM vs NTP 마스킹 비교, Greedy vs Beam Search."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_corpus, write_output_json


class Seq2SeqConfig(BaseModel):
    d_model: int = Field(default=16, ge=4)
    beam_width: int = Field(default=3, ge=2, le=8)
    length_penalty_alpha: float = Field(default=0.7, ge=0.0, le=2.0)
    seed: int = Field(default=42)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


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
        x = np.random.randn(seq_len, ctx_dim)
        flat_energy = float(np.sum(x ** 2))
        ctx_vec = np.mean(x, axis=0, keepdims=True)
        recon = np.repeat(ctx_vec, seq_len, axis=0)
        kept = float(np.sum(recon ** 2)) / max(1e-9, flat_energy)
        retention[f"len_{seq_len}"] = round(kept, 4)
    return retention


def compare_mlm_vs_ntp_masking(tokens: list[str], d_model: int = 16) -> dict:
    """양방향 MLM([MASK] 복원) vs 인과적 NTP(미래 토큰 차단) 어텐션 마스크 비교."""
    seq_len = len(tokens)
    mask_pos = seq_len // 2
    masked_tokens = list(tokens)
    target_token = masked_tokens[mask_pos]
    masked_tokens[mask_pos] = "[MASK]"

    pe = sinusoidal_pe(seq_len, d_model)
    base_emb = np.random.randn(seq_len, d_model) * 0.4 + pe * 0.6
    # 양방향 문맥 표현(MLM) vs 인과적 하삼각 마스크 표현(NTP)
    scores = (base_emb @ base_emb.T) / math.sqrt(d_model)

    # MLM: 모든 위치 참조 가능 (미래 토큰 포함)
    mlm_attn = softmax(scores)
    mlm_future_mass = float(np.sum(mlm_attn[mask_pos, mask_pos + 1 :]))
    mlm_visible_tokens = seq_len

    # NTP: 미래 토큰(j > i) 차단 (상삼각 -inf)
    causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    ntp_scores = np.where(causal_mask, -1e9, scores)
    ntp_attn = softmax(ntp_scores)
    ntp_future_mass = float(np.sum(ntp_attn[mask_pos, mask_pos + 1 :]))
    ntp_visible_tokens = mask_pos + 1

    # 복원 정확도 근사: 타겟 벡터와 컨텍스트 벡터 코사인 유사도 비교
    target_vec = base_emb[mask_pos]
    mlm_ctx = mlm_attn[mask_pos] @ base_emb
    ntp_ctx = ntp_attn[mask_pos] @ base_emb
    mlm_recon_sim = float(np.dot(mlm_ctx, target_vec) / (np.linalg.norm(mlm_ctx) * np.linalg.norm(target_vec) + 1e-9))
    ntp_recon_sim = float(np.dot(ntp_ctx, target_vec) / (np.linalg.norm(ntp_ctx) * np.linalg.norm(target_vec) + 1e-9))

    return {
        "seq_len": seq_len,
        "mask_position": mask_pos,
        "masked_target_token": target_token,
        "masked_sentence": " ".join(masked_tokens),
        "mlm_future_attention_mass": round(mlm_future_mass, 4),
        "ntp_future_attention_mass": round(ntp_future_mass, 8),
        "mlm_visible_tokens_at_pos": mlm_visible_tokens,
        "ntp_visible_tokens_at_pos": ntp_visible_tokens,
        "mlm_context_recon_cosine": round(mlm_recon_sim, 4),
        "ntp_context_recon_cosine": round(ntp_recon_sim, 4),
        "causal_leak_prevented": bool(ntp_future_mass < 1e-6),
    }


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


def run_expert(config: Seq2SeqConfig | None = None, save_output: bool = True) -> dict:
    cfg = config or Seq2SeqConfig()
    seed_everything(cfg.seed)
    sample_tokens = load_corpus(lang="en")[9]["text"].split()

    with measure_latency("ch02_seq2seq_mlm_ntp") as timer:
        pe = sinusoidal_pe(seq_len=32, d_model=cfg.d_model)
        sim_near = float(np.dot(pe[0], pe[1]) / (np.linalg.norm(pe[0]) * np.linalg.norm(pe[1])))
        sim_far = float(np.dot(pe[0], pe[15]) / (np.linalg.norm(pe[0]) * np.linalg.norm(pe[15])))

        retention = simulate_context_bottleneck([2, 8, 32], ctx_dim=8)
        mlm_vs_ntp = compare_mlm_vs_ntp_masking(sample_tokens, d_model=cfg.d_model)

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

    report = {
        "mode": "expert",
        "pe_sim_near": round(sim_near, 4),
        "pe_sim_far": round(sim_far, 4),
        "context_retention": retention,
        "mlm_vs_ntp": mlm_vs_ntp,
        "greedy": g_res,
        "beam": b_res,
        "beam_beats_greedy": bool(b_res["log_prob"] > g_res["log_prob"]),
        "elapsed_ms": timer["elapsed_ms"],
    }
    if save_output:
        out_path = write_output_json("ch02_seq2seq_mlm_ntp.json", report)
        report["output_path"] = str(out_path)
    return report


if __name__ == "__main__":
    print_report("Ch02 Expert Report", run_expert())
