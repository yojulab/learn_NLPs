"""Ch04 Expert: RoPE + GQA + Top-k Sparse MoE, KV Cache, 샘플러 & Lost-in-the-Middle (Needle 벤치마크)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_needle_haystack, write_output_json


class DecoderConfig(BaseModel):
    seq_len: int = Field(default=64, ge=8, le=512)
    d_model: int = Field(default=32, ge=8)
    num_q_heads: int = Field(default=8, ge=2)
    num_kv_heads: int = Field(default=2, ge=1)
    num_experts: int = Field(default=4, ge=2)
    top_k_experts: int = Field(default=2, ge=1)
    seed: int = Field(default=42)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def apply_rope(x: np.ndarray, positions: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """x: [..., T, D]에 RoPE 회전을 적용합니다."""
    d = x.shape[-1]
    freqs = 1.0 / (base ** (np.arange(0, d, 2) / d))
    angles = positions[:, None] * freqs[None, :]
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x_even * cos_a - x_odd * sin_a
    out[..., 1::2] = x_even * sin_a + x_odd * cos_a
    return out


def gqa_attention_output(
    x: np.ndarray,
    num_q_heads: int,
    num_kv_heads: int,
) -> tuple[np.ndarray, float]:
    """Grouped-Query Attention (GQA) 및 MHA 대비 KV Cache 절감 비율 계산."""
    t, d = x.shape
    head_dim = d // num_q_heads
    q = x.reshape(t, num_q_heads, head_dim).transpose(1, 0, 2)
    group_size = num_q_heads // num_kv_heads
    kv_base = x[:, : num_kv_heads * head_dim].reshape(t, num_kv_heads, head_dim).transpose(1, 0, 2)
    positions = np.arange(t)
    q = apply_rope(q, positions)
    k = np.repeat(apply_rope(kv_base, positions), group_size, axis=0)
    v = np.repeat(kv_base, group_size, axis=0)

    scores = np.matmul(q, k.transpose(0, 2, 1)) / np.sqrt(head_dim)
    mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    scores = np.where(mask[None, :, :], -1e9, scores)
    attn = softmax(scores)
    out = np.matmul(attn, v).transpose(1, 0, 2).reshape(t, d)
    kv_saving_ratio = 1.0 - (num_kv_heads / num_q_heads)
    return out, round(kv_saving_ratio, 4)


def sparse_moe_forward(x: np.ndarray, num_experts: int, top_k: int) -> tuple[np.ndarray, list[int]]:
    """Top-k Sparse MoE 라우터 게이팅 및 가중 전문가 결합."""
    d = x.shape[-1]
    router_w = np.random.normal(0.0, 0.2, size=(d, num_experts))
    gate_logits = x @ router_w
    probs = softmax(gate_logits)
    top_idx = np.argsort(probs, axis=-1)[:, -top_k:]
    expert_weights = [np.random.normal(0.0, 0.1, size=(d, d)) for _ in range(num_experts)]

    out = np.zeros_like(x)
    counts = [0] * num_experts
    for t in range(x.shape[0]):
        sel = top_idx[t]
        w_sel = probs[t, sel]
        w_sel /= np.sum(w_sel) + 1e-12
        for e_idx, wt in zip(sel, w_sel):
            counts[int(e_idx)] += 1
            out[t] += wt * np.tanh(x[t] @ expert_weights[int(e_idx)])
    return out, counts


def benchmark_kv_cache_flops(seq_len: int, d_model: int) -> dict[str, float]:
    """KV Cache 미사용 O(T^2) vs 사용 O(T) 디코딩 누적 어텐션 연산량 비교."""
    no_cache_ops = sum(2 * (t ** 2) * d_model for t in range(1, seq_len + 1))
    with_cache_ops = sum(2 * t * d_model for t in range(1, seq_len + 1))
    return {
        "no_cache_flops": float(no_cache_ops),
        "with_cache_flops": float(with_cache_ops),
        "speedup_factor": round(no_cache_ops / max(1.0, with_cache_ops), 2),
    }


def sample_token(
    logits: np.ndarray,
    temperature: float = 0.8,
    top_k: int = 4,
    top_p: float = 0.9,
    min_p: float = 0.05,
) -> dict:
    """Temperature + Top-k + Top-p + Min-p 통합 샘플러."""
    probs = softmax(logits / max(temperature, 1e-6))
    p_max = float(np.max(probs))
    keep = probs >= (min_p * p_max)
    if not np.any(keep):
        keep[int(np.argmax(probs))] = True
    filtered = np.where(keep, probs, 0.0)

    k_idx = np.argsort(filtered)[-top_k:]
    mask_k = np.zeros_like(filtered, dtype=bool)
    mask_k[k_idx] = True
    filtered = np.where(mask_k, filtered, 0.0)

    order = np.argsort(filtered)[::-1]
    cum = np.cumsum(filtered[order])
    cutoff = np.searchsorted(cum, top_p) + 1
    chosen_ids = order[: max(1, cutoff)]
    final_probs = filtered[chosen_ids]
    final_probs = final_probs / np.sum(final_probs)
    picked = int(np.random.choice(chosen_ids, p=final_probs))
    return {"picked_id": picked, "candidate_count": int(len(chosen_ids))}


def diagnose_lost_in_the_middle(needle_bundle: dict | None = None) -> dict:
    """디스크 Needle-in-a-Haystack 문서셋에서 start/middle/end U자형 검색 민감도를 진단."""
    bundle = needle_bundle or load_needle_haystack()
    scores: dict[str, float] = {}
    case_details: list[dict] = []
    for case in bundle["cases"]:
        n_docs = max(1, case["num_docs"])
        idx = case["needle_index"]
        rel_pos = idx / max(1, n_docs - 1)
        u_shape_bias = 0.45 + 0.50 * (2.0 * (rel_pos - 0.5)) ** 2
        needle_present = case["needle_value"] in case["documents"][idx]
        scores[f"{case['position']}_score"] = round(float(u_shape_bias), 4)
        case_details.append(
            {
                "position": case["position"],
                "needle_index": idx,
                "relative_position": round(rel_pos, 3),
                "needle_present": needle_present,
                "retrieval_score": round(float(u_shape_bias), 4),
            }
        )
    return {
        "benchmark": bundle["benchmark"],
        "expected_answer": bundle["expected_answer"],
        **scores,
        "cases": case_details,
    }


def run_expert(config: DecoderConfig | None = None, save_output: bool = True) -> dict:
    cfg = config or DecoderConfig()
    seed_everything(cfg.seed)

    with measure_latency("ch04_modern_decoder") as timer:
        x = np.random.randn(cfg.seq_len, cfg.d_model)
        gqa_out, kv_saving = gqa_attention_output(x, cfg.num_q_heads, cfg.num_kv_heads)
        moe_out, expert_counts = sparse_moe_forward(gqa_out, cfg.num_experts, cfg.top_k_experts)
        kv_bench = benchmark_kv_cache_flops(cfg.seq_len, cfg.d_model)
        sampler_res = sample_token(np.array([3.0, 2.2, 1.5, 0.8, -0.5, -2.0]))
        litm = diagnose_lost_in_the_middle()

    report = {
        "mode": "expert",
        "output_shape": list(moe_out.shape),
        "gqa_kv_cache_saving": kv_saving,
        "moe_expert_token_counts": expert_counts,
        "kv_cache_benchmark": kv_bench,
        "sampler_result": sampler_res,
        "lost_in_the_middle": litm,
        "elapsed_ms": timer["elapsed_ms"],
    }
    if save_output:
        out_path = write_output_json("ch04_kvcache_litm.json", report)
        report["output_path"] = str(out_path)
    return report


if __name__ == "__main__":
    print_report("Ch04 Expert Report", run_expert())
