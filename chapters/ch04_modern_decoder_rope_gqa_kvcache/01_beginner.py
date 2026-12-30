"""Ch04 Beginner: RoPE 회전 임베딩 및 Temperature/Top-k 샘플링 기초."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything


def apply_rope(x: np.ndarray, pos: int, base: float = 10000.0) -> np.ndarray:
    """짝수 차원 벡터 x에 위치 pos의 RoPE 회전을 적용합니다."""
    d = x.shape[-1]
    freqs = 1.0 / (base ** (np.arange(0, d, 2) / d))
    angles = pos * freqs
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x_even * cos_a - x_odd * sin_a
    out[..., 1::2] = x_even * sin_a + x_odd * cos_a
    return out


def run_beginner() -> dict:
    seed_everything(42)
    q = np.random.randn(8)
    q_rot = apply_rope(q, pos=5)
    norm_diff = float(abs(np.linalg.norm(q) - np.linalg.norm(q_rot)))

    logits = np.array([3.2, 2.5, 1.0, 0.2, -1.5])
    temp = 0.7
    scaled = logits / temp
    probs = np.exp(scaled - scaled.max())
    probs /= probs.sum()
    top_k_idx = np.argsort(probs)[-2:]

    return {
        "mode": "beginner",
        "rope_norm_preservation_err": round(norm_diff, 12),
        "top2_indices": [int(i) for i in top_k_idx],
        "top2_prob_sum": round(float(np.sum(probs[top_k_idx])), 4),
    }


if __name__ == "__main__":
    print_report("Ch04 Beginner Report", run_beginner())
