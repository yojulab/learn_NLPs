"""Ch02 Beginner: Sinusoidal Positional Encoding & 단순 Greedy 디코딩."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report


def sinusoidal_pe(seq_len: int, d_model: int) -> np.ndarray:
    pos = np.arange(seq_len)[:, None]
    i = np.arange(0, d_model, 2)[None, :]
    div = np.exp(-np.log(10000.0) * i / d_model)
    pe = np.zeros((seq_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


def run_beginner() -> dict:
    pe = sinusoidal_pe(seq_len=16, d_model=8)
    probs = np.array(
        [
            [0.1, 0.5, 0.4],
            [0.2, 0.6, 0.2],
            [0.7, 0.2, 0.1],
        ]
    )
    greedy_ids = [int(np.argmax(row)) for row in probs]
    greedy_logp = float(np.sum(np.log(np.max(probs, axis=1))))

    return {
        "mode": "beginner",
        "pe_shape": list(pe.shape),
        "pe_row0_norm": round(float(np.linalg.norm(pe[0])), 4),
        "greedy_ids": greedy_ids,
        "greedy_log_prob": round(greedy_logp, 4),
    }


if __name__ == "__main__":
    print_report("Ch02 Beginner Report", run_beginner())
