"""Ch01 Beginner: BoW, TF-IDF 벡터화 및 Bigram Laplace Perplexity (디스크 코퍼스 기반)."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report
from shared.lecture_data import load_corpus


def run_beginner() -> dict:
    en_rows = load_corpus(lang="en")[:6]
    docs = [r["text"] for r in en_rows]
    tokenized = [d.split() for d in docs]
    vocab = sorted({w for d in tokenized for w in d})
    v_idx = {w: i for i, w in enumerate(vocab)}

    bow = np.zeros((len(docs), len(vocab)), dtype=np.float64)
    for r, toks in enumerate(tokenized):
        for t in toks:
            bow[r, v_idx[t]] += 1.0

    df = np.sum(bow > 0, axis=0)
    idf = np.log((len(docs) + 1.0) / (df + 1.0)) + 1.0
    tfidf = bow * idf

    # Bigram Laplace Smoothing Perplexity
    uni = Counter(t for d in tokenized for t in d)
    bi = Counter((d[i], d[i + 1]) for d in tokenized for i in range(len(d) - 1))
    V = len(vocab)
    sample = tokenized[0]
    log_p = 0.0
    for i in range(len(sample) - 1):
        p = (bi[(sample[i], sample[i + 1])] + 1.0) / (uni[sample[i]] + V)
        log_p += math.log(p)
    ppl = math.exp(-log_p / (len(sample) - 1))

    return {
        "mode": "beginner",
        "num_docs": len(docs),
        "vocab_size": V,
        "tfidf_shape": list(tfidf.shape),
        "bigram_perplexity": round(ppl, 4),
    }


if __name__ == "__main__":
    print_report("Ch01 Beginner Report", run_beginner())
