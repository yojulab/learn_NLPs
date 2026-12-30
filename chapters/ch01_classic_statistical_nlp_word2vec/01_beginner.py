"""Ch01 Beginner: BoW, TF-IDF 벡터화 및 Bigram Laplace Perplexity."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from shared.env_config import print_report


def run_beginner() -> dict:
    docs = [
        "neural language model learns word vectors",
        "word vectors capture semantic meaning",
        "statistical model uses ngram counts",
    ]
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
        "vocab_size": V,
        "tfidf_shape": list(tfidf.shape),
        "bigram_perplexity": round(ppl, 4),
    }


if __name__ == "__main__":
    print_report("Ch01 Beginner Report", run_beginner())
