"""Ch01 Expert: TF-IDF 코사인 유사도, Bigram/Trigram Laplace Perplexity & SGNS Word2Vec."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class StatNlpConfig(BaseModel):
    embed_dim: int = Field(default=12, ge=4, le=64)
    window_size: int = Field(default=2, ge=1, le=5)
    neg_samples: int = Field(default=4, ge=1, le=16)
    epochs: int = Field(default=35, ge=5, le=200)
    lr: float = Field(default=0.08, gt=0.0, lt=1.0)
    smoothing_alpha: float = Field(default=1.0, gt=0.0)
    seed: int = Field(default=42)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def compute_tfidf_cosine(docs: list[str]) -> tuple[np.ndarray, float]:
    tokenized = [d.split() for d in docs]
    vocab = sorted({w for d in tokenized for w in d})
    idx = {w: i for i, w in enumerate(vocab)}
    bow = np.zeros((len(docs), len(vocab)), dtype=np.float64)
    for r, toks in enumerate(tokenized):
        for t in toks:
            bow[r, idx[t]] += 1.0
    df = np.sum(bow > 0, axis=0)
    idf = np.log((len(docs) + 1.0) / (df + 1.0)) + 1.0
    tfidf = bow * idf
    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    normed = np.where(norms > 1e-12, tfidf / norms, 0.0)
    sim_01 = float(normed[0] @ normed[1])
    return tfidf, sim_01


def ngram_perplexity(tokenized_corpus: list[list[str]], test_tokens: list[str], n: int, alpha: float = 1.0) -> float:
    vocab = {t for sent in tokenized_corpus for t in sent} | {"<BOS>", "<EOS>"}
    v_size = len(vocab)
    ctx_counts: Counter[tuple[str, ...]] = Counter()
    ng_counts: Counter[tuple[str, ...]] = Counter()

    for sent in tokenized_corpus:
        padded = ["<BOS>"] * (n - 1) + sent + ["<EOS>"]
        for i in range(len(padded) - n + 1):
            ng = tuple(padded[i : i + n])
            ctx_counts[ng[:-1]] += 1
            ng_counts[ng] += 1

    padded_test = ["<BOS>"] * (n - 1) + test_tokens + ["<EOS>"]
    log_sum = 0.0
    steps = max(1, len(padded_test) - n + 1)
    for i in range(steps):
        ng = tuple(padded_test[i : i + n])
        prob = (ng_counts[ng] + alpha) / (ctx_counts[ng[:-1]] + alpha * v_size)
        log_sum += math.log(max(prob, 1e-12))
    return float(math.exp(-log_sum / steps))


def train_sgns(tokenized_corpus: list[list[str]], cfg: StatNlpConfig) -> dict:
    """Skip-gram with Negative Sampling(SGNS) 순수 NumPy 학습."""
    vocab = sorted({t for s in tokenized_corpus for t in s})
    w2i = {w: i for i, w in enumerate(vocab)}
    v_size = len(vocab)
    w_in = np.random.normal(0.0, 0.1, size=(v_size, cfg.embed_dim))
    w_out = np.random.normal(0.0, 0.1, size=(v_size, cfg.embed_dim))

    pairs: list[tuple[int, int]] = []
    for sent in tokenized_corpus:
        ids = [w2i[w] for w in sent]
        for pos, center in enumerate(ids):
            left = max(0, pos - cfg.window_size)
            right = min(len(ids), pos + cfg.window_size + 1)
            for j in range(left, right):
                if j != pos:
                    pairs.append((center, ids[j]))

    epoch_losses: list[float] = []
    for _ in range(cfg.epochs):
        total_loss = 0.0
        for center, ctx in pairs:
            v_c = w_in[center]
            u_o = w_out[ctx]
            pos_score = float(sigmoid(np.dot(v_c, u_o)))
            total_loss += -math.log(max(pos_score, 1e-9))

            grad_pos = pos_score - 1.0
            grad_vc = grad_pos * u_o
            w_out[ctx] -= cfg.lr * (grad_pos * v_c)

            for _ in range(cfg.neg_samples):
                neg = int(np.random.randint(0, v_size))
                if neg == ctx:
                    continue
                u_n = w_out[neg]
                neg_score = float(sigmoid(np.dot(v_c, u_n)))
                total_loss += -math.log(max(1.0 - neg_score, 1e-9))
                grad_vc += neg_score * u_n
                w_out[neg] -= cfg.lr * (neg_score * v_c)

            w_in[center] -= cfg.lr * grad_vc
        epoch_losses.append(total_loss / max(1, len(pairs)))

    def cos_sim(w1: str, w2: str) -> float:
        a, b = w_in[w2i[w1]], w_in[w2i[w2]]
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    return {
        "loss_start": round(epoch_losses[0], 4),
        "loss_end": round(epoch_losses[-1], 4),
        "vocab_size": v_size,
        "num_pairs": len(pairs),
        "sim_cat_dog": round(cos_sim("cat", "dog"), 4) if "cat" in w2i and "dog" in w2i else 0.0,
        "sim_cat_car": round(cos_sim("cat", "car"), 4) if "cat" in w2i and "car" in w2i else 0.0,
    }


def run_expert(config: StatNlpConfig | None = None) -> dict:
    cfg = config or StatNlpConfig()
    seed_everything(cfg.seed)

    docs = [
        "cat plays in the garden",
        "dog plays in the garden",
        "cat sleeps on the sofa",
        "dog sleeps on the sofa",
        "car drives on the road",
        "bus drives on the road",
    ]
    tokenized = [d.split() for d in docs]

    with measure_latency("ch01_stat_nlp_sgns") as timer:
        tfidf, doc01_sim = compute_tfidf_cosine(docs)
        ppl_bi = ngram_perplexity(tokenized, tokenized[0], n=2, alpha=cfg.smoothing_alpha)
        ppl_tri = ngram_perplexity(tokenized, tokenized[0], n=3, alpha=cfg.smoothing_alpha)
        sgns_stats = train_sgns(tokenized, cfg)

    return {
        "mode": "expert",
        "tfidf_shape": list(tfidf.shape),
        "doc0_doc1_tfidf_cosine": round(doc01_sim, 4),
        "bigram_ppl": round(ppl_bi, 4),
        "trigram_ppl": round(ppl_tri, 4),
        "sgns": sgns_stats,
        "elapsed_ms": timer["elapsed_ms"],
    }


if __name__ == "__main__":
    print_report("Ch01 Expert Report", run_expert())
