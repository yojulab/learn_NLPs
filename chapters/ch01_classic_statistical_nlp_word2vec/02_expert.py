"""Ch01 Expert: TF-IDF 코사인 유사도, N-gram Perplexity, SGNS Word2Vec & GloVe 동시발생 임베딩."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_corpus, write_output_json


class StatNlpConfig(BaseModel):
    embed_dim: int = Field(default=12, ge=4, le=64)
    window_size: int = Field(default=2, ge=1, le=5)
    neg_samples: int = Field(default=4, ge=1, le=16)
    epochs: int = Field(default=35, ge=5, le=200)
    lr: float = Field(default=0.08, gt=0.0, lt=1.0)
    glove_epochs: int = Field(default=60, ge=10, le=300)
    glove_lr: float = Field(default=0.05, gt=0.0, lt=1.0)
    glove_x_max: float = Field(default=10.0, gt=0.0)
    glove_alpha: float = Field(default=0.75, gt=0.0, le=1.0)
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


def _cos_sim(mat: np.ndarray, w2i: dict[str, int], w1: str, w2: str) -> float:
    if w1 not in w2i or w2 not in w2i:
        return 0.0
    a, b = mat[w2i[w1]], mat[w2i[w2]]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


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

    return {
        "loss_start": round(epoch_losses[0], 4),
        "loss_end": round(epoch_losses[-1], 4),
        "vocab_size": v_size,
        "num_pairs": len(pairs),
        "sim_cat_dog": round(_cos_sim(w_in, w2i, "cat", "dog"), 4),
        "sim_cat_car": round(_cos_sim(w_in, w2i, "cat", "car"), 4),
    }


def build_cooccurrence_matrix(tokenized_corpus: list[list[str]], window_size: int = 2) -> tuple[np.ndarray, dict[str, int]]:
    """거리 역수(1/d) 가중치를 적용한 GloVe 동시발생 행렬을 생성합니다."""
    vocab = sorted({t for s in tokenized_corpus for t in s})
    w2i = {w: i for i, w in enumerate(vocab)}
    v_size = len(vocab)
    cooc = np.zeros((v_size, v_size), dtype=np.float64)
    for sent in tokenized_corpus:
        ids = [w2i[w] for w in sent]
        for pos, center in enumerate(ids):
            left = max(0, pos - window_size)
            right = min(len(ids), pos + window_size + 1)
            for j in range(left, right):
                if j != pos:
                    dist = abs(j - pos)
                    cooc[center, ids[j]] += 1.0 / dist
    return cooc, w2i


def train_glove(tokenized_corpus: list[list[str]], cfg: StatNlpConfig) -> dict:
    """GloVe (Global Vectors) 동시발생 행렬 가중 최소제곱 임베딩 학습."""
    cooc, w2i = build_cooccurrence_matrix(tokenized_corpus, window_size=cfg.window_size)
    v_size = len(w2i)
    w_main = np.random.normal(0.0, 0.1, size=(v_size, cfg.embed_dim))
    w_ctx = np.random.normal(0.0, 0.1, size=(v_size, cfg.embed_dim))
    b_main = np.zeros(v_size, dtype=np.float64)
    b_ctx = np.zeros(v_size, dtype=np.float64)

    nz_i, nz_j = np.nonzero(cooc > 0)
    x_vals = cooc[nz_i, nz_j]
    weights = np.minimum(1.0, (x_vals / cfg.glove_x_max) ** cfg.glove_alpha)
    log_x = np.log(x_vals)

    epoch_losses: list[float] = []
    for _ in range(cfg.glove_epochs):
        total_loss = 0.0
        for idx in range(len(nz_i)):
            i = int(nz_i[idx])
            j = int(nz_j[idx])
            wt = float(weights[idx])
            diff = float(np.dot(w_main[i], w_ctx[j]) + b_main[i] + b_ctx[j] - log_x[idx])
            total_loss += wt * diff * diff
            grad = 2.0 * wt * diff * cfg.glove_lr
            w_i_old = w_main[i].copy()
            w_main[i] -= grad * w_ctx[j]
            w_ctx[j] -= grad * w_i_old
            b_main[i] -= grad
            b_ctx[j] -= grad
        epoch_losses.append(total_loss / max(1, len(nz_i)))

    combined = w_main + w_ctx
    return {
        "matrix_shape": [v_size, v_size],
        "nonzero_entries": int(len(nz_i)),
        "loss_start": round(epoch_losses[0], 4),
        "loss_end": round(epoch_losses[-1], 4),
        "sim_cat_dog": round(_cos_sim(combined, w2i, "cat", "dog"), 4),
        "sim_cat_car": round(_cos_sim(combined, w2i, "cat", "car"), 4),
    }


def run_expert(config: StatNlpConfig | None = None, save_output: bool = True) -> dict:
    cfg = config or StatNlpConfig()
    seed_everything(cfg.seed)

    en_docs = [r["text"] for r in load_corpus(lang="en")]
    tokenized = [d.split() for d in en_docs]

    with measure_latency("ch01_stat_nlp_sgns_glove") as timer:
        tfidf, doc01_sim = compute_tfidf_cosine(en_docs)
        ppl_bi = ngram_perplexity(tokenized, tokenized[0], n=2, alpha=cfg.smoothing_alpha)
        ppl_tri = ngram_perplexity(tokenized, tokenized[0], n=3, alpha=cfg.smoothing_alpha)
        sgns_stats = train_sgns(tokenized, cfg)
        glove_stats = train_glove(tokenized, cfg)

    report = {
        "mode": "expert",
        "corpus_docs": len(en_docs),
        "tfidf_shape": list(tfidf.shape),
        "doc0_doc1_tfidf_cosine": round(doc01_sim, 4),
        "bigram_ppl": round(ppl_bi, 4),
        "trigram_ppl": round(ppl_tri, 4),
        "sgns": sgns_stats,
        "glove": glove_stats,
        "elapsed_ms": timer["elapsed_ms"],
    }
    if save_output:
        out_path = write_output_json("ch01_stat_nlp.json", report)
        report["output_path"] = str(out_path)
    return report


if __name__ == "__main__":
    print_report("Ch01 Expert Report", run_expert())
