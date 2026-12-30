"""Ch03 Expert: BPE & Unigram 서브워드 토크나이저 (ko_en_tech_corpus 학습), 한국어 Fertility & API 비용."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report
from shared.lecture_data import load_corpus, write_output_json


class TokenizerConfig(BaseModel):
    bpe_merges: int = Field(default=120, ge=5, le=300)
    unigram_max_len: int = Field(default=4, ge=2, le=8)
    input_price_per_1m_usd: float = Field(default=2.5, gt=0.0)
    output_price_per_1m_usd: float = Field(default=10.0, gt=0.0)


class SimpleBPE:
    def __init__(self, num_merges: int = 120) -> None:
        self.num_merges = num_merges
        self.merges: list[tuple[str, str]] = []

    def fit(self, words: list[str]) -> None:
        splits = [list(w) + ["</w>"] for w in words]
        self.merges = []
        for _ in range(self.num_merges):
            pairs = Counter((s[i], s[i + 1]) for s in splits for i in range(len(s) - 1))
            if not pairs:
                break
            pair, count = pairs.most_common(1)[0]
            if count < 2:
                break
            self.merges.append(pair)
            merged = "".join(pair)
            splits = [self._apply_pair(s, pair, merged) for s in splits]

    @staticmethod
    def _apply_pair(seq: list[str], pair: tuple[str, str], merged: str) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(seq):
            if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
                out.append(merged)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return out

    def encode_text(self, text: str) -> list[str]:
        tokens: list[str] = []
        for w in text.split():
            seq = list(w) + ["</w>"]
            for pair in self.merges:
                seq = self._apply_pair(seq, pair, "".join(pair))
            tokens.extend(seq)
        return tokens


class SimpleUnigram:
    """빈도 기반 서브워드 로그확률 & Viterbi 최단 경로 분할 토크나이저."""

    def __init__(self, max_len: int = 4) -> None:
        self.max_len = max_len
        self.log_probs: dict[str, float] = {}

    def fit(self, words: list[str]) -> None:
        counts: Counter[str] = Counter()
        for w in words:
            n = len(w)
            for i in range(n):
                for j in range(i + 1, min(n, i + self.max_len) + 1):
                    counts[w[i:j]] += 1
        total = max(1, sum(counts.values()))
        self.log_probs = {sub: math.log(cnt / total) for sub, cnt in counts.items()}

    def encode_word(self, word: str) -> list[str]:
        n = len(word)
        dp = [-1e18] * (n + 1)
        back = [0] * (n + 1)
        dp[0] = 0.0
        for i in range(1, n + 1):
            for j in range(max(0, i - self.max_len), i):
                sub = word[j:i]
                lp = self.log_probs.get(sub, -15.0 if len(sub) == 1 else -1e9)
                if dp[j] + lp > dp[i]:
                    dp[i] = dp[j] + lp
                    back[i] = j
        tokens: list[str] = []
        cur = n
        while cur > 0:
            prev = back[cur]
            tokens.append(word[prev:cur])
            cur = prev
        tokens.reverse()
        return tokens

    def encode_text(self, text: str) -> list[str]:
        out: list[str] = []
        for w in text.split():
            out.extend(self.encode_word(w))
        return out


def compute_metrics(text: str, tokens: list[str]) -> dict[str, float]:
    words = text.split()
    utf8_bytes = len(text.encode("utf-8"))
    fertility = len(tokens) / max(1, len(words))
    compression = utf8_bytes / max(1, len(tokens))
    return {
        "token_count": len(tokens),
        "word_count": len(words),
        "utf8_bytes": utf8_bytes,
        "fertility": round(fertility, 3),
        "bytes_per_token": round(compression, 3),
    }


def estimate_context_cost(in_tokens: int, out_tokens: int, cfg: TokenizerConfig, requests: int = 10_000) -> float:
    in_cost = (in_tokens * requests / 1_000_000.0) * cfg.input_price_per_1m_usd
    out_cost = (out_tokens * requests / 1_000_000.0) * cfg.output_price_per_1m_usd
    return round(in_cost + out_cost, 4)


def run_expert(config: TokenizerConfig | None = None, save_output: bool = True) -> dict:
    cfg = config or TokenizerConfig()
    en_rows = load_corpus(lang="en")
    ko_rows = load_corpus(lang="ko")
    train_en = [w for r in en_rows for w in r["text"].split()]
    train_ko = [w for r in ko_rows for w in r["text"].split()]

    en_sample = en_rows[11]["text"]
    ko_sample = ko_rows[0]["text"]

    with measure_latency("ch03_subword_korean_cost") as timer:
        bpe = SimpleBPE(num_merges=cfg.bpe_merges)
        bpe.fit(train_en)  # 영어 중심 학습 시 한국어 불이익 재현
        bpe_en = compute_metrics(en_sample, bpe.encode_text(en_sample))
        bpe_ko = compute_metrics(ko_sample, bpe.encode_text(ko_sample))

        unigram = SimpleUnigram(max_len=cfg.unigram_max_len)
        unigram.fit(train_en + train_ko)
        uni_en = compute_metrics(en_sample, unigram.encode_text(en_sample))
        uni_ko = compute_metrics(ko_sample, unigram.encode_text(ko_sample))

        cost_en_10k = estimate_context_cost(bpe_en["token_count"], 120, cfg, requests=10_000)
        cost_ko_10k = estimate_context_cost(bpe_ko["token_count"], 120, cfg, requests=10_000)
        cost_ko_uni_10k = estimate_context_cost(uni_ko["token_count"], 120, cfg, requests=10_000)

    report = {
        "mode": "expert",
        "corpus_size": {"en_sentences": len(en_rows), "ko_sentences": len(ko_rows)},
        "bpe_learned_merges": len(bpe.merges),
        "bpe_en": bpe_en,
        "bpe_ko_on_en_vocab": bpe_ko,
        "unigram_en": uni_en,
        "unigram_ko_multilingual": uni_ko,
        "estimated_cost_10k_reqs_usd": {
            "en": cost_en_10k,
            "ko": cost_ko_10k,
            "ko_multilingual_unigram": cost_ko_uni_10k,
        },
        "elapsed_ms": timer["elapsed_ms"],
    }
    if save_output:
        out_path = write_output_json("ch03_tokenizer_cost.json", report)
        report["output_path"] = str(out_path)
    return report


if __name__ == "__main__":
    print_report("Ch03 Expert Report", run_expert())
