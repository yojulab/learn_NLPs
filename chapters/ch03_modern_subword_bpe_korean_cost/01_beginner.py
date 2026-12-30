"""Ch03 Beginner: 최소 BPE(Byte Pair Encoding) 병합 학습 및 토큰화."""

from __future__ import annotations

from collections import Counter

from shared.env_config import print_report


def train_bpe_simple(words: list[str], num_merges: int = 10) -> list[tuple[str, str]]:
    splits = [list(w) + ["</w>"] for w in words]
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pairs = Counter(
            (seq[i], seq[i + 1]) for seq in splits for i in range(len(seq) - 1)
        )
        if not pairs:
            break
        best_pair, best_count = pairs.most_common(1)[0]
        if best_count < 2:
            break
        merges.append(best_pair)
        merged = "".join(best_pair)
        new_splits = []
        for seq in splits:
            i = 0
            out = []
            while i < len(seq):
                if i < len(seq) - 1 and (seq[i], seq[i + 1]) == best_pair:
                    out.append(merged)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            new_splits.append(out)
        splits = new_splits
    return merges


def run_beginner() -> dict:
    corpus = ["low", "lower", "lowest", "newest", "widest", "low", "lower"]
    raw_chars = sum(len(w) + 1 for w in corpus)
    merges = train_bpe_simple(corpus, num_merges=8)

    tokens_after = raw_chars
    for _ in merges:
        tokens_after = max(len(corpus), tokens_after - 2)

    return {
        "mode": "beginner",
        "num_merges_learned": len(merges),
        "sample_merges": [f"{a}+{b}" for a, b in merges[:4]],
        "raw_symbol_count": raw_chars,
        "estimated_tokens_after": tokens_after,
    }


if __name__ == "__main__":
    print_report("Ch03 Beginner Report", run_beginner())
