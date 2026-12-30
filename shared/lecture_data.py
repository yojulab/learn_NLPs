"""Deterministic offline lecture datasets for learn_NLPs (Part 3-1 LLM Day 1-3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CORPUS_PATH = DATA_DIR / "corpus" / "ko_en_tech_corpus.jsonl"
NEEDLE_PATH = DATA_DIR / "long_context" / "needle_haystack_docs.json"
OUTPUTS_DIR = DATA_DIR / "outputs"


def _build_ko_en_corpus() -> list[dict[str, Any]]:
    """Return 40 deterministic Korean agglutinative & English technical sentences."""
    en_sentences = [
        "cat plays in the garden every morning",
        "dog plays in the garden near the tree",
        "cat sleeps on the sofa after dinner",
        "dog sleeps on the sofa by the window",
        "car drives on the road toward the city",
        "bus drives on the road during rush hour",
        "neural language model learns dense word vectors",
        "word vectors capture semantic similarity and context",
        "statistical model uses ngram counts and smoothing",
        "transformer attention connects distant tokens directly",
        "subword tokenizer splits rare words into pieces",
        "language model tokenization reduces context cost optimization",
        "beam search explores multiple decoding hypotheses efficiently",
        "greedy decoding selects the highest probability token",
        "positional encoding injects sequence order into embeddings",
        "kv cache eliminates redundant attention key projections",
        "grouped query attention shrinks inference memory footprint",
        "sparse mixture of experts routes tokens selectively",
        "rotary embeddings preserve relative token distances",
        "long context retrieval degrades near the middle",
    ]
    ko_sentences = [
        "언어모델에서 토큰화 효율성은 한국어 컨텍스트 비용을 결정합니다",
        "한국어는 조사와 어미가 결합되는 교착어 특성 때문에 토큰 수가 증가합니다",
        "서브워드 토크나이저는 희귀 단어를 의미 있는 조각으로 분할합니다",
        "바이트 페어 인코딩은 자주 등장하는 문자 쌍을 반복적으로 병합합니다",
        "유니그램 언어모델은 로그 확률을 최대화하는 최적 분할을 탐색합니다",
        "트랜스포머 모델은 어텐션 메커니즘으로 멀리 떨어진 토큰을 연결합니다",
        "순환 신경망 기반 시퀀스 투 시퀀스는 고정 길이 벡터 병목이 발생합니다",
        "사인 코사인 위치 인코딩은 토큰의 상대적인 순서를 표현합니다",
        "마스크드 언어모델은 양방향 문맥을 활용해 빈칸 토큰을 복원합니다",
        "자기회귀 언어모델은 인과적 마스크로 미래 토큰 참조를 차단합니다",
        "그리디 디코딩은 매 단계마다 가장 높은 확률의 토큰을 선택합니다",
        "빔 서치는 여러 후보 경로를 유지해 전역 확률을 개선합니다",
        "키 값 캐시는 디코딩 단계의 중복 연산을 크게 줄여줍니다",
        "그룹 쿼리 어텐션은 추론 시 메모리 대역폭 사용량을 절감합니다",
        "회전 위치 임베딩은 쿼리와 키 벡터에 상대 위치를 반영합니다",
        "희소 전문가 혼합 모델은 토큰마다 일부 전문가만 활성화합니다",
        "긴 문맥에서 중간 위치에 배치된 핵심 정보는 누락되기 쉽습니다",
        "온도와 탑피 샘플링은 생성 텍스트의 다양성과 안정성을 조절합니다",
        "민피 샘플링은 최고 확률 대비 너무 낮은 후보 토큰을 제거합니다",
        "토큰 압축률이 높을수록 API 입력 비용과 지연 시간이 감소합니다",
    ]
    rows: list[dict[str, Any]] = []
    for idx, text in enumerate(en_sentences, start=1):
        rows.append({"id": f"en-{idx:02d}", "lang": "en", "domain": "nlp_llm", "text": text})
    for idx, text in enumerate(ko_sentences, start=1):
        rows.append({"id": f"ko-{idx:02d}", "lang": "ko", "domain": "nlp_llm", "text": text})
    return rows


def _build_needle_haystack_docs() -> dict[str, Any]:
    """Build deterministic start/middle/end needle-in-a-haystack evaluation bundle."""
    distractors = [
        "Distributed tracing records microservice latency percentiles across availability zones.",
        "Automated canary rollouts monitor HTTP 5xx ratios before shifting full traffic.",
        "PostgreSQL connection pooling prevents backend saturation under bursty workloads.",
        "Container image layers should pin base digests for reproducible security audits.",
        "Object storage lifecycle policies transition cold analytics logs into archival tiers.",
        "Feature flags decouple code deployment from gradual customer cohort activation.",
        "Observability dashboards combine structured logs, metrics, and flame graphs.",
        "Zero-downtime schema migrations use expand-and-contract deployment steps.",
    ]
    needle_key = "deploy_freeze_code"
    needle_value = "ORION-2026-Q4"
    needle_sentence = f"CRITICAL POLICY FACT: The official {needle_key} is {needle_value}."

    cases: list[dict[str, Any]] = []
    for pos_name, insert_idx in (("start", 0), ("middle", len(distractors) // 2), ("end", len(distractors))):
        docs = list(distractors)
        docs.insert(insert_idx, needle_sentence)
        cases.append(
            {
                "position": pos_name,
                "needle_index": insert_idx,
                "num_docs": len(docs),
                "needle_key": needle_key,
                "needle_value": needle_value,
                "documents": docs,
            }
        )
    return {
        "benchmark": "needle_in_a_haystack_offline",
        "version": "1.0",
        "query": f"What is the official {needle_key}?",
        "expected_answer": needle_value,
        "cases": cases,
    }


def ensure_datasets(overwrite: bool = False) -> dict[str, str]:
    """Materialize deterministic committed datasets on disk."""
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    NEEDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if overwrite or not CORPUS_PATH.exists():
        rows = _build_ko_en_corpus()
        with CORPUS_PATH.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if overwrite or not NEEDLE_PATH.exists():
        bundle = _build_needle_haystack_docs()
        NEEDLE_PATH.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "corpus_path": str(CORPUS_PATH),
        "needle_path": str(NEEDLE_PATH),
        "outputs_dir": str(OUTPUTS_DIR),
    }


def load_corpus(lang: str | None = None) -> list[dict[str, Any]]:
    """Load the committed Korean/English technical corpus JSONL."""
    if not CORPUS_PATH.exists():
        ensure_datasets()
    rows: list[dict[str, Any]] = []
    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if lang is None or item.get("lang") == lang:
                rows.append(item)
    return rows


def load_needle_haystack() -> dict[str, Any]:
    """Load the committed Needle-in-a-Haystack long-context benchmark JSON."""
    if not NEEDLE_PATH.exists():
        ensure_datasets()
    return json.loads(NEEDLE_PATH.read_text(encoding="utf-8"))


def write_output_json(filename: str, payload: dict[str, Any]) -> Path:
    """Write a JSON report into data/outputs/ (gitignored)."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / filename
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    paths = ensure_datasets(overwrite=True)
    all_rows = load_corpus()
    needle = load_needle_haystack()
    summary = {
        "paths": paths,
        "corpus_total": len(all_rows),
        "corpus_en": sum(1 for r in all_rows if r["lang"] == "en"),
        "corpus_ko": sum(1 for r in all_rows if r["lang"] == "ko"),
        "needle_cases": [c["position"] for c in needle["cases"]],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
