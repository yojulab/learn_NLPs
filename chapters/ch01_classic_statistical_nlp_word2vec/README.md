# Ch01. 통계 기반 NLP, Word2Vec (SGNS) & GloVe

## 1. 학습 목표 & 데이터

- `data/corpus/ko_en_tech_corpus.jsonl`(영어 20문장)을 로드해 BoW/TF-IDF 코사인 유사도와 Bigram/Trigram Laplace Perplexity를 계산합니다.
- Word2Vec SGNS와 **GloVe 동시발생 행렬(1/d 거리 가중 최소제곱)** 임베딩을 순수 NumPy로 학습하고 손실 감소를 검증합니다.
- 결과 리포트: `data/outputs/ch01_stat_nlp.json`

## 2. 4가지 실행 모드

```bash
# 1) 직접 실행 (PYTHONPATH 불필요)
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch01_classic_statistical_nlp_word2vec/01_beginner.py
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch01_classic_statistical_nlp_word2vec/02_expert.py

# 2) pytest
/tmp/lecture_venv/bin/pytest chapters/ch01_classic_statistical_nlp_word2vec -v

# 3) 노트북: lab_minimal.ipynb 실행 (cwd = ch01 폴더)
# 4) Docker: cd dockers && ./run.sh exec app pytest chapters/ch01_classic_statistical_nlp_word2vec -v
```
