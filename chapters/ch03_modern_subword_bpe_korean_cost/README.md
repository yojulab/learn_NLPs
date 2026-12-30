# Ch03. 서브워드 BPE / Unigram & 한국어 토큰 비용 분석

## 1. 학습 목표 & 데이터

- `data/corpus/ko_en_tech_corpus.jsonl`(한국어 20 + 영어 20문장)로 영어 전용 BPE와 다국어 Unigram 토크나이저를 학습합니다.
- 한국어 교착어의 Fertility, 압축률(bytes/token), 10,000건 기준 API 비용 차이를 측정합니다.
- 결과 리포트: `data/outputs/ch03_tokenizer_cost.json`

## 2. 4가지 실행 모드

```bash
# 1) 직접 실행 (PYTHONPATH 불필요)
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch03_modern_subword_bpe_korean_cost/01_beginner.py
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch03_modern_subword_bpe_korean_cost/02_expert.py

# 2) pytest
/tmp/lecture_venv/bin/pytest chapters/ch03_modern_subword_bpe_korean_cost -v

# 3) 노트북: lab_minimal.ipynb 실행 (cwd = ch03 폴더)
# 4) Docker: cd dockers && ./run.sh exec app pytest chapters/ch03_modern_subword_bpe_korean_cost -v
```
