# Ch02. Seq2Seq 병목, MLM vs NTP 마스킹, Greedy vs Beam Search

## 1. 학습 목표 & 데이터

- 고정 컨텍스트 벡터 병목과 Sinusoidal Positional Encoding 상대 거리 특성을 검증합니다.
- `data/corpus/ko_en_tech_corpus.jsonl` 샘플 문장으로 **양방향 MLM(`[MASK]` 복원)** 과 **인과적 NTP(미래 토큰 차단 마스크)** 의 어텐션 가중치 차이를 정량 비교합니다.
- Greedy vs Length-penalized Beam Search 디코딩을 비교합니다.
- 결과 리포트: `data/outputs/ch02_seq2seq_mlm_ntp.json`

## 2. 4가지 실행 모드

```bash
# 1) 직접 실행 (PYTHONPATH 불필요)
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch02_classic_seq2seq_greedy_beam/01_beginner.py
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch02_classic_seq2seq_greedy_beam/02_expert.py

# 2) pytest
/tmp/lecture_venv/bin/pytest chapters/ch02_classic_seq2seq_greedy_beam -v

# 3) 노트북: lab_minimal.ipynb 실행 (cwd = ch02 폴더)
# 4) Docker: cd dockers && ./run.sh exec app pytest chapters/ch02_classic_seq2seq_greedy_beam -v
```
