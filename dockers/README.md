# Docker 실습 환경 가이드 (`learn_NLPs`)

## 1. 빠른 시작 (3단계)

```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app pytest -v
```

## 2. 데이터 준비 및 4가지 실행 모드

```bash
# 0) 결정론적 실습 데이터 재생성 (기본적으로 data/에 커밋되어 있음)
./run.sh exec app python -m shared.lecture_data

# 1) 직접 스크립트 실행 (PYTHONPATH 없이 실행 가능)
./run.sh exec app python chapters/ch01_classic_statistical_nlp_word2vec/01_beginner.py
./run.sh exec app python chapters/ch01_classic_statistical_nlp_word2vec/02_expert.py

# 2) 전체 pytest 회귀 검증
./run.sh exec app pytest chapters -v

# 3) 노트북(lab_minimal.ipynb): VS Code / Jupyter 커널에서 챕터 폴더 기준으로 실행
```

각 `02_expert.py` 실행 결과는 `data/outputs/`(Git 무시) 아래 JSON 리포트로 저장됩니다:
- `ch01_stat_nlp.json`, `ch02_seq2seq_mlm_ntp.json`, `ch03_tokenizer_cost.json`, `ch04_kvcache_litm.json`

선택적으로 로컬 LLM 연동을 위해 Ollama 서비스를 함께 실행할 수 있습니다:

```bash
./run.sh --profile all up -d
```

## 3. 문제 해결 (Troubleshooting)

- **권한 오류 (`run.sh`)**: `chmod +x dockers/run.sh` 실행
- **모듈 임포트 오류**: 각 스크립트 상단에 `_REPO_ROOT` `sys.path` 부트스트랩이 포함되어 있어 `PYTHONPATH` 없이 실행됩니다.
- **중지 및 정리**: `./run.sh --profile all down`
