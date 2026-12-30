# Docker 실습 환경 가이드 (`learn_NLPs`)

## 1. 빠른 시작 (3단계)

```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app pytest -v
```

선택적으로 로컬 LLM 연동을 위해 Ollama 서비스를 함께 실행할 수 있습니다:

```bash
./run.sh --profile all up -d
```

## 2. 단원별 스크립트 실행 예시

```bash
./run.sh exec app python chapters/ch01_classic_statistical_nlp_word2vec/01_beginner.py
./run.sh exec app python chapters/ch01_classic_statistical_nlp_word2vec/02_expert.py
```

## 3. 문제 해결 (Troubleshooting)

- **권한 오류 (`run.sh`)**: `chmod +x dockers/run.sh` 실행
- **모듈 임포트 오류**: 컨테이너 내부 `PYTHONPATH=/apps/learn_NLPs` 환경변수 확인 또는 `uv pip install --system --no-cache -e .` 재실행
- **중지 및 정리**: `./run.sh --profile all down`
