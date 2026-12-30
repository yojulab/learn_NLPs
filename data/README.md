# `learn_NLPs` 실습 데이터 (`data/`)

100% 오프라인·결정론적(`seed=42`)으로 재현 가능한 NLP/LLM 실습용 데이터 자산입니다.

## 디렉터리 구성

| 경로 | 설명 | Git 추적 |
| :--- | :--- | :--- |
| `data/corpus/ko_en_tech_corpus.jsonl` | 한국어 교착어 20문장 + 영어 기술 20문장 (총 40문장) | 추적 (Tracked) |
| `data/long_context/needle_haystack_docs.json` | start / middle / end 위치에 핵심 팩트를 배치한 Long-context 문서셋 | 추적 (Tracked) |
| `data/outputs/` | 챕터 실행 시 생성되는 JSON 리포트 (`ch01_stat_nlp.json` ~ `ch04_kvcache_litm.json`) | 무시 (`.gitignore`) |

## 재생성 명령

```bash
/tmp/lecture_venv/bin/python -m shared.lecture_data
```
