# Ch04. RoPE + GQA + Sparse MoE, KV Cache & Lost-in-the-Middle

## 1. 학습 목표 & 데이터

- RoPE + Grouped-Query Attention + Top-k Sparse MoE 디코더 블록과 KV Cache O(T²)→O(T) 가속을 구현합니다.
- Temperature / Top-k / Top-p / Min-p 통합 샘플러와 `data/long_context/needle_haystack_docs.json` 기반 **Lost-in-the-Middle(start/middle/end)** U자 민감도 진단을 수행합니다.
- 결과 리포트: `data/outputs/ch04_kvcache_litm.json`

## 2. 4가지 실행 모드

```bash
# 1) 직접 실행 (PYTHONPATH 불필요)
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch04_modern_decoder_rope_gqa_kvcache/01_beginner.py
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch04_modern_decoder_rope_gqa_kvcache/02_expert.py

# 2) pytest
/tmp/lecture_venv/bin/pytest chapters/ch04_modern_decoder_rope_gqa_kvcache -v

# 3) 노트북: lab_minimal.ipynb 실행 (cwd = ch04 폴더)
# 4) Docker: cd dockers && ./run.sh exec app pytest chapters/ch04_modern_decoder_rope_gqa_kvcache -v
```
