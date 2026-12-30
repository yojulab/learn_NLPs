# Ch04. 현대 디코더 (RoPE·GQA·Sparse MoE·KV Cache) & 샘플링 진단

## 1. 단원 학습 목표 & 아키텍처 위치

`learn_NLPs`의 최종 단원으로, 최신 오픈웨이트 LLM 디코더(Llama/Qwen/Mixtral 계열)의 핵심 빌딩 블록과 추론 최적화, 디코딩 샘플링 및 장문 위치 민감도 진단을 순수 NumPy로 통합 실습합니다.

- **RoPE(Rotary Position Embedding)** 로 Query/Key 벡터를 상대 위치 각도만큼 회전시킵니다.
- **GQA(Grouped-Query Attention)** 와 **Top-k Sparse MoE 게이팅** 디코더 블록을 구성합니다.
- **KV Cache** 적용 전($O(T^2)$) vs 적용 후($O(T)$) 생성 FLOPs/지연시간을 벤치마크하고, `Temperature / Top-k / Top-p / Min-p` 샘플러와 **Lost-in-the-Middle** 위치 민감도 곡선을 진단합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    X["입력 토큰 임베딩"] --> ROPE["RoPE 회전\n(Relative Position)"]
    ROPE --> GQA["GQA + KV Cache\n(O(T^2) -> O(T))"]
    GQA --> MOE["Top-k Sparse MoE\n(Router Gating)"]
    MOE --> SAMP["샘플러\n(Temp/Top-k/Top-p/Min-p)"]
    SAMP --> LIM["Lost-in-the-Middle\n(위치 민감도 진단)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 역할 |
| :--- | :--- |
| `__init__.py` | 단원 패키지 초기화 |
| `01_beginner.py` | RoPE 회전 및 Temperature/Top-k 샘플링 최소 실습 |
| `02_expert.py` | GQA + Top-k Sparse MoE 디코더, KV Cache O(T²)→O(T) 벤치마크, Min-p 샘플러 및 Lost-in-the-Middle 진단 |
| `lab_minimal.ipynb` | 입문/전문가 실행 결과 비교용 경량 Jupyter 노트북 |
| `test_ch04.py` | 수치 불변식 및 반환 스키마 검증용 pytest |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers
./run.sh exec app python chapters/ch04_modern_decoder_rope_gqa_kvcache/01_beginner.py
./run.sh exec app python chapters/ch04_modern_decoder_rope_gqa_kvcache/02_expert.py
./run.sh exec app pytest chapters/ch04_modern_decoder_rope_gqa_kvcache/test_ch04.py -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch04_modern_decoder_rope_gqa_kvcache/01_beginner.py
PYTHONPATH=. python chapters/ch04_modern_decoder_rope_gqa_kvcache/02_expert.py
PYTHONPATH=. pytest chapters/ch04_modern_decoder_rope_gqa_kvcache/test_ch04.py -v
```

### AI CLI 실습 프롬프트 (3선)
1. "MHA 대신 GQA(Grouped-Query Attention)를 사용할 때 KV Cache 메모리 사용량이 어떻게 줄어드는지 계산해줘."
2. "Top-p(Nucleus) 샘플링과 Min-p 샘플링의 차이를 고확신/저확신 로짓 분포 예시로 비교해줘."
3. "Lost-in-the-Middle 현상이 RAG 프롬프트 설계에서 문서 배치 전략에 주는 시사점을 정리해줘."

## 5. 핵심 체크리스트 & 실무 팁

- [ ] RoPE 회전 적용 시 벡터 L2 노름이 보존되는지(`||RoPE(q)|| == ||q||`) 확인했는가?
- [ ] Top-k / Top-p / Min-p 필터링 후 남은 후보가 비어 있을 경우 `argmax` 폴백을 두었는가?
- [ ] KV Cache 벤치마크에서 프리필(Prefill)과 디코드(Decode) 단계의 FLOPs를 구분해 비교했는가?
- [ ] 실무 팁: 장문 RAG에서는 핵심 근거 문서를 프롬프트의 **맨 앞(Beginning)** 또는 **맨 뒤(End)** 에 배치하면 Lost-in-the-Middle 손실을 크게 줄일 수 있습니다.
