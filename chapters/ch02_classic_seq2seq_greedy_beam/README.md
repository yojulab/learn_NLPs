# Ch02. Seq2Seq 병목, Positional Encoding & Greedy vs Beam Search

## 1. 단원 학습 목표 & 아키텍처 위치

RNN 기반 Seq2Seq가 긴 시퀀스에서 겪는 **고정 길이 컨텍스트 병목(Bottleneck)** 을 시뮬레이션하고, Transformer로 넘어가는 핵심 다리인 **Sinusoidal 절대 위치 인코딩** 과 **Greedy vs 길이 패널티 Beam Search 디코딩** 을 구현합니다.

- 입력 시퀀스 길이가 늘어날 때 단일 고정 컨텍스트 벡터의 정보 보존율(재구성 코사인 유사도)이 저하되는 현상을 정량화합니다.
- Sinusoidal Positional Encoding($\sin/\cos$) 행렬을 생성하고 위치별 직교·상대거리 특성을 확인합니다.
- Greedy 디코딩과 길이 패널티(Length Penalty)가 적용된 Beam Search 트리 탐색의 누적 로그 확률을 비교합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    SEQ["가변 길이 입력\n(T = 4..32)"] --> BN["고정 컨텍스트 병목\n(Info Retention 감소)"]
    SEQ --> PE["Sinusoidal PE\n(sin / cos Matrix)"]
    PE --> DEC["디코딩 트리 탐색"]
    DEC --> GR["Greedy Decoding\n(매 스텝 argmax)"]
    DEC --> BM["Beam Search\n(width=k, Length Penalty)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 역할 |
| :--- | :--- |
| `__init__.py` | 단원 패키지 초기화 |
| `01_beginner.py` | Sinusoidal Positional Encoding 및 단순 Greedy 디코딩 실습 |
| `02_expert.py` | Seq2Seq 병목 시뮬레이션, Greedy vs Length-penalized Beam Search 점수 비교 |
| `lab_minimal.ipynb` | 입문/전문가 실행 결과 비교용 경량 Jupyter 노트북 |
| `test_ch02.py` | 수치 불변식 및 반환 스키마 검증용 pytest |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers
./run.sh exec app python chapters/ch02_classic_seq2seq_greedy_beam/01_beginner.py
./run.sh exec app python chapters/ch02_classic_seq2seq_greedy_beam/02_expert.py
./run.sh exec app pytest chapters/ch02_classic_seq2seq_greedy_beam/test_ch02.py -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch02_classic_seq2seq_greedy_beam/01_beginner.py
PYTHONPATH=. python chapters/ch02_classic_seq2seq_greedy_beam/02_expert.py
PYTHONPATH=. pytest chapters/ch02_classic_seq2seq_greedy_beam/test_ch02.py -v
```

### AI CLI 실습 프롬프트 (3선)
1. "Seq2Seq의 고정 크기 컨텍스트 병목이 Attention 메커니즘으로 어떻게 해소되는지 설명해줘."
2. "Beam Search에서 길이 패널티 `alpha`가 없을 때 모델이 지나치게 짧은 문장을 선호하는 이유를 설명해줘."
3. "Sinusoidal Positional Encoding에서 `PE(pos + k)`가 `PE(pos)`의 선형 변환으로 표현되는 성질을 보여줘."

## 5. 핵심 체크리스트 & 실무 팁

- [ ] Beam Search 점수 계산 시 확률 곱셈 대신 로그 확률 합산을 사용해 언더플로우를 방지했는가?
- [ ] 길이 패널티 정규화 식 `score / ((5 + len) / 6)^alpha` 또는 `score / len^alpha`를 명확히 적용했는가?
- [ ] Sinusoidal PE 생성 시 짝수 차원은 `sin`, 홀수 차원은 `cos`을 올바르게 할당했는가?
- [ ] 실무 팁: 기계번역/요약에서는 Beam Search가 유리하지만, 현대 대화형 LLM에서는 다양성을 위해 Ch04의 Top-p/Min-p 샘플링이 더 널리 사용됩니다.
