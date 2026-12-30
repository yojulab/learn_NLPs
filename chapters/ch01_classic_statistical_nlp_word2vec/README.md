# Ch01. 통계 기반 NLP & Word2Vec (SGNS)

## 1. 단원 학습 목표 & 아키텍처 위치

LLM 이전 시대의 핵심 표현 기법인 **BoW/TF-IDF 희소 벡터**, **N-gram 라플라스 스무딩 언어 모델(Perplexity)**, 그리고 **Skip-gram with Negative Sampling(SGNS) 정적 임베딩**을 순수 NumPy로 구현하며 언어 모델링의 본질을 이해합니다.

- 코퍼스에서 BoW 카운트 행렬과 TF-IDF 가중치 행렬을 계산하고 문서 코사인 유사도를 비교합니다.
- Bigram / Trigram 라플라스 스무딩 언어 모델로 문장 확률을 추정하고 `Perplexity(PPL)`를 평가합니다.
- Skip-gram + Negative Sampling(SGNS) 목적함수를 확률적 경사 하강법으로 학습해 학습 전/후 손실 감소와 단어 유사도를 검증합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    C["미니 코퍼스\n(토큰 시퀀스)"] --> TF["BoW / TF-IDF\n(희소 벡터 유사도)"]
    C --> NG["Bigram / Trigram\n(Laplace + Perplexity)"]
    C --> SG["SGNS Word2Vec\n(Negative Sampling)"]
    SG --> SIM["밀집 임베딩 유사도\n(Loss 감소 / Cosine)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 역할 |
| :--- | :--- |
| `__init__.py` | 단원 패키지 초기화 |
| `01_beginner.py` | BoW/TF-IDF 및 Bigram Perplexity 최소 실습 |
| `02_expert.py` | Bigram/Trigram 라플라스 스무딩 비교 및 SGNS Word2Vec 직접 학습 |
| `lab_minimal.ipynb` | 입문/전문가 실행 결과 비교용 경량 Jupyter 노트북 |
| `test_ch01.py` | 수치 불변식 및 반환 스키마 검증용 pytest |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers
./run.sh exec app python chapters/ch01_classic_statistical_nlp_word2vec/01_beginner.py
./run.sh exec app python chapters/ch01_classic_statistical_nlp_word2vec/02_expert.py
./run.sh exec app pytest chapters/ch01_classic_statistical_nlp_word2vec/test_ch01.py -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch01_classic_statistical_nlp_word2vec/01_beginner.py
PYTHONPATH=. python chapters/ch01_classic_statistical_nlp_word2vec/02_expert.py
PYTHONPATH=. pytest chapters/ch01_classic_statistical_nlp_word2vec/test_ch01.py -v
```

### AI CLI 실습 프롬프트 (3선)
1. "N-gram 언어 모델에서 라플라스 스무딩(`+1`)이 희소한 코퍼스의 확률 질량을 과도하게 재분배하는 이유를 설명해줘."
2. "Word2Vec SGNS가 전체 Softmax 대신 Negative Sampling을 쓰는 계산 복잡도 관점의 이점을 비교해줘."
3. "TF-IDF와 Word2Vec이 다의어(예: '배', '사과')를 표현할 때 겪는 근본적 한계를 정리해줘."

## 5. 핵심 체크리스트 & 실무 팁

- [ ] Perplexity 계산 시 `log(0)`을 방지하도록 스무딩 확률을 양수로 보장했는가?
- [ ] SGNS 시그모이드 함수에 `np.clip(x, -20, 20)`을 적용해 오버플로우를 막았는가?
- [ ] 어휘 사전(Vocabulary) 크기가 커질 때 OOV 토큰 처리 폴백을 두었는가?
- [ ] 실무 팁: 키워드 정확 매칭(법률 코드, 제품명)에서는 여전히 BM25/TF-IDF가 강력하므로 밀집 임베딩과 하이브리드로 결합하는 것이 표준입니다.
