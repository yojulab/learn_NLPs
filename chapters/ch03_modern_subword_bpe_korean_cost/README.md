# Ch03. 서브워드 토큰화(BPE/Unigram) & 한국어 비용 분석

## 1. 단원 학습 목표 & 아키텍처 위치

LLM API 비용과 컨텍스트 창 효율은 토크나이저 설계에 의해 크게 좌우됩니다. 이 단원에서는 **BPE(Byte Pair Encoding)와 Unigram 서브워드 토크나이저** 를 직접 구현하고, 교착어인 한국어의 **Fertility(단어당 토큰 수)** 및 **압축률·토큰 비용** 차이를 정량 분석합니다.

- 빈도 기반 병합 규칙을 학습하는 BPE 토크나이저를 처음부터 구현합니다.
- 로그 확률 최대화(Viterbi 분할) 기반 Unigram 서브워드 토크나이저를 구현해 BPE와 비교합니다.
- 한국어 vs 영어 문장의 UTF-8 바이트 대비 토큰 압축률, 단어당 토큰 수(Fertility), 컨텍스트 비용(USD)을 추정합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    TXT["한/영 혼합 코퍼스"] --> BPE["BPE Trainer\n(Pair Freq Merge)"]
    TXT --> UNI["Unigram Trainer\n(Viterbi Log-Prob)"]
    BPE --> MET["효율 지표 분석\n(Fertility / Compression)"]
    UNI --> MET
    MET --> COST["컨텍스트 비용 추정\n(Input / Output USD)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 역할 |
| :--- | :--- |
| `__init__.py` | 단원 패키지 초기화 |
| `01_beginner.py` | 간단한 문자 쌍 병합 BPE 학습 및 인코딩 최소 실습 |
| `02_expert.py` | BPE vs Unigram 서브워드 토크나이저, 한국어 Fertility/압축률 비교 및 비용 추정기 |
| `lab_minimal.ipynb` | 입문/전문가 실행 결과 비교용 경량 Jupyter 노트북 |
| `test_ch03.py` | 수치 불변식 및 반환 스키마 검증용 pytest |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers
./run.sh exec app python chapters/ch03_modern_subword_bpe_korean_cost/01_beginner.py
./run.sh exec app python chapters/ch03_modern_subword_bpe_korean_cost/02_expert.py
./run.sh exec app pytest chapters/ch03_modern_subword_bpe_korean_cost/test_ch03.py -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch03_modern_subword_bpe_korean_cost/01_beginner.py
PYTHONPATH=. python chapters/ch03_modern_subword_bpe_korean_cost/02_expert.py
PYTHONPATH=. pytest chapters/ch03_modern_subword_bpe_korean_cost/test_ch03.py -v
```

### AI CLI 실습 프롬프트 (3선)
1. "한국어 교착어(조사/어미 결합)가 영어 중심 BPE 토크나이저에서 Fertility와 API 비용을 높이는 이유를 설명해줘."
2. "BPE(Bottom-up 병합)와 Unigram(Top-down 확률 분할)의 어휘 학습 방향과 다중 분할 가능성을 비교해줘."
3. "동일 의미의 한국어 프롬프트를 영어로 번역해 호출할 때 토큰 수 절감과 번역 품질 손실의 트레이드오프를 분석해줘."

## 5. 핵심 체크리스트 & 실무 팁

- [ ] UTF-8 바이트 길이(`len(text.encode('utf-8'))`)와 문자 길이(`len(text)`)를 구분해 압축률을 계산했는가?
- [ ] Unigram Viterbi 분할 시 어휘에 없는 단일 문자(OOV)가 발생해도 `<UNK>` 또는 문자 단위 폴백을 제공했는가?
- [ ] 비용 추정 시 입력/출력 토큰 단가(1M tokens 기준)를 별도로 관리했는가?
- [ ] 실무 팁: 한국어 서비스에서 토큰 비용과 응답 지연을 줄이려면, 한국어 어휘 비율이 높은 토크나이저(예: 최신 다국어 모델)를 선택하고 시스템 프롬프트를 간결하게 유지하세요.
