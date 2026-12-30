# learn_NLPs — Part 3-1. LLM 1~3일차: NLP·토큰화·Transformer·디코딩

통계 기반 NLP·Word2Vec에서 출발해 Seq2Seq·Beam Search, 서브워드 BPE/Unigram 토큰화 및 한국어 비용 분석, 현대적 RoPE·GQA·Sparse MoE·KV Cache 디코더와 샘플링/위치 민감도 진단까지 **오프라인 환경에서 재현 가능하도록** 구성한 실습 저장소입니다.

## 커리큘럼 매핑 요약

| 단원 | 폴더 | 핵심 주제 | 알고리즘/지표 |
| :--- | :--- | :--- | :--- |
| Ch 01 | `chapters/ch01_classic_statistical_nlp_word2vec` | 통계 NLP & 정적 임베딩 | BoW, TF-IDF, Bigram/Trigram Perplexity, SGNS Word2Vec & **GloVe 동시발생 행렬** (`data/outputs/ch01_stat_nlp.json`) |
| Ch 02 | `chapters/ch02_classic_seq2seq_greedy_beam` | Seq2Seq & 마스크/디코딩 | 고정 컨텍스트 병목, Sinusoidal PE, **MLM vs NTP 인과적 마스크 비교**, Greedy vs Beam Search (`data/outputs/ch02_seq2seq_mlm_ntp.json`) |
| Ch 03 | `chapters/ch03_modern_subword_bpe_korean_cost` | 서브워드 토크나이저 & 비용 | `ko_en_tech_corpus.jsonl` 학습 BPE / Unigram, 한국어 교착어 Fertility & API 비용 (`data/outputs/ch03_tokenizer_cost.json`) |
| Ch 04 | `chapters/ch04_modern_decoder_rope_gqa_kvcache` | 현대 디코더 & 샘플링 | RoPE + GQA + Top-k Sparse MoE, KV Cache 벤치마크, Top-k/Top-p/Min-p & **Needle Lost-in-the-Middle** (`data/outputs/ch04_kvcache_litm.json`) |

## 실습 데이터 (`data/`)

- `data/corpus/ko_en_tech_corpus.jsonl`: 한국어 교착어 20문장 + 영어 기술 20문장 (총 40문장, tracked)
- `data/long_context/needle_haystack_docs.json`: start / middle / end 위치 needle 문서셋 (tracked)
- `data/outputs/`: 챕터 실행 리포트 JSON (`.gitignore` 제외)

```bash
/tmp/lecture_venv/bin/python -m shared.lecture_data
```

## 4가지 실행 모드

1. **직접 실행 (`PYTHONPATH` 불필요)**
   ```bash
   env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch01_classic_statistical_nlp_word2vec/01_beginner.py
   env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch01_classic_statistical_nlp_word2vec/02_expert.py
   ```
2. **자동 검증 (`pytest`)**
   ```bash
   /tmp/lecture_venv/bin/pytest chapters -v
   ```
3. **경량 노트북 (`lab_minimal.ipynb`)**
   각 챕터 폴더에서 `lab_minimal.ipynb`의 코드 셀을 순서대로 실행합니다.
4. **Docker 실행**
   ```bash
   cd dockers
   ./run.sh --profile app up -d --build
   ./run.sh exec app pytest -v
   ```

## 전체 파이프라인 아키텍처

```mermaid
flowchart LR
    A["Ch01: Statistical NLP
(TF-IDF / N-gram / SGNS)"] --> B["Ch02: Seq2Seq & Decoding
(PE / Greedy / Beam)"]
    B --> C["Ch03: Subword & Cost
(BPE / Unigram / Korean)"]
    C --> D["Ch04: Modern Decoder
(RoPE / GQA / MoE / KV)"]
```

## Docker 3단계 빠른 시작

```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app pytest -v
```

## 실습 파일 가이드 (`01_beginner.py` vs `02_expert.py` vs `lab_minimal.ipynb`)

- **`01_beginner.py`**: 핵심 원리를 최소 코드(40~70줄)로 확인하는 입문 스크립트 (`run_beginner() -> dict`)
- **`02_expert.py`**: Pydantic/dataclass 검증, 정량 평가 지표, 예외/폴백 처리를 포함한 실무형 코드 (`run_expert() -> dict`)
- **`lab_minimal.ipynb`**: Markdown 설명과 입문·전문가 실행 비교 셀로 구성된 경량 노트북
- **`test_chXX.py`**: 오프라인에서 핵심 수치 불변식을 자동 검증하는 pytest 테스트

---

## Legacy / Reference Archive

### 강의 내용 참조 : https://github.com/insightcampus/sesac-nlp
* 주요 참조 
  * https://gluebenchmark.com/


|   종류   |   주제   | 주요 항목 | 작성 |데이터| 참조 |
| :------: | :------: | --------- | ----------------- |-| :--: |
| webscraping | request | Naver News, blog | |-|[ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/03%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%20%E1%84%83%E1%85%A6%E1%84%8B%E1%85%B5%E1%84%90%E1%85%A5%20%E1%84%89%E1%85%AE%E1%84%8C%E1%85%B5%E1%86%B8%20-%20%E1%84%82%E1%85%A6%E1%84%8B%E1%85%B5%E1%84%87%E1%85%A5%20%E1%84%82%E1%85%B2%E1%84%89%E1%85%B3%2C%20%E1%84%87%E1%85%B3%E1%86%AF%E1%84%85%E1%85%A9%E1%84%80%E1%85%B3%20%E1%84%89%E1%85%AE%E1%84%8C%E1%85%B5%E1%86%B8.ipynb) |
| 전처리 | nltk | pos_tag | [ipynb english](./codes/NLTK_english.ipynb)|-| [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/04%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%8C%E1%85%A5%E1%86%AB%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20(Preprocessing).ipynb) |
| 전처리 | konlpy |  | [ipynb](./codes/NLTK_korean.ipynb), [ipynb](./codes/Natural_Language_Processing_beginner.ipynb)|| [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/04%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%8C%E1%85%A5%E1%86%AB%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20(Preprocessing).ipynb) |
| preprocess | one-hot | sklearn OneHotEncoder/LabelEncoder, 유사도 계산 |  |-| [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/06%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB(Representation)%20-%20%E1%84%83%E1%85%A1%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8B%E1%85%B4%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB%20(%E1%84%8B%E1%85%AF%E1%86%AB%E1%84%92%E1%85%A1%E1%86%BA%E1%84%8B%E1%85%B5%E1%86%AB%E1%84%8F%E1%85%A9%E1%84%83%E1%85%B5%E1%86%BC%2C%20%E1%84%8B%E1%85%B2%E1%84%89%E1%85%A1%E1%84%83%E1%85%A9%E1%84%80%E1%85%A8%E1%84%89%E1%85%A1%E1%86%AB%2C%20%E1%84%83%E1%85%A1%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8B%E1%85%B5%E1%86%B7%E1%84%87%E1%85%A6%E1%84%83%E1%85%B5%E1%86%BC%20%E1%84%80%E1%85%A2%E1%84%8B%E1%85%AD).ipynb) |
| Word Representation | TF-IDF(sklearn,gensim) |+coding,+CountVectorizer,?TfidfVectorizer,+TfidfModel,linear_kernel,| | -|[ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/08%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB(Representation)%20-%20%E1%84%83%E1%85%A1%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8B%E1%85%B4%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB%20(TF-IDF%2C%20nGram).ipynb) |
| Word Representation | n-gram | ? | ? | ?|
| Doc Representation | BoW(sklearn,gensim),TDM | +coding,+CountVectorizer | ? | -|[ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/10%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB(Representation)%20-%20%E1%84%86%E1%85%AE%E1%86%AB%E1%84%89%E1%85%A5%E1%84%8B%E1%85%B4%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB%20(BoW%2C%20TDM).ipynb)|
| Doc Representation | TF-IDF(sklearn,gensim) |+coding, TfidfVectorizer | | [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/12%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB(Representation)%20-%20%E1%84%86%E1%85%AE%E1%86%AB%E1%84%89%E1%85%A5%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB%20(TF-IDF).ipynb) |
| Word Representation | TF-IDF(sklearn,gensim) |+coding,+CountVectorizer,?TfidfVectorizer,+TfidfModel,linear_kernel,| | -|[ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/08%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB(Representation)%20-%20%E1%84%83%E1%85%A1%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8B%E1%85%B4%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB%20(TF-IDF%2C%20nGram).ipynb) |
| Word Representation | n-gram | ? | ? | 누락|
| Doc Representation | BoW(sklearn,gensim),TDM | +coding,+CountVectorizer | ? | -|[ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/10%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB(Representation)%20-%20%E1%84%86%E1%85%AE%E1%86%AB%E1%84%89%E1%85%A5%E1%84%8B%E1%85%B4%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB%20(BoW%2C%20TDM).ipynb)|
| Doc Representation | TF-IDF(sklearn,gensim) |+coding, TfidfVectorizer | | [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/12%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB(Representation)%20-%20%E1%84%86%E1%85%AE%E1%86%AB%E1%84%89%E1%85%A5%20%E1%84%91%E1%85%AD%E1%84%92%E1%85%A7%E1%86%AB%20(TF-IDF).ipynb), xlsx |
| Keyword Extraction | word cloud, TF-IDF(sklearn,gensim) | Macab, bs4 | [?wordcloud](./codes/wordcloud.ipynb),[wordcloud](./codes/wordcloud_wikipedi.ipynb) |?Naver News| [pdf](https://github.com/insightcampus/sesac-nlp/blob/main/17%20%E1%84%80%E1%85%A1%E1%86%BC%E1%84%8B%E1%85%B4%20-%20%E1%84%90%E1%85%A9%E1%86%BC%E1%84%80%E1%85%A8%E1%84%80%E1%85%B5%E1%84%87%E1%85%A1%E1%86%AB%20%E1%84%8C%E1%85%A1%E1%84%8B%E1%85%A7%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20-%20%E1%84%8F%E1%85%B5%E1%84%8B%E1%85%AF%E1%84%83%E1%85%B3%20%E1%84%8E%E1%85%AE%E1%84%8E%E1%85%AE%E1%86%AF%20(TF-IDF).pdf),[ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/18%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%90%E1%85%A9%E1%86%BC%E1%84%80%E1%85%A8%E1%84%80%E1%85%B5%E1%84%87%E1%85%A1%E1%86%AB%20%E1%84%8C%E1%85%A1%E1%84%8B%E1%85%A7%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20-%20%E1%84%8F%E1%85%B5%E1%84%8B%E1%85%AF%E1%84%83%E1%85%B3%20%E1%84%8E%E1%85%AE%E1%84%8E%E1%85%AE%E1%86%AF%20(TF-IDF).ipynb) |
| Keyword Extraction  | Textbank | +coding, networkx | [-]() | 데이터 |[pdf](https://github.com/insightcampus/sesac-nlp/blob/main/19%20%EA%B0%95%EC%9D%98%20-%20%ED%86%B5%EA%B3%84%EA%B8%B0%EB%B0%98%20%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC%20-%20%ED%82%A4%EC%9B%8C%EB%93%9C%20%EC%B6%94%EC%B6%9C%20(TextRank).pdf), [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/20%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%90%E1%85%A9%E1%86%BC%E1%84%80%E1%85%A8%E1%84%80%E1%85%B5%E1%84%87%E1%85%A1%E1%86%AB%20%E1%84%8C%E1%85%A1%E1%84%8B%E1%85%A7%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20-%20%E1%84%8F%E1%85%B5%E1%84%8B%E1%85%AF%E1%84%83%E1%85%B3%20%E1%84%8E%E1%85%AE%E1%84%8E%E1%85%AE%E1%86%AF%20(TextRank).ipynb), xlsx |
| Doc Summarization | Luhn Summerizer | Mecab, nltk, +coding | [-]() | 데이터 |[pdf](https://github.com/insightcampus/sesac-nlp/blob/main/21%20%EA%B0%95%EC%9D%98%20-%20%ED%86%B5%EA%B3%84%EA%B8%B0%EB%B0%98%20%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC%20-%20%EB%AC%B8%EC%84%9C%20%EC%9A%94%EC%95%BD%20(Luhn%20Summerizer).pdf),[ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/22%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%90%E1%85%A9%E1%86%BC%E1%84%80%E1%85%A8%E1%84%80%E1%85%B5%E1%84%87%E1%85%A1%E1%86%AB%20%E1%84%8C%E1%85%A1%E1%84%8B%E1%85%A7%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20-%20%E1%84%86%E1%85%AE%E1%86%AB%E1%84%89%E1%85%A5%20%E1%84%8B%E1%85%AD%E1%84%8B%E1%85%A3%E1%86%A8%20(Luhn%20Summerizer).ipynb)|
| Doc Summarization | TextRank | Mecab, nltk, +coding(자카드유사도) | [-]() | 데이터 |[pdf](https://github.com/insightcampus/sesac-nlp/blob/main/23%20%EA%B0%95%EC%9D%98%20-%20%ED%86%B5%EA%B3%84%EA%B8%B0%EB%B0%98%20%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC%20-%20%EB%AC%B8%EC%84%9C%20%EC%9A%94%EC%95%BD%20(TextRank).pdf), [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/24%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%90%E1%85%A9%E1%86%BC%E1%84%80%E1%85%A8%E1%84%80%E1%85%B5%E1%84%87%E1%85%A1%E1%86%AB%20%E1%84%8C%E1%85%A1%E1%84%8B%E1%85%A7%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20-%20%E1%84%86%E1%85%AE%E1%86%AB%E1%84%89%E1%85%A5%20%E1%84%8B%E1%85%AD%E1%84%8B%E1%85%A3%E1%86%A8%20(TextRank).ipynb), xlsx |
| Topic Modeling | LSA | 주요 항목 | [-]() | 데이터 |[pdf](https://github.com/insightcampus/sesac-nlp/blob/main/25%20%EA%B0%95%EC%9D%98%20-%20%ED%86%B5%EA%B3%84%EA%B8%B0%EB%B0%98%20%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC%20-%20%ED%86%A0%ED%94%BD%EB%AA%A8%EB%8D%B8%EB%A7%81%20(LSA).pdf), [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/26%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%90%E1%85%A9%E1%86%BC%E1%84%80%E1%85%A8%E1%84%80%E1%85%B5%E1%84%87%E1%85%A1%E1%86%AB%20%E1%84%8C%E1%85%A1%E1%84%8B%E1%85%A7%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20-%20%E1%84%90%E1%85%A9%E1%84%91%E1%85%B5%E1%86%A8%E1%84%86%E1%85%A9%E1%84%83%E1%85%A6%E1%86%AF%E1%84%85%E1%85%B5%E1%86%BC%20(LSA).ipynb) |
| Topic Modeling | LDA | pyLDAvis,LatentDirichletAllocation(sklearn),LdaModel(gensim)  | [ipynb part](./codes/TM_totalcode_1124.ipynb) | fetch_20newsgroups(sklearn) |[ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/28%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%90%E1%85%A9%E1%86%BC%E1%84%80%E1%85%A8%E1%84%80%E1%85%B5%E1%84%87%E1%85%A1%E1%86%AB%20%E1%84%8C%E1%85%A1%E1%84%8B%E1%85%A7%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20-%20%E1%84%90%E1%85%A9%E1%84%91%E1%85%B5%E1%86%A8%E1%84%86%E1%85%A9%E1%84%83%E1%85%A6%E1%86%AF%E1%84%85%E1%85%B5%E1%86%BC%20(LDA).ipynb) |
| Doc classify | Naive Bayes Classifier | Bayes Rule, 라플라스 스므딩, +coding, defaultdict, Pipeline, MultinomialNB(sklearn),TfidfTransformer| [-]() | custom, fetch_20newsgroups |[ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/30%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%90%E1%85%A9%E1%86%BC%E1%84%80%E1%85%A8%E1%84%80%E1%85%B5%E1%84%87%E1%85%A1%E1%86%AB%20%E1%84%8C%E1%85%A1%E1%84%8B%E1%85%A7%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20-%20%E1%84%86%E1%85%AE%E1%86%AB%E1%84%89%E1%85%A5%E1%84%87%E1%85%AE%E1%86%AB%E1%84%85%E1%85%B2%20(NBC).ipynb) |
| Sentiment Analysis | 감성분석 | +coding, CountVectorizer, MultinomialNB, train_test_split | [ipynb](./codes/10_Sentiment_AnalysisWithMeCab.ipynb) | custom,KnuSentiLex, 네이버감성분류 |[pdf](https://github.com/insightcampus/sesac-nlp/blob/main/31%20%EA%B0%95%EC%9D%98%20-%20%ED%86%B5%EA%B3%84%EA%B8%B0%EB%B0%98%20%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC%20-%20%EA%B0%90%EC%84%B1%EB%B6%84%EC%84%9D.pdf), [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/31%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%90%E1%85%A9%E1%86%BC%E1%84%80%E1%85%A8%E1%84%80%E1%85%B5%E1%84%87%E1%85%A1%E1%86%AB%20%E1%84%8C%E1%85%A1%E1%84%8B%E1%85%A7%E1%86%AB%E1%84%8B%E1%85%A5%E1%84%8E%E1%85%A5%E1%84%85%E1%85%B5%20-%20%E1%84%80%E1%85%A1%E1%86%B7%E1%84%89%E1%85%A5%E1%86%BC%E1%84%87%E1%85%AE%E1%86%AB%E1%84%89%E1%85%A5%E1%86%A8.ipynb) |
| Word2Vec | CBOW, N-gram | Word2Vec(gensim), cos_similarity | [ipynb](./codes/cos_similarity.ipynb) | word_embedding_culture,  |[pdf 1](https://github.com/insightcampus/sesac-nlp/blob/main/32%20%EA%B0%95%EC%9D%98%20-%20%EC%9E%84%EB%B2%A0%EB%94%A9%20(Embedding)%20-%20Word2Vec.pdf), [pdf 2](https://github.com/insightcampus/sesac-nlp/blob/main/33%20%EA%B0%95%EC%9D%98%20-%20%EC%9E%84%EB%B2%A0%EB%94%A9%20(Embedding)%20-%20Word2Vec%20%EC%A7%81%EC%A0%91%EA%B5%AC%ED%98%84.pdf), [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/32%20%EC%8B%A4%EC%8A%B5%20-%20%EC%9E%84%EB%B2%A0%EB%94%A9%20(Embedding)%20-%20Word2Vec.ipynb) |
| Glove | Glove | Glove(gensim) | [-]() | word_embedding_it.csv, word_embedding_culture.csv |[pdf](https://github.com/insightcampus/sesac-nlp/blob/main/34%20%EA%B0%95%EC%9D%98%20-%20%EC%9E%84%EB%B2%A0%EB%94%A9%20(Embedding)%20-%20GloVe.pdf), [ipynb](https://github.com/insightcampus/sesac-nlp/blob/main/ipynb/34%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8%20-%20%E1%84%8B%E1%85%B5%E1%86%B7%E1%84%87%E1%85%A6%E1%84%83%E1%85%B5%E1%86%BC%20(Embedding)%20-%20GloVe%20%E1%84%89%E1%85%B5%E1%86%AF%E1%84%89%E1%85%B3%E1%86%B8.ipynb) |
| FastText | FastText | 주요 항목 | [-]() | word_embedding_it.csv, word_embedding_culture.csv  |[pdf](), [ipynb]() |
| RNN | |kolnpy, tensorflow, LSTM, Bidirectional()| [ipynb](./codes/NaverSentimentAnalysis_LSTM.ipynb), [ipynb loadmodel](./codes/NaverSentimentAnalysis_loadmodel_LSTM.ipynb), [imdb GRU](./codes/imdb_embedding.ipynb),... |Naver 영화 댓글 감성분석, IMDB |[pdf](), [ipynb]() |
| CNN | text CNN | tensorflow | [-]() | 데이터 |[ipynb](https://colab.research.google.com/github/dipanjanS/nlp_workshop_odsc19/blob/master/Module05%20-%20NLP%20Applications/Project07B%20-%20Text%20Classification%20Deep%20Learning%20CNN%20Models.ipynb) |
| ELMo |  | tensorflow |  | -||
| seq2seq | Seq2Seq|Encoder, Decoder, Teacher Forcing, Tensorflow| [ipynb](./codes/seq2seq.ipynb), [ipynb](./codes/seq2seq_preprocess.ipynb)  | -|[pdf](), [ipynb]()|
| Transformer | Transformer | 주요 항목 | [-]() | [AI hub](https://aihub.or.kr/sample_data_board) |[pdf](), [ipynb](), [한국어-영어 모델 만들기](https://velog.io/@nawnoes/Transformer%EB%A1%9C-%ED%95%9C%EA%B5%AD%EC%96%B4-%EC%98%81%EC%96%B4-%EB%B2%88%EC%97%AD-%EB%AA%A8%EB%8D%B8-%EB%A7%8C%EB%93%A4%EA%B8%B0) |
| tokenizer | ? | nltk, tensorflow, tokenizer | [ipynb](./codes/NLTK.ipynb) | -|:--: |
