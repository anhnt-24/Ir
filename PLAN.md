# ViRetrieve-Core Project Plan

## Overview
Lexical-based Vietnamese information retrieval system using 6 retrieval methods (Boolean, TF-IDF, BM25, LM, DFR, PL2) with re-ranking and explainability.

---

## Phase 1: Data & Preprocessing Pipeline

### 1.1 Dataset Setup
- [ ] Acquire ViNews-20k dataset (VnExpress-based, ~20k articles)
- [ ] Define document structure: `id`, `title`, `description`, `content`, `category`, `date`
- [ ] Build `DatasetLoader` class with fallback to synthetic data generation

### 1.2 Vietnamese Text Preprocessing
- [ ] Unicode normalization (NFC → NFD, lowercase)
- [ ] Vietnamese tokenizer using `underthesea` (RMM-based word segmentation)
- [ ] Stopwords removal (Vietnamese standard stopword list)
- [ ] Build `Preprocessor` class with configurable pipeline

### 1.3 Query Set & Qrels
- [ ] Create 100 sample queries (2-5 words, covering tech/economy topics)
- [ ] Build pooling methodology for relevance judgments
- [ ] Generate `qrels.txt` format: `query_id, 0, doc_id, relevance_level`

---

## Phase 2: Retrieval Methods (M1–M6)

### 2.1 M1: Boolean Retrieval
- [ ] Implement inverted index with posting lists
- [ ] AND/OR/NOT operations using bitsets
- [ ] Baseline recall measurement

### 2.2 M2: TF-IDF + Cosine Similarity
- [ ] Build `TfidfVectorizer` with Vietnamese tokenization
- [ ] Compute document vectors, query vector
- [ ] Cosine similarity scoring and ranking

### 2.3 M3: BM25 (Okapi)
- [ ] Integrate `rank_bm25` library
- [ ] Tune `k1` (default 1.5) and `b` (default 0.75) parameters
- [ ] Cross-validation for parameter tuning

### 2.4 M4: Language Model (Jelinek-Mercer)
- [ ] Document language model + collection language model
- [ ] Linear interpolation smoothing
- [ ] Score computation: `P(query|θ_d)`

### 2.5 M5: DFR (Divergence from Randomness)
- [ ] Implement information gain scoring
- [ ] 2-poisson model approximation
- [ ] Normalize scores across collection

### 2.6 M6: PL2 (Poisson Log-Likelihood)
- [ ] Poisson distribution assumption for term frequencies
- [ ] Log-likelihood ratio scoring
- [ ] Length normalization

---

## Phase 3: Re-Ranking Module

### 3.1 Proximity Search
- [ ] Compute term proximity scores (window-based)
- [ ] Bonus for query terms appearing in same sentence
- [ ] Integrate into final score calculation

### 3.2 Document Term Saturation
- [ ] Detect over-weighted terms (>20% of text)
- [ ] Apply spam penalty
- [ ] Combine with base retrieval scores

### 3.3 Score Aggregation
- [ ] Normalize scores from M1–M6 to [0,1]
- [ ] Weighted combination or reciprocal rank fusion
- [ ] Final ranking with threshold

---

## Phase 4: Explainability Engine

### 4.1 Score Breakdown
- [ ] Per-method score decomposition
- [ ] Keyword matching visualization
- [ ] Proximity bonus explanation

### 4.2 Result Annotation
- [ ] Highlight matched terms in snippets
- [ ] Generate human-readable explanations
- [ ] Confidence scoring per result

---

## Phase 5: Evaluation Framework

### 5.1 Metrics Implementation
- [ ] MAP@10 (Mean Average Precision)
- [ ] MRR@10 (Mean Reciprocal Rank)
- [ ] NDCG@10 (Normalized DCG)

### 5.2 Cross-Validation
- [ ] 70/30 train/test split
- [ ] Parameter tuning on training set
- [ ] Final evaluation on held-out test set

### 5.3 Error Analysis
- [ ] Lexical gap detection (semantic mismatch)
- [ ] False positive/negative tracking
- [ ] Method comparison table

---

## Phase 6: Demo & Deployment

### 6.1 Jupyter Notebook (Training/Evaluation)
- [ ] End-to-end evaluation notebook
- [ ] Visualization of metrics across methods
- [ ] Error analysis dashboard

### 6.2 Streamlit Demo App
- [ ] Search input text box
- [ ] Results display with explainability breakdown
- [ ] Method selector (compare M1–M6)
- [ ] Performance metrics display

---

## Milestones

| Milestone | Target | Deliverable |
|-----------|--------|-------------|
| **M1** | Week 1 | Preprocessing pipeline + DatasetLoader; 20 sample queries |
| **M2** | Week 2 | M1–M3 implemented (Boolean, TF-IDF, BM25) |
| **M3** | Week 3 | M4–M6 implemented + Re-ranking |
| **M4** | Week 4 | Evaluation framework + 100 queries + qrels |
| **M5** | Week 5 | Explainability engine + error analysis |
| **M6** | Week 6 | Jupyter notebook + Streamlit demo |

---

## Tech Stack

```
Python 3.9+
├── underthesea        # Vietnamese tokenization
├── rank-bm25          # BM25 implementation
├── scikit-learn       # TF-IDF vectorizer
├── pytrec_eval        # TREC evaluation
├── fastapi            # API (optional)
├── streamlit          # Demo app
└── pandas/numpy       # Data processing
```

---

## File Structure

```
viretrieve/
├── data/
│   ├── raw/           # Original dataset
│   ├── processed/     # Tokenized documents
│   └── qrels.txt      # Relevance judgments
├── src/
│   ├── preprocessing/ # Tokenizer, stopwords
│   ├── retrieval/     # M1–M6 implementations
│   ├── reranking/     # Proximity, saturation
│   ├── evaluation/    # Metrics, analysis
│   └── explainability/# Score breakdown
├── notebooks/
│   └── evaluation.ipynb
├── app/
│   └── streamlit_demo.py
└── tests/
```
