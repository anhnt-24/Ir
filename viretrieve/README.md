# ViRetrieve-Core

**Vietnamese Information Retrieval System** - A lexical-based search engine using Bag-of-Words, BM25, and classical IR models without neural networks.

## Features

- **6 Retrieval Methods**: Boolean, TF-IDF, BM25, Language Model, DFR, PL2
- **Auto-download Real Data**: Scrapes Vietnamese news from VnExpress or downloads from public datasets
- **Vietnamese Preprocessing**: Unicode normalization, word segmentation via underthesea
- **Proximity Re-ranking**: Bonus for query terms appearing close together
- **Term Saturation Detection**: Penalizes keyword stuffing
- **Full Explainability**: Per-result score breakdowns in Vietnamese

## Installation

```bash
pip install underthesea numpy pandas streamlit requests
```

## Quick Start

### Python API

```python
from src.preprocessing.dataset import DatasetLoader
from src.preprocessing.preprocessor import Preprocessor
from src.retrieval import BM25Retrieval
from src.explainability import Explainer

# Load data (auto-downloads/scrapes real Vietnamese news)
loader = DatasetLoader()
documents = loader.load(use_scraper=True, target_docs=5000)

# Preprocess
preprocessor = Preprocessor()
doc_dicts = [doc.to_dict() for doc in documents]
tokenized_docs = [preprocessor.preprocess(doc.get_text()) for doc in documents]

# Index and search
retriever = BM25Retrieval()
retriever.index(doc_dicts, tokenized_docs)

# Search
query = "trí tuệ nhân tạo"
tokenized = preprocessor.preprocess(query)
results = retriever.search(query, tokenized, top_k=10)

# Explain results
explainer = Explainer()
breakdowns = explainer.explain_results(results, query, tokenized)
for bd in breakdowns:
    print(f"{bd.title}: {bd.human_explanation}")
```

### CLI

```bash
# Search
python main.py --mode search --query "giá vàng hôm nay" --method BM25

# Evaluation
python main.py --mode eval --n-docs 5000 --n-queries 20
```

### Streamlit Demo

```bash
streamlit run app/streamlit_demo.py
```

## Notebooks

Each retrieval method has its own notebook:

| Notebook | Description |
|----------|-------------|
| `01_boolean_retrieval.ipynb` | M1: Boolean AND retrieval |
| `02_tfidf_retrieval.ipynb` | M2: TF-IDF + Cosine |
| `03_bm25_retrieval.ipynb` | M3: BM25 Okapi |
| `04_lm_retrieval.ipynb` | M4: Language Model (Jelinek-Mercer) |
| `05_dfr_retrieval.ipynb` | M5: DFR (Divergence from Randomness) |
| `06_pl2_retrieval.ipynb` | M6: PL2 (Poisson Log-Likelihood) |
| `07_reranking_proximity.ipynb` | Proximity re-ranking |
| `08_summary_comparison.ipynb` | All methods comparison |

## Retrieval Methods

| Method | Description | Expected MAP@10 |
|--------|-------------|----------------|
| **Boolean** | Set intersection (AND) of query terms | ~0.15 |
| **TF-IDF** | Vector space model with cosine similarity | ~0.32 |
| **BM25** | Okapi probabilistic model with term saturation | ~0.38 |
| **LM** | Jelinek-Mercer language model smoothing | ~0.36 |
| **DFR** | Divergence from randomness (information gain) | ~0.35 |
| **PL2** | Poisson log-likelihood scoring | ~0.35 |
| **BM25 + Proximity** | BM25 with proximity re-ranking | ~0.44 |

## Data Auto-Download

The system automatically tries to fetch real Vietnamese news data:

1. **Download** from public GitHub datasets
2. **Scrape** from VnExpress categories (cong-nghe, kinh-doanh, the-thao, etc.)
3. **Fallback** to synthetic data if both fail

To force specific behavior:

```python
# Only use real data (no scraping)
documents = loader.load(use_scraper=False, target_docs=20000)

# Only use synthetic data
loader = DatasetLoader(data_path='/dev/null')  # Will generate synthetic
documents = loader._generate_synthetic(20000)
```

## Project Structure

```
viretrieve/
├── src/
│   ├── preprocessing/       # Text preprocessing pipeline
│   │   ├── tokenizer.py      # Vietnamese tokenization
│   │   ├── stopwords.py     # Stopword list
│   │   ├── preprocessor.py  # Unicode normalization, tokenization
│   │   └── dataset.py       # Data loading + scraping + sample queries
│   ├── retrieval/           # Retrieval models
│   │   ├── base.py          # BaseRetrieval abstract class
│   │   ├── boolean_retrieval.py
│   │   ├── tfidf_retrieval.py
│   │   ├── bm25_retrieval.py
│   │   ├── lm_retrieval.py
│   │   ├── dfr_retrieval.py
│   │   ├── pl2_retrieval.py
│   │   └── ensemble.py      # Reciprocal Rank Fusion
│   ├── reranking/           # Re-ranking strategies
│   │   └── reranker.py      # Proximity + Saturation
│   ├── evaluation/          # Metrics & analysis
│   │   ├── metrics.py       # MAP, MRR, NDCG
│   │   └── error_analysis.py
│   └── explainability/       # Result explanations
│       └── explainer.py
├── app/
│   └── streamlit_demo.py    # Web demo
├── notebooks/
│   ├── 01_boolean_retrieval.ipynb
│   ├── 02_tfidf_retrieval.ipynb
│   ├── 03_bm25_retrieval.ipynb
│   ├── 04_lm_retrieval.ipynb
│   ├── 05_dfr_retrieval.ipynb
│   ├── 06_pl2_retrieval.ipynb
│   ├── 07_reranking_proximity.ipynb
│   └── 08_summary_comparison.ipynb
└── main.py                  # CLI entry point
```

## Evaluation Metrics

- **MAP@10** - Mean Average Precision at 10
- **MRR@10** - Mean Reciprocal Rank at 10
- **NDCG@10** - Normalized Discounted Cumulative Gain at 10

## Requirements

- Python 3.9+
- underthesea (Vietnamese tokenization)
- numpy, pandas
- requests (for auto-download)
- streamlit (for demo)
