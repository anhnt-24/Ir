"""
DFR Retrieval (M5 - Divergence from Randomness)
Information-based model measuring information gain from term distribution.
"""

from typing import List, Dict, Tuple
import math

from .base import BaseRetrieval, RetrievedDocument


class DFRRetrieval(BaseRetrieval):
    """
    Divergence from Randomness (DFR) retrieval model.

    Measures the "surprise" of seeing a term in a document compared to
    random distribution. Uses 2-Poisson approximation for term distribution.

    The score is: -log(N / f(t)) * (tf * log((tf+1) * (N-f(t)+1) / (f(t) * (doc_len-tf+1))) + 1)

    Parameters:
        method: The DFR method variant ('standard', 'in_exp', 'in')
    """

    def __init__(self, method: str = 'standard'):
        super().__init__(f"DFR ({method})")
        self.method = method

    def index(self, documents: List[dict], tokenized_docs: List[List[str]]) -> None:
        """
        Build DFR index.

        Args:
            documents: List of doc dicts
            tokenized_docs: Pre-tokenized documents
        """
        self.documents = documents
        self.doc_count = len(documents)

        # Document lengths
        self.doc_lengths = [len(tokens) for tokens in tokenized_docs]

        # Total collection terms
        self.total_terms = sum(self.doc_lengths)

        # Document frequencies
        self.df: Dict[str, int] = {}
        for tokens in tokenized_docs:
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1

        # Term frequencies per document
        self.doc_tfs: List[Dict[str, int]] = []
        for tokens in tokenized_docs:
            tf: Dict[str, int] = {}
            for term in tokens:
                tf[term] = tf.get(term, 0) + 1
            self.doc_tfs.append(tf)

        self._indexed = True

    def _information_gain(self, tf: int, doc_len: int, df: int, n: int) -> float:
        """
        Compute information gain for a term occurrence.

        Formula based on DFR framework:
        IG = -log(N/f(t)) * (tf * log((tf+1) * (N-f(t)+1) / (f(t) * (doc_len-tf+1))) + 1)
        """
        if tf <= 0 or df <= 0 or df > n:
            return 0.0

        # N / f(t) - inverse document frequency component
        idf = math.log(n / df + 1)

        # Poisson probability component
        lambda_param = tf / doc_len if doc_len > 0 else 0.001
        poisson_prob = math.exp(-lambda_param) * (lambda_param ** tf) / self._factorial(tf)

        # Information gain formula
        if self.method == 'standard':
            # Standard DFR formula
            numerator = tf * math.log((tf + 1) * (n - df + 1) / (df * (doc_len - tf + 1)) + 1)
            score = idf * (numerator + 1)
        elif self.method == 'in':
            # Inverse term frequency normalization
            score = idf * tf
        elif self.method == 'in_exp':
            # Inverse expected term frequency
            score = idf * (tf * math.log((tf + 1) / lambda_param + 1) + 1)
        else:
            score = idf * tf

        return max(0.0, score)

    def _factorial(self, n: int) -> float:
        """Compute factorial with caching for small n."""
        if n <= 1:
            return 1.0
        if n == 2:
            return 2.0
        if n == 3:
            return 6.0
        if n == 4:
            return 24.0
        if n == 5:
            return 120.0
        # Approximate for larger values using Stirling
        return math.sqrt(2 * math.pi * n) * (n / math.e) ** n

    def score(self, doc_idx: int, tokenized_query: List[str]) -> float:
        """
        Compute DFR score for a document.

        Args:
            doc_idx: Document index
            tokenized_query: Query terms

        Returns:
            DFR score
        """
        doc_len = self.doc_lengths[doc_idx]
        doc_tf = self.doc_tfs[doc_idx]

        total_score = 0.0
        for term in tokenized_query:
            if term not in self.df:
                continue

            tf = doc_tf.get(term, 0)
            df = self.df[term]

            term_score = self._information_gain(tf, doc_len, df, self.doc_count)
            total_score += term_score

        return total_score

    def search(self, query: str, tokenized_query: List[str], top_k: int = 10) -> List[RetrievedDocument]:
        """
        Search using DFR scoring.

        Args:
            query: Original query
            tokenized_query: Pre-tokenized query
            top_k: Number of results

        Returns:
            List of RetrievedDocument sorted by score
        """
        if not self._indexed:
            raise RuntimeError("Index not built. Call index() first.")

        if not tokenized_query:
            return []

        # Score all documents
        scores: List[Tuple[int, float]] = []
        for doc_idx in range(self.doc_count):
            dfr_score = self.score(doc_idx, tokenized_query)
            if dfr_score > 0:
                scores.append((doc_idx, dfr_score))

        # Sort by score descending
        scores.sort(key=lambda x: (-x[1], self.documents[x[0]]['id']))

        # Build results
        results = []
        for rank, (doc_idx, score) in enumerate(scores[:top_k]):
            doc = self.documents[doc_idx]
            explanation = {
                'method': self.name,
                'method_variant': self.method,
                'matched_terms': [t for t in tokenized_query if t in self.doc_tfs[doc_idx]],
                'term_scores': {
                    t: self._information_gain(
                        self.doc_tfs[doc_idx].get(t, 0),
                        self.doc_lengths[doc_idx],
                        self.df.get(t, 1),
                        self.doc_count
                    )
                    for t in tokenized_query
                    if t in self.doc_tfs[doc_idx]
                }
            }
            results.append(RetrievedDocument(
                doc_id=doc['id'],
                title=doc.get('title', ''),
                score=float(score),
                explanation=explanation,
                rank=rank + 1
            ))

        return results
