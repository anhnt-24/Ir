"""
PL2 Retrieval (M6 - Poisson Log-Likelihood)
Poisson-based model assuming term frequencies follow Poisson distribution.
"""

from typing import List, Dict, Tuple
import math

from .base import BaseRetrieval, RetrievedDocument


class PL2Retrieval(BaseRetrieval):
    """
    PL2 (Poisson Log-Likelihood) retrieval model.

    Assumes term frequencies follow a Poisson distribution.
    Uses log-likelihood ratio test for scoring.

    Parameters:
        c: Length normalization constant (default 1.0)
    """

    def __init__(self, c: float = 1.0):
        super().__init__(f"PL2 (c={c})")
        self.c = c

    def index(self, documents: List[dict], tokenized_docs: List[List[str]]) -> None:
        """
        Build PL2 index.

        Args:
            documents: List of doc dicts
            tokenized_docs: Pre-tokenized documents
        """
        self.documents = documents
        self.doc_count = len(documents)

        # Document lengths
        self.doc_lengths = [len(tokens) for tokens in tokenized_docs]
        self.total_terms = sum(self.doc_lengths)
        self.avgdl = self.total_terms / self.doc_count if self.doc_count > 0 else 1

        # Document frequencies
        self.df: Dict[str, int] = {}
        for tokens in tokenized_docs:
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1

        # Collection term frequency
        self.collection_tf: Dict[str, int] = {}
        for tokens in tokenized_docs:
            for term in tokens:
                self.collection_tf[term] = self.collection_tf.get(term, 0) + 1

        # Term frequencies per document
        self.doc_tfs: List[Dict[str, int]] = []
        for tokens in tokenized_docs:
            tf: Dict[str, int] = {}
            for term in tokens:
                tf[term] = tf.get(term, 0) + 1
            self.doc_tfs.append(tf)

        self._indexed = True

    def _poisson_prob(self, tf: int, lambda_param: float) -> float:
        """
        Compute Poisson probability.

        P(X=tf) = e^(-λ) * λ^tf / tf!
        """
        if tf < 0:
            return 0.0
        if tf == 0:
            return math.exp(-lambda_param)
        if tf == 1:
            return lambda_param * math.exp(-lambda_param)
        if tf == 2:
            return (lambda_param ** 2 / 2) * math.exp(-lambda_param)

        # Use log to avoid overflow
        return math.exp(-lambda_param + tf * math.log(lambda_param) - self._log_factorial(tf))

    def _log_factorial(self, n: int) -> float:
        """Compute log factorial using Stirling approximation."""
        if n <= 1:
            return 0.0
        if n == 2:
            return math.log(2)
        if n == 3:
            return math.log(6)
        if n == 4:
            return math.log(24)
        # Stirling approximation for larger n
        return n * math.log(n) - n + 0.5 * math.log(2 * math.pi * n)

    def _term_score(self, tf: int, doc_len: int, df: int, n: int) -> float:
        """
        Compute PL2 score for a single term.

        Formula:
        Score = log2( (tfc / (tfc + 1)) / (cf / (N - cf)) ) * w(tfc)

        where w(tfc) is a weight function based on Poisson distribution.
        """
        if tf <= 0 or df <= 0 or df > n:
            return 0.0

        # λ = average term frequency in collection
        lambda_param = self.collection_tf.get('term', 1) / n

        # Collection frequency / document frequency ratio
        cf = df  # Document frequency = collection frequency for single term
        n_minus_cf = n - cf

        if n_minus_cf <= 0:
            n_minus_cf = 1

        # PL2 formula components
        tfc = tf / doc_len if doc_len > 0 else tf

        # Weight based on deviation from Poisson
        if lambda_param > 0:
            ratio = (tfc + 1) / (lambda_param + 1)
        else:
            ratio = tfc + 1

        # Information gain
        if ratio > 0:
            score = math.log(ratio) / math.log(2)
        else:
            score = 0.0

        # Normalize by document length
        norm = 1 / (doc_len + self.c)

        return max(0.0, score * norm * tf)

    def score(self, doc_idx: int, tokenized_query: List[str]) -> float:
        """
        Compute PL2 score for a document.

        Args:
            doc_idx: Document index
            tokenized_query: Query terms

        Returns:
            PL2 score
        """
        doc_len = self.doc_lengths[doc_idx]
        doc_tf = self.doc_tfs[doc_idx]

        total_score = 0.0
        for term in tokenized_query:
            if term not in self.df:
                continue

            tf = doc_tf.get(term, 0)
            df = self.df[term]

            term_score = self._term_score(tf, doc_len, df, self.doc_count)
            total_score += term_score

        return total_score

    def search(self, query: str, tokenized_query: List[str], top_k: int = 10) -> List[RetrievedDocument]:
        """
        Search using PL2 scoring.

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
            pl2_score = self.score(doc_idx, tokenized_query)
            if pl2_score > 0:
                scores.append((doc_idx, pl2_score))

        # Sort by score descending
        scores.sort(key=lambda x: (-x[1], self.documents[x[0]]['id']))

        # Build results
        results = []
        for rank, (doc_idx, score) in enumerate(scores[:top_k]):
            doc = self.documents[doc_idx]
            explanation = {
                'method': self.name,
                'c': self.c,
                'matched_terms': [t for t in tokenized_query if t in self.doc_tfs[doc_idx]],
                'term_scores': {
                    t: self._term_score(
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
