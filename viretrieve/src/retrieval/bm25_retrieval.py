"""
BM25 Retrieval (M3 - Okapi)
Classical probabilistic retrieval model with term saturation and length normalization.
"""

from typing import List, Dict, Tuple
import math

from .base import BaseRetrieval, RetrievedDocument


class BM25Retrieval(BaseRetrieval):
    """
    BM25 (Okapi) retrieval model.

    Parameters:
        k1: Term frequency saturation parameter (default 1.5)
        b: Document length normalization parameter (default 0.75)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        super().__init__(f"BM25 (k1={k1}, b={b})")
        self.k1 = k1
        self.b = b

    def index(self, documents: List[dict], tokenized_docs: List[List[str]]) -> None:
        """
        Build BM25 index.

        Args:
            documents: List of doc dicts
            tokenized_docs: Pre-tokenized documents
        """
        self.documents = documents
        self.doc_count = len(documents)

        # Compute average document length
        total_len = sum(len(tokens) for tokens in tokenized_docs)
        self.avgdl = total_len / self.doc_count if self.doc_count > 0 else 1

        # Document lengths
        self.doc_lengths = [len(tokens) for tokens in tokenized_docs]

        # Document frequencies
        self.df: Dict[str, int] = {}
        for tokens in tokenized_docs:
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1

        # Compute IDF for each term
        self.idf: Dict[str, float] = {}
        for term, df in self.df.items():
            # Standard BM25 IDF formula
            self.idf[term] = math.log((self.doc_count - df + 0.5) / (df + 0.5) + 1)

        # Term frequencies per document
        self.doc_tfs: List[Dict[str, int]] = []
        for tokens in tokenized_docs:
            tf: Dict[str, int] = {}
            for term in tokens:
                tf[term] = tf.get(term, 0) + 1
            self.doc_tfs.append(tf)

        self._indexed = True

    def score(self, doc_idx: int, tokenized_query: List[str]) -> float:
        """
        Compute BM25 score for a document.

        Args:
            doc_idx: Document index
            tokenized_query: Query terms

        Returns:
            BM25 score
        """
        score = 0.0
        doc_len = self.doc_lengths[doc_idx]
        doc_tf = self.doc_tfs[doc_idx]

        for term in tokenized_query:
            if term not in self.idf:
                continue

            tf = doc_tf.get(term, 0)
            if tf == 0:
                continue

            idf = self.idf[term]

            # BM25 scoring formula with sublinear TF
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)

            score += idf * numerator / denominator

        return score

    def search(self, query: str, tokenized_query: List[str], top_k: int = 10) -> List[RetrievedDocument]:
        """
        Search using BM25 scoring.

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
            bm25_score = self.score(doc_idx, tokenized_query)
            if bm25_score > 0:
                scores.append((doc_idx, bm25_score))

        # Sort by score descending
        scores.sort(key=lambda x: (-x[1], self.documents[x[0]]['id']))

        # Build results
        results = []
        for rank, (doc_idx, score) in enumerate(scores[:top_k]):
            doc = self.documents[doc_idx]
            explanation = {
                'method': self.name,
                'k1': self.k1,
                'b': self.b,
                'matched_terms': [t for t in tokenized_query if t in self.doc_tfs[doc_idx]],
                'term_scores': {
                    t: self._term_score(doc_idx, t)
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

    def _term_score(self, doc_idx: int, term: str) -> float:
        """Compute BM25 score contribution for a single term."""
        tf = self.doc_tfs[doc_idx].get(term, 0)
        if tf == 0 or term not in self.idf:
            return 0.0

        idf = self.idf[term]
        doc_len = self.doc_lengths[doc_idx]

        numerator = tf * (self.k1 + 1)
        denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)

        return idf * numerator / denominator
