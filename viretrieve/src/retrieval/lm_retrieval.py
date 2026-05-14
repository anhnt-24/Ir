"""
Language Model Retrieval (M4 - Jelinek-Mercer)
Probabilistic model based on document language model with collection smoothing.
"""

from typing import List, Dict, Tuple
import math

from .base import BaseRetrieval, RetrievedDocument


class LanguageModelRetrieval(BaseRetrieval):
    """
    Language Model retrieval using Jelinek-Mercer smoothing.

    Estimates P(query|document) using linear interpolation between
    document language model and collection language model.

    Parameters:
        lambda_: Smoothing parameter (0 < lambda < 1)
                 Higher values give more weight to document-specific terms
    """

    def __init__(self, lambda_: float = 0.6):
        super().__init__(f"LM (JM, λ={lambda_})")
        self.lambda_ = lambda_

    def index(self, documents: List[dict], tokenized_docs: List[List[str]]) -> None:
        """
        Build language model index.

        Args:
            documents: List of doc dicts
            tokenized_docs: Pre-tokenized documents
        """
        self.documents = documents
        self.doc_count = len(documents)

        # Count total terms in collection
        collection_tf: Dict[str, int] = {}
        total_terms = 0

        # Document term frequencies and lengths
        self.doc_tfs: List[Dict[str, int]] = []
        self.doc_lengths: List[int] = []

        for tokens in tokenized_docs:
            tf: Dict[str, int] = {}
            for term in tokens:
                tf[term] = tf.get(term, 0) + 1
                collection_tf[term] = collection_tf.get(term, 0) + 1
                total_terms += 1

            self.doc_tfs.append(tf)
            self.doc_lengths.append(len(tokens))

        self.total_terms = total_terms
        self.collection_tf = collection_tf

        # Collection language model P(term|collection)
        self.collection_prob: Dict[str, float] = {}
        for term, count in collection_tf.items():
            self.collection_prob[term] = count / total_terms

        self._indexed = True

    def score(self, doc_idx: int, tokenized_query: List[str]) -> float:
        """
        Compute log-likelihood score for document.

        Args:
            doc_idx: Document index
            tokenized_query: Query terms

        Returns:
            Log probability score
        """
        doc_len = self.doc_lengths[doc_idx]
        doc_tf = self.doc_tfs[doc_idx]

        score = 0.0
        for term in tokenized_query:
            # Document probability with add-k smoothing
            doc_count = doc_tf.get(term, 0)
            doc_prob = (doc_count + 0.0001) / doc_len  # Small smoothing

            # Collection probability
            coll_prob = self.collection_prob.get(term, 0.0001 / self.total_terms)

            # Jelinek-Mercer smoothing
            p_term = self.lambda_ * doc_prob + (1 - self.lambda_) * coll_prob

            if p_term > 0:
                score += math.log(p_term)

        return score

    def search(self, query: str, tokenized_query: List[str], top_k: int = 10) -> List[RetrievedDocument]:
        """
        Search using language model scoring.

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
            lm_score = self.score(doc_idx, tokenized_query)
            scores.append((doc_idx, lm_score))

        # Sort by score descending (higher log prob = better)
        scores.sort(key=lambda x: (-x[1], self.documents[x[0]]['id']))

        # Build results
        results = []
        for rank, (doc_idx, score) in enumerate(scores[:top_k]):
            doc = self.documents[doc_idx]
            explanation = {
                'method': self.name,
                'lambda': self.lambda_,
                'matched_terms': [t for t in tokenized_query if t in self.doc_tfs[doc_idx]],
                'term_log_probs': {
                    t: self._term_log_prob(doc_idx, t)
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

    def _term_log_prob(self, doc_idx: int, term: str) -> float:
        """Compute log probability for a single term."""
        doc_len = self.doc_lengths[doc_idx]
        doc_tf = self.doc_tfs[doc_idx]

        doc_count = doc_tf.get(term, 0)
        doc_prob = (doc_count + 0.0001) / doc_len
        coll_prob = self.collection_prob.get(term, 0.0001 / self.total_terms)

        p_term = self.lambda_ * doc_prob + (1 - self.lambda_) * coll_prob

        return math.log(p_term) if p_term > 0 else -float('inf')
