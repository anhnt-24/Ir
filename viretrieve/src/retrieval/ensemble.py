"""
Ensemble Retrieval
Combines multiple retrieval methods using Reciprocal Rank Fusion.
"""

from typing import List, Dict, Tuple
import math

from .base import BaseRetrieval, RetrievedDocument


class EnsembleRetrieval(BaseRetrieval):
    """
    Ensemble retrieval using Reciprocal Rank Fusion (RRF).

    Combines results from multiple retrieval methods by fusing their rankings.
    RRF score = Σ 1 / (k + rank_i) where k is a constant (default 60).

    This provides a robust ranking that compensates for weaknesses
    of individual retrieval methods.
    """

    def __init__(self, methods: List[BaseRetrieval] = None, k: int = 60):
        super().__init__(f"Ensemble (RRF, k={k})")
        self.methods = methods or []
        self.k = k
        self.documents = []
        self._indexed = False

    def add_method(self, method: BaseRetrieval) -> None:
        """Add a retrieval method to the ensemble."""
        self.methods.append(method)

    def index(self, documents: List[dict], tokenized_docs: List[List[str]]) -> None:
        """
        Index documents for all methods in ensemble.

        Args:
            documents: List of doc dicts
            tokenized_docs: Pre-tokenized documents
        """
        self.documents = documents

        for method in self.methods:
            method.index(documents, tokenized_docs)

        self._indexed = True

    def search(self, query: str, tokenized_query: List[str], top_k: int = 10) -> List[RetrievedDocument]:
        """
        Search using ensemble of methods with RRF.

        Args:
            query: Original query
            tokenized_query: Pre-tokenized query
            top_k: Number of results

        Returns:
            List of RetrievedDocument sorted by fused score
        """
        if not self._indexed:
            raise RuntimeError("Index not built. Call index() first.")

        if not self.methods:
            return []

        # Collect results from all methods
        all_results: Dict[str, Dict] = {}

        for method in self.methods:
            results = method.search(query, tokenized_query, top_k=100)

            for result in results:
                if result.doc_id not in all_results:
                    all_results[result.doc_id] = {
                        'title': result.title,
                        'method_scores': {},
                        'method_ranks': {},
                        'doc': result.doc_id
                    }

                all_results[result.doc_id]['method_scores'][method.name] = result.score
                all_results[result.doc_id]['method_ranks'][method.name] = result.rank

        # Compute RRF scores
        fused_scores: List[Tuple[str, float]] = []
        for doc_id, info in all_results.items():
            rrf_score = 0.0
            for method in self.methods:
                rank = info['method_ranks'].get(method.name, 100)
                rrf_score += 1.0 / (self.k + rank)
            fused_scores.append((doc_id, rrf_score))

        # Sort by RRF score descending
        fused_scores.sort(key=lambda x: (-x[1], x[0]))

        # Build final results
        results = []
        for rank, (doc_id, score) in enumerate(fused_scores[:top_k]):
            info = all_results[doc_id]
            explanation = {
                'method': self.name,
                'method_scores': info['method_scores'],
                'method_ranks': info['method_ranks'],
                'fused_score': score
            }
            results.append(RetrievedDocument(
                doc_id=doc_id,
                title=info['title'],
                score=score,
                explanation=explanation,
                rank=rank + 1
            ))

        return results

    @property
    def method_names(self) -> List[str]:
        """Get names of all methods in ensemble."""
        return [m.name for m in self.methods]
