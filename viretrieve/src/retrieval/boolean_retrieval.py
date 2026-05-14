"""
Boolean Retrieval (M1)
Uses set operations (AND) to find documents containing all query terms.
Serves as baseline for recall measurement.
"""

from typing import List, Dict, Set, Tuple
import math

from .base import BaseRetrieval, RetrievedDocument


class BooleanRetrieval(BaseRetrieval):
    """
    Boolean retrieval using inverted index with bitset operations.

    Only returns documents that contain ALL query terms (AND semantics).
    Score is based on number of matching terms.
    """

    def __init__(self):
        super().__init__("Boolean (AND)")

    def index(self, documents: List[dict], tokenized_docs: List[List[str]]) -> None:
        """
        Build inverted index mapping each term to set of document IDs.

        Args:
            documents: List of doc dicts with 'id', 'title', 'content'
            tokenized_docs: List of token lists for each document
        """
        self.documents = documents
        self.doc_ids = [doc['id'] for doc in documents]

        # Build inverted index: term -> set of doc indices
        self.inverted_index: Dict[str, Set[int]] = {}
        self.doc_term_counts: List[Dict[str, int]] = []

        for doc_idx, tokens in enumerate(tokenized_docs):
            term_counts: Dict[str, int] = {}
            for term in tokens:
                term_counts[term] = term_counts.get(term, 0) + 1

            self.doc_term_counts.append(term_counts)

            # Add to inverted index
            unique_terms = set(term_counts.keys())
            for term in unique_terms:
                if term not in self.inverted_index:
                    self.inverted_index[term] = set()
                self.inverted_index[term].add(doc_idx)

        self._indexed = True

    def search(self, query: str, tokenized_query: List[str], top_k: int = 10) -> List[RetrievedDocument]:
        """
        Find documents containing ALL query terms.

        Args:
            query: Original query string (unused)
            tokenized_query: Pre-tokenized query terms
            top_k: Maximum number of results

        Returns:
            List of RetrievedDocument sorted by score
        """
        if not self._indexed:
            raise RuntimeError("Index not built. Call index() first.")

        if not tokenized_query:
            return []

        # Find intersection of posting lists (AND operation)
        matching_docs: Set[int] = None

        for term in tokenized_query:
            if term in self.inverted_index:
                posting = self.inverted_index[term]
                if matching_docs is None:
                    matching_docs = posting.copy()
                else:
                    matching_docs &= posting
            else:
                # Term not in any document -> no results
                return []

        if matching_docs is None or len(matching_docs) == 0:
            return []

        # Score based on sum of term frequencies in document
        results: List[Tuple[int, float]] = []
        for doc_idx in matching_docs:
            score = 0.0
            for term in tokenized_query:
                score += self.doc_term_counts[doc_idx].get(term, 0)
            results.append((doc_idx, score))

        # Sort by score descending, then by doc_id for stability
        results.sort(key=lambda x: (-x[1], self.doc_ids[x[0]]))

        # Build RetrievedDocument objects
        retrieved = []
        for rank, (doc_idx, score) in enumerate(results[:top_k]):
            doc = self.documents[doc_idx]
            explanation = {
                'method': self.name,
                'matched_terms': [t for t in tokenized_query if t in self.doc_term_counts[doc_idx]],
                'term_scores': {t: self.doc_term_counts[doc_idx].get(t, 0) for t in tokenized_query}
            }
            retrieved.append(RetrievedDocument(
                doc_id=doc['id'],
                title=doc.get('title', ''),
                score=float(score),
                explanation=explanation,
                rank=rank + 1
            ))

        return retrieved
