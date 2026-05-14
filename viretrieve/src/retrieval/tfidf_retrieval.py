"""
TF-IDF Retrieval (M2)
Vector space model with TF-IDF weighting and cosine similarity.
"""

from typing import List, Dict, Tuple
import math

from .base import BaseRetrieval, RetrievedDocument


class TfidfRetrieval(BaseRetrieval):
    """
    TF-IDF based retrieval using cosine similarity.

    Uses sublinear TF (1 + log(tf)) and IDF weighting.
    """

    def __init__(self):
        super().__init__("TF-IDF + Cosine")
        self.doc_vectors: List[Dict[str, float]] = []
        self.query_vector: Dict[str, float] = {}
        self.doc_norms: List[float] = []
        self.idf: Dict[str, float] = {}
        self.doc_count = 0

    def index(self, documents: List[dict], tokenized_docs: List[List[str]]) -> None:
        """
        Build TF-IDF vectors for all documents.

        Args:
            documents: List of doc dicts
            tokenized_docs: Pre-tokenized documents
        """
        self.documents = documents
        self.doc_count = len(documents)

        # Count document frequencies
        df: Dict[str, int] = {}
        for tokens in tokenized_docs:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        # Compute IDF for each term
        for term, doc_freq in df.items():
            self.idf[term] = math.log((self.doc_count + 1) / (doc_freq + 1)) + 1

        # Build document vectors
        self.doc_vectors = []
        self.doc_norms = []

        for tokens in tokenized_docs:
            # Count term frequencies
            tf: Dict[str, int] = {}
            for term in tokens:
                tf[term] = tf.get(term, 0) + 1

            # Compute TF-IDF vector (sublinear TF scaling)
            vector: Dict[str, float] = {}
            for term, count in tf.items():
                if term in self.idf:
                    # Sublinear TF: 1 + log(tf)
                    tf_score = 1 + math.log(count) if count > 0 else 0
                    vector[term] = tf_score * self.idf[term]

            self.doc_vectors.append(vector)

            # Compute document norm for cosine similarity
            norm = math.sqrt(sum(v * v for v in vector.values()))
            self.doc_norms.append(norm)

        self._indexed = True

    def search(self, query: str, tokenized_query: List[str], top_k: int = 10) -> List[RetrievedDocument]:
        """
        Search using cosine similarity between query and document vectors.

        Args:
            query: Original query string
            tokenized_query: Pre-tokenized query
            top_k: Number of results

        Returns:
            List of RetrievedDocument sorted by score
        """
        if not self._indexed:
            raise RuntimeError("Index not built. Call index() first.")

        # Build query vector
        query_tf: Dict[str, int] = {}
        for term in tokenized_query:
            query_tf[term] = query_tf.get(term, 0) + 1

        query_vector: Dict[str, float] = {}
        for term, count in query_tf.items():
            if term in self.idf:
                tf_score = 1 + math.log(count) if count > 0 else 0
                query_vector[term] = tf_score * self.idf[term]

        # Compute query norm
        query_norm = math.sqrt(sum(v * v for v in query_vector.values()))

        # Compute cosine similarity with all documents
        scores: List[Tuple[int, float]] = []
        for doc_idx, doc_vector in enumerate(self.doc_vectors):
            if query_norm == 0 or self.doc_norms[doc_idx] == 0:
                scores.append((doc_idx, 0.0))
                continue

            # Dot product
            dot_product = sum(
                query_vector.get(term, 0) * doc_vector.get(term, 0)
                for term in set(query_vector) & set(doc_vector)
            )

            cosine = dot_product / (query_norm * self.doc_norms[doc_idx])
            scores.append((doc_idx, cosine))

        # Sort by score descending
        scores.sort(key=lambda x: (-x[1], self.documents[x[0]]['id']))

        # Build results
        results = []
        for rank, (doc_idx, score) in enumerate(scores[:top_k]):
            doc = self.documents[doc_idx]
            explanation = {
                'method': self.name,
                'matched_terms': [t for t in tokenized_query if t in self.doc_vectors[doc_idx]],
                'tfidf_scores': {t: self.doc_vectors[doc_idx].get(t, 0) for t in tokenized_query if t in self.doc_vectors[doc_idx]}
            }
            results.append(RetrievedDocument(
                doc_id=doc['id'],
                title=doc.get('title', ''),
                score=float(score),
                explanation=explanation,
                rank=rank + 1
            ))

        return results
