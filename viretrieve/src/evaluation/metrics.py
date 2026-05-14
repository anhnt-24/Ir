"""
Evaluation Framework for IR systems.
Implements MAP, MRR, and NDCG metrics.
"""

from typing import List, Dict, Tuple, Set
import math


class MAPMetric:
    """
    Mean Average Precision.

    MAP = Σ(1/Q) * Σ(1/m) * Σ(P(k) * rel(k))

    where:
    - Q is the number of queries
    - m is the number of relevant documents for that query
    - P(k) is precision at cutoff k
    - rel(k) is 1 if document at k is relevant, 0 otherwise
    """

    def __init__(self, k: int = 10):
        self.k = k

    def compute(
        self,
        results: Dict[str, List[str]],  # query_id -> [doc_id, ...] (ranked)
        qrels: Dict[str, Set[str]]  # query_id -> {relevant_doc_ids}
    ) -> float:
        """
        Compute MAP.

        Args:
            results: Dict mapping query_id to list of retrieved doc_ids (ranked)
            qrels: Dict mapping query_id to set of relevant doc_ids

        Returns:
            MAP score
        """
        aps = []
        for query_id, retrieved_docs in results.items():
            relevant = qrels.get(query_id, set())
            if not relevant:
                continue

            ap = self._average_precision(retrieved_docs[:self.k], relevant)
            aps.append(ap)

        return sum(aps) / len(aps) if aps else 0.0

    def _average_precision(
        self,
        retrieved: List[str],
        relevant: Set[str]
    ) -> float:
        """Compute average precision for a single query."""
        if not relevant:
            return 0.0

        num_relevant = 0
        sum_precisions = 0.0

        for i, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant:
                num_relevant += 1
                precision_at_i = num_relevant / i
                sum_precisions += precision_at_i

        return sum_precisions / len(relevant) if relevant else 0.0


class MRRMetric:
    """
    Mean Reciprocal Rank.

    MRR = (1/Q) * Σ(1/rr_i)

    where rr_i is the rank of the first relevant document for query i.
    """

    def __init__(self, k: int = 10):
        self.k = k

    def compute(
        self,
        results: Dict[str, List[str]],
        qrels: Dict[str, Set[str]]
    ) -> float:
        """
        Compute MRR.

        Args:
            results: Dict mapping query_id to list of retrieved doc_ids (ranked)
            qrels: Dict mapping query_id to set of relevant doc_ids

        Returns:
            MRR score
        """
        reciprocal_ranks = []

        for query_id, retrieved_docs in results.items():
            relevant = qrels.get(query_id, set())
            if not relevant:
                continue

            # Find rank of first relevant document (1-indexed)
            rr = 0.0
            for i, doc_id in enumerate(retrieved_docs[:self.k], 1):
                if doc_id in relevant:
                    rr = 1.0 / i
                    break

            reciprocal_ranks.append(rr)

        return sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0


class NDCGMetric:
    """
    Normalized Discounted Cumulative Gain.

    NDCG@k = DCG@k / IDCG@k

    DCG@k = Σ(1/log2(i+1)) * rel_i  for i=1 to k

    where rel_i is the relevance grade of document at position i.
    """

    def __init__(self, k: int = 10):
        self.k = k

    def compute(
        self,
        results: Dict[str, List[str]],
        qrels: Dict[str, Dict[str, int]]  # query_id -> {doc_id: relevance_grade}
    ) -> float:
        """
        Compute NDCG.

        Args:
            results: Dict mapping query_id to list of retrieved doc_ids (ranked)
            qrels: Dict mapping query_id to dict of {doc_id: relevance_grade}

        Returns:
            NDCG score
        """
        ndcgs = []

        for query_id, retrieved_docs in results.items():
            relevance = qrels.get(query_id, {})
            if not relevance:
                continue

            dcg = self._dcg(retrieved_docs[:self.k], relevance)
            idcg = self._idcg(list(relevance.keys()), relevance)

            if idcg > 0:
                ndcg = dcg / idcg
                ndcgs.append(ndcg)

        return sum(ndcgs) / len(ndcgs) if ndcgs else 0.0

    def _dcg(
        self,
        retrieved: List[str],
        relevance: Dict[str, int]
    ) -> float:
        """Compute DCG for a single query."""
        dcg = 0.0
        for i, doc_id in enumerate(retrieved, 1):
            rel = relevance.get(doc_id, 0)
            # Standard DCG formula
            dcg += rel / math.log2(i + 1)
        return dcg

    def _idcg(
        self,
        relevant_docs: List[str],
        relevance: Dict[str, int]
    ) -> float:
        """Compute ideal DCG (all relevant docs in ideal order)."""
        # Sort relevant docs by relevance descending
        sorted_relevant = sorted(relevant_docs, key=lambda d: relevance[d], reverse=True)
        return self._dcg(sorted_relevant[:self.k], relevance)


class Evaluator:
    """
    Main evaluation class that computes all metrics.
    """

    def __init__(self, k: int = 10):
        self.k = k
        self.map_metric = MAPMetric(k=k)
        self.mrr_metric = MRRMetric(k=k)
        self.ndcg_metric = NDCGMetric(k=k)

    def evaluate(
        self,
        results: Dict[str, List[str]],
        qrels: Dict[str, Set[str]],
        graded_qrels: Dict[str, Dict[str, int]] = None
    ) -> Dict[str, float]:
        """
        Compute all metrics.

        Args:
            results: Dict mapping query_id to list of retrieved doc_ids
            qrels: Dict mapping query_id to set of relevant doc_ids (binary)
            graded_qrels: Dict mapping query_id to {doc_id: grade} (graded)

        Returns:
            Dict with 'map', 'mrr', 'ndcg' scores
        """
        metrics = {
            'map': self.map_metric.compute(results, qrels),
            'mrr': self.mrr_metric.compute(results, qrels),
        }

        if graded_qrels:
            metrics['ndcg'] = self.ndcg_metric.compute(results, graded_qrels)
        else:
            # Convert binary qrels to graded format for NDCG
            graded = {
                qid: {doc: 1 for doc in docs}
                for qid, docs in qrels.items()
            }
            metrics['ndcg'] = self.ndcg_metric.compute(results, graded)

        return metrics

    def evaluate_per_query(
        self,
        results: Dict[str, List[str]],
        qrels: Dict[str, Set[str]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute metrics for each query individually.

        Returns:
            Dict mapping query_id to dict of metrics
        """
        per_query = {}

        for query_id, retrieved_docs in results.items():
            relevant = qrels.get(query_id, set())

            ap = self.map_metric._average_precision(retrieved_docs[:self.k], relevant)

            # MRR for single query
            rr = 0.0
            for i, doc_id in enumerate(retrieved_docs[:self.k], 1):
                if doc_id in relevant:
                    rr = 1.0 / i
                    break

            per_query[query_id] = {
                'ap': ap,
                'rr': rr,
                'num_relevant_retrieved': len(set(retrieved_docs[:self.k]) & relevant),
                'num_relevant_total': len(relevant)
            }

        return per_query
