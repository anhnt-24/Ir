"""
Re-Ranking Module
Applies proximity-based scoring and term saturation penalties.
"""

from typing import List, Dict, Tuple
import re

from ..retrieval.base import RetrievedDocument


class Reranker:
    """
    Base reranker that applies score adjustments to retrieved documents.

    Subclasses implement specific reranking strategies.
    """

    def __init__(self, name: str):
        self.name = name

    def rerank(
        self,
        results: List[RetrievedDocument],
        query: str,
        tokenized_query: List[str],
        original_scores: List[float]
    ) -> List[RetrievedDocument]:
        """
        Rerank documents with score adjustments.

        Args:
            results: Retrieved documents
            query: Original query
            tokenized_query: Tokenized query terms
            original_scores: Base retrieval scores

        Returns:
            Reranked documents with adjusted scores and explanations
        """
        raise NotImplementedError


class ProximityReranker(Reranker):
    """
    Proximity-based reranking.

    Awards bonus points when query terms appear close together in documents.
    Terms appearing in the same sentence get higher bonus than terms
    that are farther apart.
    """

    def __init__(self, window_size: int = 3, sentence_bonus: float = 2.0):
        """
        Args:
            window_size: Maximum distance between terms for bonus
            sentence_bonus: Multiplier for terms in same sentence
        """
        super().__init__(f"Proximity (window={window_size})")
        self.window_size = window_size
        self.sentence_bonus = sentence_bonus

    def rerank(
        self,
        results: List[RetrievedDocument],
        query: str,
        tokenized_query: List[str],
        original_scores: List[float]
    ) -> List[RetrievedDocument]:
        """
        Apply proximity bonus to document scores.

        Terms appearing within `window_size` positions get bonus points.
        Terms in the same sentence get additional bonus.
        """
        if not results:
            return results

        # Build sentence boundaries from query
        sentences = self._split_sentences(query.lower())
        sentence_positions = self._get_term_sentence_positions(tokenized_query, sentences)

        reranked = []
        for result, orig_score in zip(results, original_scores):
            # Calculate proximity score
            proximity_score = self._compute_proximity(
                tokenized_query,
                sentence_positions
            )

            # Combined score with proximity bonus
            final_score = orig_score + proximity_score

            # Update explanation
            explanation = result.explanation or {}
            explanation['rerank_method'] = self.name
            explanation['proximity_score'] = proximity_score
            explanation['window_size'] = self.window_size
            explanation['proximity_breakdown'] = self._explain_proximity(
                tokenized_query,
                sentence_positions
            )

            reranked.append(RetrievedDocument(
                doc_id=result.doc_id,
                title=result.title,
                score=final_score,
                explanation=explanation,
                rank=result.rank
            ))

        # Re-sort by new scores
        reranked.sort(key=lambda x: (-x.score, x.doc_id))

        # Update ranks
        for i, r in enumerate(reranked):
            r.rank = i + 1

        return reranked

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _get_term_sentence_positions(
        self,
        terms: List[str],
        sentences: List[str]
    ) -> Dict[str, int]:
        """Map each term to its sentence index."""
        positions = {}
        for i, sent in enumerate(sentences):
            for term in terms:
                if term in sent:
                    positions[term] = i
                    break
        return positions

    def _compute_proximity(
        self,
        terms: List[str],
        sentence_positions: Dict[str, int]
    ) -> float:
        """
        Compute proximity score based on term distances.

        Score formula:
        - Same sentence: +2.0 per term pair
        - Within window: +1.0 per term pair
        - Outside window: 0
        """
        if len(terms) <= 1:
            return 0.0

        score = 0.0
        term_positions = list(range(len(terms)))

        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                # Check sentence proximity
                sent_i = sentence_positions.get(terms[i], -1)
                sent_j = sentence_positions.get(terms[j], -1)

                if sent_i == sent_j and sent_i >= 0:
                    # Same sentence bonus
                    score += self.sentence_bonus
                else:
                    # Check window proximity
                    dist = abs(term_positions[i] - term_positions[j])
                    if dist <= self.window_size:
                        score += 1.0 / dist

        return score

    def _explain_proximity(
        self,
        terms: List[str],
        sentence_positions: Dict[str, int]
    ) -> str:
        """Generate human-readable proximity explanation."""
        if len(terms) <= 1:
            return "Single term query"

        explanations = []
        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                sent_i = sentence_positions.get(terms[i], -1)
                sent_j = sentence_positions.get(terms[j], -1)

                if sent_i == sent_j and sent_i >= 0:
                    explanations.append(
                        f"'{terms[i]}' and '{terms[j]}' in same sentence (+{self.sentence_bonus})"
                    )

        return "; ".join(explanations) if explanations else "No close term pairs found"


class SaturationReranker(Reranker):
    """
    Document Term Saturation reranker.

    Penalizes documents where a term appears too frequently
    (> saturation_threshold of document length), as this may indicate
    keyword stuffing/spam.
    """

    def __init__(self, saturation_threshold: float = 0.2, penalty_factor: float = 0.5):
        """
        Args:
            saturation_threshold: Max allowed term frequency ratio (default 20%)
            penalty_factor: Score multiplier for saturated terms
        """
        super().__init__(f"Saturation (thresh={saturation_threshold})")
        self.saturation_threshold = saturation_threshold
        self.penalty_factor = penalty_factor

    def rerank(
        self,
        results: List[RetrievedDocument],
        query: str,
        tokenized_query: List[str],
        original_scores: List[float]
    ) -> List[RetrievedDocument]:
        """
        Apply saturation penalty to document scores.

        Documents with over-used terms get penalized.
        """
        if not results:
            return results

        reranked = []
        for result, orig_score in zip(results, original_scores):
            # Calculate saturation penalty
            penalty = self._compute_saturation_penalty(
                tokenized_query,
                result.explanation
            )

            # Apply penalty
            final_score = orig_score * penalty

            # Update explanation
            explanation = result.explanation or {}
            explanation['rerank_method'] = self.name
            explanation['saturation_penalty'] = penalty
            explanation['saturated_terms'] = self._get_saturated_terms(
                tokenized_query,
                result.explanation
            )

            reranked.append(RetrievedDocument(
                doc_id=result.doc_id,
                title=result.title,
                score=final_score,
                explanation=explanation,
                rank=result.rank
            ))

        # Re-sort by new scores
        reranked.sort(key=lambda x: (-x.score, x.doc_id))

        # Update ranks
        for i, r in enumerate(reranked):
            r.rank = i + 1

        return reranked

    def _compute_saturation_penalty(
        self,
        terms: List[str],
        explanation: Dict
    ) -> float:
        """
        Compute saturation penalty.

        Returns multiplier between 0 and 1.
        """
        if not explanation or 'term_scores' not in explanation:
            return 1.0

        # This is a simplified version - in practice you'd need
        # document length info from the retrieval system
        penalty = 1.0

        for term, score in explanation.get('term_scores', {}).items():
            # If a term dominates the score, apply penalty
            if len(explanation.get('term_scores', {})) > 0:
                term_ratio = score / (sum(explanation['term_scores'].values()) + 0.001)
                if term_ratio > self.saturation_threshold:
                    penalty *= self.penalty_factor

        return max(0.1, penalty)

    def _get_saturated_terms(
        self,
        terms: List[str],
        explanation: Dict
    ) -> List[str]:
        """Identify terms that are over-represented."""
        saturated = []
        if not explanation or 'term_scores' not in explanation:
            return saturated

        total = sum(explanation['term_scores'].values())
        if total == 0:
            return saturated

        for term in terms:
            if term in explanation['term_scores']:
                ratio = explanation['term_scores'][term] / total
                if ratio > self.saturation_threshold:
                    saturated.append(term)

        return saturated


class CombinedReranker(Reranker):
    """
    Combines multiple rerankers.
    """

    def __init__(self, rerankers: List[Reranker] = None):
        super().__init__("Combined")
        self.rerankers = rerankers or []

    def add(self, reranker: Reranker) -> None:
        """Add a reranker to the chain."""
        self.rerankers.append(reranker)

    def rerank(
        self,
        results: List[RetrievedDocument],
        query: str,
        tokenized_query: List[str],
        original_scores: List[float]
    ) -> List[RetrievedDocument]:
        """Apply all rerankers in sequence."""
        current_results = results
        current_scores = original_scores

        for reranker in self.rerankers:
            current_results = reranker.rerank(
                current_results,
                query,
                tokenized_query,
                current_scores
            )
            current_scores = [r.score for r in current_results]

        return current_results
