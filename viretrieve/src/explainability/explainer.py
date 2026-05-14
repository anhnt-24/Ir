"""
Explainability Engine.
Generates human-readable explanations for retrieval results.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass

from ..retrieval.base import RetrievedDocument


@dataclass
class ScoreBreakdown:
    """Detailed breakdown of a document's score."""
    doc_id: str
    title: str
    final_score: float
    method_scores: Dict[str, float]
    matched_terms: List[str]
    term_details: Dict[str, Dict]
    proximity_bonus: float = 0.0
    saturation_penalty: float = 1.0
    human_explanation: str = ""


class Explainer:
    """
    Generates explainable search results with detailed score breakdowns.

    For each result, provides:
    - Per-method scores
    - Term matching details
    - Proximity bonus breakdown
    - Human-readable explanation
    """

    def __init__(self):
        self.breakdowns: List[ScoreBreakdown] = []

    def explain_results(
        self,
        results: List[RetrievedDocument],
        query: str,
        tokenized_query: List[str],
        show_method_scores: bool = True
    ) -> List[ScoreBreakdown]:
        """
        Generate explanations for a list of retrieved documents.

        Args:
            results: Retrieved documents
            query: Original query
            tokenized_query: Tokenized query terms
            show_method_scores: Include per-method score breakdown

        Returns:
            List of ScoreBreakdown objects
        """
        self.breakdowns = []

        for result in results:
            breakdown = self._explain_single(
                result, query, tokenized_query, show_method_scores
            )
            self.breakdowns.append(breakdown)

        return self.breakdowns

    def _explain_single(
        self,
        result: RetrievedDocument,
        query: str,
        tokenized_query: List[str],
        show_method_scores: bool
    ) -> ScoreBreakdown:
        """Generate explanation for a single document."""
        explanation = result.explanation or {}

        # Extract method scores
        method_scores = explanation.get('method_scores', {})
        if not method_scores and 'method' in explanation:
            method_scores = {explanation['method']: result.score}

        # Extract term details
        term_details = self._extract_term_details(explanation, tokenized_query)

        # Proximity bonus
        proximity_bonus = explanation.get('proximity_score', 0.0)

        # Saturation penalty
        saturation_penalty = explanation.get('saturation_penalty', 1.0)

        # Generate human explanation
        human_explanation = self._generate_explanation(
            query, tokenized_query, term_details,
            method_scores, proximity_bonus, result.rank
        )

        return ScoreBreakdown(
            doc_id=result.doc_id,
            title=result.title,
            final_score=result.score,
            method_scores=method_scores,
            matched_terms=[t for t in tokenized_query if t in term_details],
            term_details=term_details,
            proximity_bonus=proximity_bonus,
            saturation_penalty=saturation_penalty,
            human_explanation=human_explanation
        )

    def _extract_term_details(
        self,
        explanation: Dict,
        tokenized_query: List[str]
    ) -> Dict[str, Dict]:
        """Extract detailed information about each matched term."""
        term_details = {}

        # Get term scores from various possible locations
        term_scores = explanation.get('term_scores', {})
        tfidf_scores = explanation.get('tfidf_scores', {})
        bm25_scores = explanation.get('term_scores', {})  # BM25 uses same key

        for term in tokenized_query:
            details = {
                'matched': term in term_scores or term in tfidf_scores or term in bm25_scores,
                'score': 0.0,
                'method': 'unknown'
            }

            if term in term_scores:
                details['score'] = term_scores[term]
                details['method'] = explanation.get('method', 'Unknown')
            elif term in tfidf_scores:
                details['score'] = tfidf_scores[term]
                details['method'] = 'TF-IDF'

            term_details[term] = details

        return term_details

    def _generate_explanation(
        self,
        query: str,
        tokenized_query: List[str],
        term_details: Dict[str, Dict],
        method_scores: Dict[str, float],
        proximity_bonus: float,
        rank: int
    ) -> str:
        """Generate a human-readable explanation for the result."""
        matched_count = sum(1 for t in term_details.values() if t['matched'])
        total_terms = len(tokenized_query)

        # Base explanation
        parts = []

        if matched_count == total_terms:
            parts.append(
                f"Tài liệu này phù hợp vì chứa tất cả {total_terms}/{total_terms} từ khóa."
            )
        elif matched_count > 0:
            parts.append(
                f"Tài liệu này phù hợp vì chứa {matched_count}/{total_terms} từ khóa: "
                f"{', '.join([t for t, d in term_details.items() if d['matched']])}."
            )
        else:
            parts.append(
                f"Tài liệu này được trả về dựa trên điểm số tổng hợp."
            )

        # Add top method info
        if method_scores:
            top_method = max(method_scores.items(), key=lambda x: x[1])
            parts.append(f"Điểm số chính đến từ {top_method[0]} ({top_method[1]:.2f} điểm).")

        # Add proximity info
        if proximity_bonus > 0:
            parts.append(
                f"Các từ khóa xuất hiện gần nhau trong văn bản (+{proximity_bonus:.1f} điểm cộng thêm)."
            )

        # Add rank context
        if rank == 1:
            parts.append("Đây là kết quả có điểm số cao nhất.")
        elif rank <= 3:
            parts.append(f"Đây là kết quả thứ {rank} với điểm số cao.")

        return " ".join(parts)

    def format_breakdown(self, breakdown: ScoreBreakdown) -> str:
        """
        Format a score breakdown as a readable string.

        Useful for debugging and display.
        """
        lines = [
            f"--- Kết quả #{breakdown.term_details.get('rank', 1)} ---",
            f"ID: {breakdown.doc_id}",
            f"Tiêu đề: {breakdown.title}",
            f"Điểm cuối cùng: {breakdown.final_score:.4f}",
            "",
            "Chi tiết điểm số:",
        ]

        if breakdown.method_scores:
            for method, score in breakdown.method_scores.items():
                lines.append(f"  - {method}: {score:.4f}")

        lines.extend([
            "",
            "Chi tiết từ khóa:",
        ])

        for term, details in breakdown.term_details.items():
            status = "✓" if details['matched'] else "✗"
            lines.append(
                f"  {status} '{term}': {details['score']:.4f} "
                f"(từ {details['method']})"
            )

        if breakdown.proximity_bonus > 0:
            lines.append(f"\nĐiểm cộng thêm (Proximity): +{breakdown.proximity_bonus:.2f}")

        if breakdown.saturation_penalty < 1.0:
            lines.append(f"Điểm phạt (Saturation): x{breakdown.saturation_penalty:.2f}")

        lines.extend([
            "",
            "Giải thích:",
            breakdown.human_explanation
        ])

        return "\n".join(lines)

    def get_explainable_results(
        self,
        results: List[RetrievedDocument],
        query: str,
        tokenized_query: List[str]
    ) -> List[Dict]:
        """
        Get results formatted for display with explainability.

        Returns a list of dicts suitable for Streamlit display.
        """
        breakdowns = self.explain_results(results, query, tokenized_query)

        return [
            {
                'rank': b.term_details.get('rank', i + 1),
                'doc_id': b.doc_id,
                'title': b.title,
                'score': b.final_score,
                'matched_terms': b.matched_terms,
                'matched_count': len(b.matched_terms),
                'total_terms': len(tokenized_query),
                'top_method': max(b.method_scores.items(), key=lambda x: x[1])[0] if b.method_scores else 'N/A',
                'proximity_bonus': b.proximity_bonus,
                'explanation': b.human_explanation,
                'full_breakdown': self.format_breakdown(b)
            }
            for i, b in enumerate(breakdowns)
        ]
