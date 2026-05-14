"""
Error Analysis for IR Systems.
Classifies errors into types for analysis.
"""

from typing import List, Dict, Set, Tuple
from collections import defaultdict


class ErrorAnalyzer:
    """
    Analyzes retrieval errors to identify patterns.

    Error categories:
    - Lexical Gap: Query uses synonym not in document (e.g., "heo" vs "lợn")
    - Semantic Mismatch: Query intent doesn't match document topic
    - Coverage Gap: Relevant document doesn't contain query terms
    """

    def __init__(self):
        self.errors: List[Dict] = []

    def analyze(
        self,
        query: str,
        tokenized_query: List[str],
        retrieved_docs: List[str],
        relevant_docs: Set[str],
        all_docs: Dict[str, dict]
    ) -> List[Dict]:
        """
        Analyze errors for a single query.

        Args:
            query: Original query
            tokenized_query: Tokenized query terms
            retrieved_docs: List of retrieved doc_ids (ranked)
            relevant_docs: Set of relevant doc_ids
            all_docs: Dict of all documents {doc_id: doc_dict}

        Returns:
            List of error records
        """
        errors = []

        # Find missing relevant documents
        missed_docs = relevant_docs - set(retrieved_docs[:10])

        for doc_id in missed_docs:
            if doc_id not in all_docs:
                continue

            doc = all_docs[doc_id]
            doc_text = f"{doc.get('title', '')} {doc.get('content', '')}".lower()

            # Check if document contains any query terms
            matched_terms = [t for t in tokenized_query if t in doc_text]
            unmatched_terms = [t for t in tokenized_query if t not in doc_text]

            error_type = self._classify_error(
                query, tokenized_query, doc_text, matched_terms, unmatched_terms
            )

            errors.append({
                'query': query,
                'query_terms': tokenized_query,
                'missed_doc_id': doc_id,
                'missed_doc_title': doc.get('title', '')[:100],
                'matched_terms': matched_terms,
                'unmatched_terms': unmatched_terms,
                'error_type': error_type,
                'is_lexical_gap': len(matched_terms) == 0 and len(unmatched_terms) > 0
            })

        return errors

    def _classify_error(
        self,
        query: str,
        query_terms: List[str],
        doc_text: str,
        matched_terms: List[str],
        unmatched_terms: List[str]
    ) -> str:
        """
        Classify the type of error.

        Returns:
            Error type string
        """
        if len(matched_terms) == 0 and len(unmatched_terms) > 0:
            # No query terms found in document -> likely lexical gap
            # Check if there might be synonyms or related terms
            if self._has_semantic_variants(unmatched_terms, doc_text):
                return "Semantic Mismatch"
            return "Lexical Gap (No Match)"

        elif len(matched_terms) > 0 and len(unmatched_terms) > 0:
            # Partial match -> coverage gap
            return "Coverage Gap (Partial Match)"

        elif len(matched_terms) == 0 and len(unmatched_terms) == 0:
            return "Unknown"

        else:
            return "Other"

    def _has_semantic_variants(self, terms: List[str], doc_text: str) -> bool:
        """
        Heuristic: check if document might have semantic variants.

        This is a placeholder for a proper synonym detection system.
        """
        # Common Vietnamese synonym pairs
        synonyms = {
            'heo': ['lợn', 'con heo'],
            'lợn': ['heo', 'con lợn'],
            'ga': ['gà', 'con gà'],
            'gà': ['ga', 'con gà'],
        }

        for term in terms:
            if term in synonyms:
                for variant in synonyms[term]:
                    if variant in doc_text:
                        return True

        return False

    def summarize(self, errors: List[Dict]) -> Dict[str, int]:
        """
        Summarize error types.

        Returns:
            Dict mapping error_type to count
        """
        summary = defaultdict(int)
        for error in errors:
            summary[error['error_type']] += 1

        return dict(summary)

    def lexical_gap_queries(
        self,
        errors: List[Dict]
    ) -> List[Dict]:
        """
        Filter errors that are likely lexical gaps.

        These are candidates for synonym expansion.
        """
        return [
            e for e in errors
            if e['error_type'] in ['Lexical Gap (No Match)', 'Semantic Mismatch']
        ]
