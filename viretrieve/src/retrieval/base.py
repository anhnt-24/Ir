from dataclasses import dataclass
from typing import List, Optional
from abc import ABC, abstractmethod


@dataclass
class RetrievedDocument:
    """Represents a retrieved document with score and explanation."""
    doc_id: str
    title: str
    score: float
    explanation: Optional[dict] = None
    rank: int = 0


class BaseRetrieval(ABC):
    """
    Abstract base class for all retrieval methods.

    All implementations must provide:
    - index(): Build the inverted index from documents
    - search(): Retrieve documents for a query
    """

    def __init__(self, name: str):
        self.name = name
        self._indexed = False

    @abstractmethod
    def index(self, documents: List[dict], tokenized_docs: List[List[str]]) -> None:
        """
        Build the index from documents.

        Args:
            documents: List of document dicts with 'id', 'title', 'content' keys
            tokenized_docs: Pre-tokenized documents (list of token lists)
        """
        pass

    @abstractmethod
    def search(self, query: str, tokenized_query: List[str], top_k: int = 10) -> List[RetrievedDocument]:
        """
        Search for documents matching the query.

        Args:
            query: Original query string
            tokenized_query: Pre-tokenized query
            top_k: Number of results to return

        Returns:
            List of RetrievedDocument objects sorted by score (descending)
        """
        pass

    @property
    def is_indexed(self) -> bool:
        return self._indexed
