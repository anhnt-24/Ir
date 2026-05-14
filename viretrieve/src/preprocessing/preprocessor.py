import re
import unicodedata
from typing import List, Optional

from .tokenizer import VietnameseTokenizer
from .stopwords import is_stopword


class Preprocessor:
    """
    Vietnamese text preprocessor for IR system.

    Pipeline:
    1. Unicode normalization
    2. Lowercase
    3. Tokenization (word segmentation)
    4. Stopword removal
    5. Apply filters
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_stopwords: bool = True,
        min_token_length: int = 1,
        use_underthesea: bool = True,
    ):
        self.lowercase = lowercase
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length
        self.tokenizer = VietnameseTokenizer(use_underthesea=use_underthesea)

    def normalize_unicode(self, text: str) -> str:
        """
        Normalize Unicode using NFD (decomposed) form.
        This helps with consistent character matching for Vietnamese.
        """
        # NFD decomposes characters (e.g., 'ấ' -> 'a' + combining circumflex)
        return unicodedata.normalize('NFD', text)

    def clean_text(self, text: str) -> str:
        """
        Basic text cleaning: remove extra whitespace, special chars.
        """
        if not text:
            return ""
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', '', text)
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        # Remove phone numbers (Vietnamese format)
        text = re.sub(r'0\d{9,10}', '', text)
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def preprocess(self, text: str) -> List[str]:
        """
        Full preprocessing pipeline.

        Args:
            text: Input text

        Returns:
            List of processed tokens
        """
        if not text:
            return []

        # Step 1: Clean text
        text = self.clean_text(text)

        # Step 2: Normalize unicode
        text = self.normalize_unicode(text)

        # Step 3: Tokenize
        tokens = self.tokenizer.tokenize(text)

        # Step 4: Remove stopwords
        if self.remove_stopwords:
            tokens = [t for t in tokens if not is_stopword(t)]

        # Step 5: Filter by length
        if self.min_token_length > 1:
            tokens = [t for t in tokens if len(t) >= self.min_token_length]

        return tokens

    def preprocess_batch(self, texts: List[str]) -> List[List[str]]:
        """Preprocess a batch of texts."""
        return [self.preprocess(text) for text in texts]
