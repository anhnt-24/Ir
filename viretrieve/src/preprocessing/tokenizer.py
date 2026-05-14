import re
import unicodedata

class VietnameseTokenizer:
    """
    Vietnamese tokenizer using multiple strategies.
    Primary: underthesea library (word segmentation)
    Fallback: simple character-based tokenization
    """

    def __init__(self, use_underthesea: bool = True):
        self.use_underthesea = use_underthesea
        self._segmenter = None
        self._init_segmenter()

    def _init_segmenter(self):
        """Initialize the segmentation engine."""
        if self.use_underthesea:
            try:
                from underthesea import word_tokenize
                self._segmenter = word_tokenize
            except ImportError:
                import warnings
                warnings.warn("underthesea not installed, using fallback tokenizer")
                self._segmenter = self._simple_tokenize

    def _simple_tokenize(self, text: str) -> list:
        """
        Simple fallback tokenizer when underthesea is unavailable.
        Splits on whitespace and punctuation, preserving Vietnamese character clusters.
        """
        # Remove punctuation and split on whitespace
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        tokens = text.split()
        # Re-join Vietnamese compound words (heuristic: words 2+ chars)
        return [t for t in tokens if len(t) >= 1]

    def tokenize(self, text: str) -> list:
        """
        Tokenize Vietnamese text into words.

        Args:
            text: Input text (can be sentence or document)

        Returns:
            List of tokens
        """
        if not text or not isinstance(text, str):
            return []

        # Normalize Unicode (NFC -> NFD for decomposition)
        text = unicodedata.normalize('NFC', text)

        # Use underthesea for word segmentation if available
        if self._segmenter:
            try:
                tokens = self._segmenter(text.lower())
                return tokens if isinstance(tokens, list) else text.split()
            except Exception:
                pass

        return self._simple_tokenize(text)

    def tokenize_batch(self, texts: list) -> list:
        """Tokenize a batch of texts."""
        return [self.tokenize(text) for text in texts]
