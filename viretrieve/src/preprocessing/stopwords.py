VIETNAMESE_STOPWORDS = {
    # Determiners
    'một', 'một', 'những', 'các', 'cả', 'mọi', 'tất', 'mỗi', 'này', 'kia', 'ấy', 'đó', 'đây',
    # Conjunctions
    'và', 'hay', 'nhưng', 'mà', 'hoặc', 'nên', 'vì', 'với', 'để', 'thì', 'khi', 'nếu', 'thì',
    # Prepositions
    'của', 'cho', 'tới', 'đến', 'từ', 'trên', 'dưới', 'trong', 'ngoài', 'giữa', 'sau', 'trước',
    # Pronouns
    'tôi', 'bạn', 'anh', 'chị', 'ông', 'bà', 'nó', 'họ', 'chúng tôi', 'chúng ta', 'ta', 'mình',
    # Verbs (common)
    'là', 'có', 'được', 'đang', 'sẽ', 'đã', 'từng', 'cần', 'phải', 'muốn', 'có thể', 'nên',
    # Auxiliary words
    'đã', 'đang', 'sẽ', 'vẫn', 'còn', 'chỉ', 'rất', 'quá', 'khá', 'hơi', 'lắm',
    # Articles
    'một', 'các', 'những',
    # Time words
    'nay', 'hôm nay', 'hôm qua', 'ngày mai', 'tuần này', 'tháng này', 'năm nay', 'lúc', 'giờ',
    # Numbers (as words)
    'một', 'hai', 'ba', 'bốn', 'năm', 'sáu', 'bảy', 'tám', 'chín', 'mười',
    # Common fillers
    'vậy', 'thế', 'rồi', 'xong', 'đi', 'ào', 'ạ', 'nha', 'nhé', 'vâng', 'dạ', 'ừ',
    # Question words
    'gì', 'ai', 'đâu', 'nào', 'sao', 'bao', 'nhiêu', 'mấy', 'khi nào', 'ở đâu',
    # Negation
    'không', 'chẳng', 'chưa', 'đâu', 'méo', 'bum', 'khỏi',
}

def is_stopword(token: str) -> bool:
    """Check if token is a stopword."""
    return token.lower() in VIETNAMESE_STOPWORDS
