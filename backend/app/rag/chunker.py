"""Split text into ~500-character chunks with 50 characters of overlap.

Chunks end at a word boundary when possible, so words are not cut in half. The overlap
keeps a sentence that straddles two chunks findable from either side.
"""

import re

_WHITESPACE_RE = re.compile(r"\s+")


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer to cut at the last space, unless that would make the chunk tiny.
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        next_start = end - overlap
        # Start the next chunk at a word boundary too.
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return chunks
