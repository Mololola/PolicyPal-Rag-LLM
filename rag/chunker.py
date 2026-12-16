import re
from dataclasses import dataclass

import tiktoken

from rag.config import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS

_ENCODING = tiktoken.get_encoding("cl100k_base")
# Each word keeps its leading whitespace, matching how cl100k_base splits text,
# so per-word token counts add up to the token count of the joined text.
_WORD = re.compile(r"\s*\S+")


@dataclass
class TextChunk:
    page: int
    chunk_index: int
    content: str
    token_count: int


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def split_text(text: str, max_tokens: int = CHUNK_TOKENS, overlap_tokens: int = CHUNK_OVERLAP_TOKENS) -> list[str]:
    """Split on word boundaries into pieces of at most max_tokens, each repeating ~overlap_tokens of the previous one."""
    words = _WORD.findall(text)
    sizes = [count_tokens(word) for word in words]
    chunks = []
    start = 0
    while start < len(words):
        end, total = start, 0
        while end < len(words) and total + sizes[end] <= max_tokens:
            total += sizes[end]
            end += 1
        end = max(end, start + 1)  # a single word longer than max_tokens still has to go somewhere
        chunks.append("".join(words[start:end]).strip())
        if end == len(words):
            break
        next_start, overlap = end, 0
        while next_start > start + 1 and overlap + sizes[next_start - 1] <= overlap_tokens:
            next_start -= 1
            overlap += sizes[next_start]
        start = next_start
    return chunks


def chunk_pages(pages: list[tuple[int, str]]) -> list[TextChunk]:
    chunks = []
    for page, text in pages:
        for content in split_text(text):
            chunks.append(TextChunk(page, len(chunks), content, count_tokens(content)))
    return chunks
