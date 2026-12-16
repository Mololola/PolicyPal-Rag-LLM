import time

import ollama

from rag.config import EMBEDDING_DIM, EMBEDDING_MODEL, OLLAMA_URL

BATCH_SIZE = 100
MAX_TRIES = 5

_client = ollama.Client(host=OLLAMA_URL)

# nomic-embed-text is trained with these task prefixes; leaving them out lowers retrieval quality.
_DOCUMENT_PREFIX = "search_document: "
_QUERY_PREFIX = "search_query: "


def _embed_batch(texts: list[str]) -> list[list[float]]:
    for attempt in range(MAX_TRIES):
        try:
            vectors = _client.embed(model=EMBEDDING_MODEL, input=texts).embeddings
            break
        except ollama.ResponseError as error:
            retryable = error.status_code == 429 or error.status_code >= 500
            if not retryable or attempt == MAX_TRIES - 1:
                raise
            time.sleep(2**attempt)  # 1 s, 2 s, 4 s, 8 s
    if any(len(v) != EMBEDDING_DIM for v in vectors):
        raise ValueError(f"{EMBEDDING_MODEL} returned vectors that are not {EMBEDDING_DIM}-dimensional")
    return [list(v) for v in vectors]


def embed_documents(texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        vectors += _embed_batch([_DOCUMENT_PREFIX + t for t in texts[i : i + BATCH_SIZE]])
    return vectors


def embed_query(text: str) -> list[float]:
    return _embed_batch([_QUERY_PREFIX + text])[0]
