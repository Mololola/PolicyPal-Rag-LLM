import re

from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from rag.config import MIN_SIMILARITY, TOP_K
from rag.embedder import embed_query


class RetrievedChunk(BaseModel):
    id: int
    content: str
    page: int
    file_name: str
    course: str
    lecture: str
    title: str
    similarity: float


_SEARCH = """
SELECT c.id, c.content, c.page, d.file_name, d.course, d.lecture, d.title,
       1 - (c.embedding <=> CAST(:q AS vector)) AS similarity
FROM chunks c JOIN documents d ON d.id = c.document_id
{where}
ORDER BY c.embedding <=> CAST(:q AS vector)
LIMIT :k
"""


def known_lectures(session: Session) -> list[str]:
    """Lecture labels in the index, in natural order: 1, 2, 2a, 3-4, 5, ..., 12."""
    lectures = session.scalars(text("SELECT DISTINCT lecture FROM documents")).all()
    return sorted(lectures, key=lambda label: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", label)])


def retrieve(session: Session, question: str, lecture: str | None = None, top_k: int = TOP_K) -> list[RetrievedChunk]:
    """Top-k chunks for the question, or [] when even the best match is below MIN_SIMILARITY (out of scope)."""
    params = {"q": str(embed_query(question)), "k": top_k}
    where = ""
    if lecture is not None:
        where = "WHERE d.lecture = :lecture"
        params["lecture"] = lecture
        # The HNSW index returns its nearest candidates before the WHERE runs; a small lecture could have
        # none among them. Iterative scan keeps searching until enough rows pass the filter.
        session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))

    rows = session.execute(text(_SEARCH.format(where=where)), params).mappings().all()
    chunks = [RetrievedChunk(**row) for row in rows]
    if not chunks or chunks[0].similarity < MIN_SIMILARITY:
        return []
    return chunks
