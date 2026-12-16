import math
from pathlib import Path

import psycopg
import pytest
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.orm import Session

from rag import retriever
from rag.config import DATABASE_URL, EMBEDDING_DIM

TEST_URL = make_url(DATABASE_URL).set(database="rag_test")
MIGRATION = Path(__file__).parent.parent / "rag" / "migrations" / "001_init.sql"


def axis(*weights: tuple[int, float]) -> list[float]:
    """A unit vector built from (dimension, weight) pairs, so cosine similarities are easy to work out by hand."""
    vector = [0.0] * EMBEDDING_DIM
    for dim, weight in weights:
        vector[dim] = weight
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector]


EXACT = axis((0, 1))                 # similarity 1.0 with the query axis(0)
CLOSE = axis((0, 1), (1, 1))         # similarity 0.707
UNRELATED = axis((1, 1))             # similarity 0.0


@pytest.fixture(scope="module")
def engine():
    admin_url = TEST_URL.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(admin_url, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = 'rag_test'").fetchone():
            conn.execute("CREATE DATABASE rag_test")

    engine = create_engine(TEST_URL)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS chunks, documents"))
        conn.exec_driver_sql(MIGRATION.read_text())
        conn.execute(text(
            "INSERT INTO documents (id, file_name, course, lecture, title, sha256) VALUES "
            "(1, 'l8.pdf', 'ELEC473', '8', 'Metastability', 'a'), (2, 'l9.pdf', 'ELEC473', '9', 'Loops', 'b')"
        ))
        for chunk_id, document_id, content, vector in [
            (1, 1, "exact match", EXACT),
            (2, 2, "close match", CLOSE),
            (3, 1, "unrelated", UNRELATED),
        ]:
            conn.execute(
                text("INSERT INTO chunks (id, document_id, page, chunk_index, content, token_count, embedding) "
                     "VALUES (:id, :doc, 1, 0, :content, 2, CAST(:v AS vector))"),
                {"id": chunk_id, "doc": document_id, "content": content, "v": str(vector)},
            )
    yield engine
    engine.dispose()


@pytest.fixture
def session(engine):
    with Session(engine) as session:
        yield session


def use_query_vector(monkeypatch, vector):
    monkeypatch.setattr(retriever, "embed_query", lambda question: vector)


def test_results_are_ordered_by_similarity(monkeypatch, session):
    use_query_vector(monkeypatch, axis((0, 1)))
    chunks = retriever.retrieve(session, "q")
    assert [c.id for c in chunks] == [1, 2, 3]
    assert chunks[0].similarity == pytest.approx(1.0)
    assert chunks[1].similarity == pytest.approx(1 / math.sqrt(2))


def test_top_k_limits_the_results(monkeypatch, session):
    use_query_vector(monkeypatch, axis((0, 1)))
    assert len(retriever.retrieve(session, "q", top_k=2)) == 2


def test_returns_nothing_when_best_match_is_below_cutoff(monkeypatch, session):
    use_query_vector(monkeypatch, axis((2, 1)))  # orthogonal to every stored chunk
    assert retriever.retrieve(session, "q") == []


def test_lecture_filter_keeps_only_that_lecture(monkeypatch, session):
    use_query_vector(monkeypatch, axis((0, 1)))
    chunks = retriever.retrieve(session, "q", lecture="9")
    assert [(c.id, c.lecture, c.file_name) for c in chunks] == [(2, "9", "l9.pdf")]
