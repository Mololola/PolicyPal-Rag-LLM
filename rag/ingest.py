"""Load, chunk, embed and store every PDF in a folder: python -m rag.ingest data/raw"""

import csv
import hashlib
import sys
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from rag.chunker import chunk_pages
from rag.db import Chunk, Document, engine
from rag.embedder import embed_documents
from rag.loader import load_pdf

SOURCES_CSV = Path("data/sources.csv")


def load_sources() -> dict[str, dict[str, str]]:
    with SOURCES_CSV.open(newline="") as f:
        return {row["file_name"]: row for row in csv.DictReader(f)}


def ingest(folder: Path) -> None:
    sources = load_sources()
    pdfs = sorted(folder.glob("*.pdf"))
    missing = [p.name for p in pdfs if p.name not in sources]
    if missing:
        sys.exit(f"Add these files to {SOURCES_CSV} first: {', '.join(missing)}")

    documents = chunks = skipped = 0
    with Session(engine) as session:
        known_hashes = set(session.scalars(select(Document.sha256)))
        for pdf in pdfs:
            sha256 = hashlib.sha256(pdf.read_bytes()).hexdigest()
            if sha256 in known_hashes:
                skipped += 1
                continue

            text_chunks = chunk_pages(load_pdf(pdf))
            vectors = embed_documents([c.content for c in text_chunks])

            # Same name with new content means the file was updated: replace the old version.
            session.execute(delete(Document).where(Document.file_name == pdf.name))
            source = sources[pdf.name]
            session.add(
                Document(
                    file_name=pdf.name,
                    course=source["course"],
                    lecture=source["lecture"],
                    title=source["title"],
                    sha256=sha256,
                    chunks=[
                        Chunk(page=c.page, chunk_index=c.chunk_index, content=c.content,
                              token_count=c.token_count, embedding=v)
                        for c, v in zip(text_chunks, vectors)
                    ],
                )
            )
            session.commit()  # one file per transaction, so a failure never leaves half a document
            documents += 1
            chunks += len(text_chunks)
            print(f"  {pdf.name}: {len(text_chunks)} chunks")

    print(f"documents={documents} chunks={chunks} skipped={skipped}")


if __name__ == "__main__":
    ingest(Path(sys.argv[1]))
