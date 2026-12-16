import sys
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

MIN_PAGE_CHARS = 50
REPEATED_LINE_SHARE = 0.6


def load_pdf(path: str | Path) -> list[tuple[int, str]]:
    """Return (page_number, text) for each page with real content, page numbers starting at 1."""
    reader = PdfReader(path)
    pages = [(number, page.extract_text() or "") for number, page in enumerate(reader.pages, start=1)]

    # A line on most pages is a header or footer, not content.
    pages_with_line = Counter(
        line for _, text in pages for line in {raw.strip() for raw in text.splitlines()} if line
    )
    repeated = {line for line, count in pages_with_line.items() if count > REPEATED_LINE_SHARE * len(pages)}

    result = []
    for number, text in pages:
        kept = "\n".join(line.strip() for line in text.splitlines() if line.strip() and line.strip() not in repeated)
        if len(kept) >= MIN_PAGE_CHARS:
            result.append((number, kept))
    return result


if __name__ == "__main__":
    pages = load_pdf(sys.argv[1])
    print(f"pages with content: {len(pages)} of {len(PdfReader(sys.argv[1]).pages)}")
    print(f"--- page {pages[0][0]} ---")
    print(pages[0][1][:300])
