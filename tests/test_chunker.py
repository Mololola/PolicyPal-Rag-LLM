from rag.chunker import chunk_pages, count_tokens, split_text

# "word" and " word" are one token each in cl100k_base, so 1,200 words = 1,200 tokens.
TEXT_1200_TOKENS = " ".join(["word"] * 1200)


def test_fixture_is_1200_tokens():
    assert count_tokens(TEXT_1200_TOKENS) == 1200


def test_1200_tokens_make_three_chunks():
    assert len(split_text(TEXT_1200_TOKENS, 500, 75)) == 3


def test_consecutive_chunks_share_75_tokens():
    chunks = split_text(TEXT_1200_TOKENS, 500, 75)
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.split()[-75:] == current.split()[:75]


def test_no_chunk_exceeds_500_tokens():
    assert all(count_tokens(chunk) <= 500 for chunk in split_text(TEXT_1200_TOKENS, 500, 75))


def test_never_splits_inside_a_word():
    text = " ".join(f"metastability{i}" for i in range(400))
    words = set(text.split())
    for chunk in split_text(text, 50, 10):
        assert set(chunk.split()) <= words


def test_chunks_keep_page_number_and_run_an_index_across_pages():
    chunks = chunk_pages([(3, TEXT_1200_TOKENS), (7, "Setup and hold times.")])
    assert [c.page for c in chunks] == [3, 3, 3, 7]
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]
