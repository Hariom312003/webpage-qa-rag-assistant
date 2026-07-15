from app.services.chunking import chunk_text, select_context_for_summary


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_short_text_is_a_single_chunk():
    text = "This is a short paragraph that fits in one chunk easily."
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_long_text_splits_into_multiple_chunks_with_overlap():
    paragraphs = [f"Paragraph number {i}. " * 10 for i in range(10)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    # Every chunk should respect the size budget reasonably closely
    # (a little slack is fine since we prefer paragraph boundaries).
    assert all(len(c) <= 300 + 50 for c in chunks)
    # Consecutive chunks should share some overlapping text.
    for first, second in zip(chunks, chunks[1:]):
        tail = first[-50:]
        assert any(word in second for word in tail.split()[:3])


def test_paragraph_boundaries_are_preferred_over_mid_sentence_cuts():
    text = "Sentence one is here.\n\nSentence two is here.\n\nSentence three is here."
    chunks = chunk_text(text, chunk_size=30, overlap=5)
    # No chunk should end mid-word if a paragraph boundary was available.
    for chunk in chunks:
        assert chunk.strip().endswith((".", "here"))


def test_overlap_must_be_smaller_than_chunk_size():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("some text here", chunk_size=10, overlap=10)


def test_oversized_paragraph_without_blank_lines_still_splits():
    # One giant paragraph, no blank lines at all.
    text = " ".join(f"Sentence {i}." for i in range(100))
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 110 for c in chunks)


def test_select_context_for_summary_returns_everything_under_budget():
    chunks = ["short chunk one", "short chunk two", "short chunk three"]
    result = select_context_for_summary(chunks, max_chars=1000)
    assert result == "\n\n".join(chunks)


def test_select_context_for_summary_samples_across_full_document_when_over_budget():
    chunks = [f"chunk-{i} " * 20 for i in range(50)]
    result = select_context_for_summary(chunks, max_chars=500)
    assert len(result) <= 500
    # The very first and very last chunk should both be represented —
    # naive truncation would only ever keep the beginning.
    assert "chunk-0 " in result
    assert "chunk-49 " in result


def test_select_context_for_summary_empty_input():
    assert select_context_for_summary([], max_chars=500) == ""
