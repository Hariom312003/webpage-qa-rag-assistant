"""
Chunking strategy.

Why character-based, not token-based: this project has no tokenizer
dependency anywhere else in the stack (the embedding model and Gemini
each use their own, different tokenizers — there's no single "true"
token count to chunk against without adding a third tokenizer purely
for chunk sizing). Character length is a close enough proxy for chunk
size at this scale, and keeps the dependency footprint smaller. If you
later need token-exact chunking (e.g. to hug a strict context limit),
swap this module only — nothing else needs to change.

Strategy: split on paragraph boundaries first, then greedily pack
paragraphs into chunks up to `chunk_size` characters. This keeps
sentences intact far more often than a naive fixed-width slice, which
matters a lot for embedding quality (a chunk cut mid-sentence embeds
worse than a clean paragraph). Overlap is added between consecutive
chunks so an answer whose evidence straddles a chunk boundary is still
retrievable from at least one chunk.
"""

from __future__ import annotations

import re

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]
    return paragraphs or ([text.strip()] if text.strip() else [])


def _split_oversized_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """A single paragraph longer than chunk_size (e.g. a wall of text
    with no blank lines) is split on sentence boundaries instead, so we
    never silently produce one giant chunk."""
    sentences = _SENTENCE_SPLIT.split(paragraph)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) > chunk_size and current:
            pieces.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current)
    # A single sentence longer than chunk_size (rare, e.g. a minified
    # blob with no punctuation) is hard-sliced as a last resort.
    final: list[str] = []
    for piece in pieces:
        if len(piece) <= chunk_size:
            final.append(piece)
        else:
            final.extend(
                piece[i : i + chunk_size] for i in range(0, len(piece), chunk_size)
            )
    return final


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split `text` into overlapping chunks of at most `chunk_size`
    characters, preferring paragraph boundaries."""
    text = text.strip()
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    units: list[str] = []
    for paragraph in _split_paragraphs(text):
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
        else:
            units.extend(_split_oversized_paragraph(paragraph, chunk_size))

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            # Seed the next chunk with a trailing slice of the previous
            # one so context isn't lost at the boundary.
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{unit}".strip() if tail else unit
        else:
            current = unit
    if current:
        chunks.append(current)
    return chunks


def select_context_for_summary(chunks: list[str], max_chars: int) -> str:
    """Build the context block used for summarization.

    Gemini's context window is large enough to fit almost any single
    webpage whole, so we deliberately don't need map-reduce
    summarization here — but sending hundreds of thousands of tokens for
    a webpage summary would be wasteful (latency + free-tier quota), so
    we cap the budget. If the page fits under the cap, use it verbatim.
    If not, sample chunks evenly across the whole document (beginning,
    middle, end) rather than truncating from the top — naive truncation
    would bias the summary toward the introduction and miss the
    conclusion of a long article.
    """
    if not chunks:
        return ""
    full = "\n\n".join(chunks)
    if len(full) <= max_chars:
        return full

    avg_len = max(1, len(full) // len(chunks))
    target_count = max(1, min(len(chunks), max_chars // avg_len))
    if target_count >= len(chunks):
        sampled = chunks
    else:
        step = len(chunks) / target_count
        indices = sorted(
            {int(i * step) for i in range(target_count)} | {0, len(chunks) - 1}
        )
        sampled = [chunks[i] for i in indices]

    result = "\n\n".join(sampled)
    return result[:max_chars]
