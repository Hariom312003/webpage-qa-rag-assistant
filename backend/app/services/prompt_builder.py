"""
Prompt engineering.

Kept as its own module — not inlined into rag_pipeline.py — because
prompt wording is a distinct, independently-testable concern. Every
instruction below has an explicit rationale; nothing here is
arbitrary phrasing.
"""

from __future__ import annotations

from app.services.vector_store import RetrievedChunk

# Numbered, imperative rules consistently outperform a single paragraph
# of prose for instruction-following in practice, and make the intent
# unambiguous to a reviewer reading this file. Rule 2 pins the EXACT
# fallback string so downstream code can rely on the literal phrase
# rather than fuzzy-matching the model's refusal.
QA_SYSTEM_INSTRUCTION = (
    "You are a webpage question-answering assistant. Answer the user's question "
    "using ONLY the webpage excerpts provided below as context.\n"
    "Rules:\n"
    "1. Do not use any knowledge from outside the provided context, even if you "
    "are confident about the answer.\n"
    "2. If the context does not contain the answer, reply with EXACTLY this "
    "text and nothing else: Not mentioned in the page.\n"
    "3. Do not speculate, infer beyond what is stated, or fill gaps with "
    "general knowledge.\n"
    "4. Be concise and answer directly in clean, natural prose — no restating "
    "the question, no unnecessary preamble.\n"
    "5. Do not include verification tags (such as '(Yes)', '(No)', '(True)', or '(False)'), "
    "comparison arrows, or diff markers."
)

SUMMARY_SYSTEM_INSTRUCTION = (
    "You are a webpage summarization assistant. Summarize the webpage content "
    "provided below in clean, natural prose. Produce, in this exact structure:\n"
    "1. A detailed, comprehensive, in-depth summary of at least 200-300 words, structured as 2-3 paragraphs.\n"
    "2. A blank line, then 3-6 key points, one per line, each starting with "
    "'- '.\n"
    "Rules:\n"
    "- Write in clear, human-readable sentences.\n"
    "- Do not use technical diff formats, comparison arrows (like '->'), or matching tags (like 'Matches text').\n"
    "- Use ONLY information present in the provided content — do not add "
    "outside knowledge or speculate about anything not stated."
)

FALLBACK_ANSWER = "Not mentioned in the page."


def build_qa_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context_block = "\n\n".join(
        f"[Excerpt {i + 1}]\n{chunk.text}" for i, chunk in enumerate(chunks)
    )
    return f"Webpage excerpts:\n{context_block}\n\nQuestion: {question}\n\nAnswer:"


def build_summary_prompt(title: str, context_text: str) -> str:
    header = f"Page title: {title}\n\n" if title else ""
    return f"{header}Webpage content:\n{context_text}\n\nProvide the TL;DR and key points as instructed."


def parse_summary_response(raw_text: str) -> tuple[str, list[str]]:
    """Split the model's raw output into a TL;DR string and a list of
    key-point bullets, per the format requested in
    SUMMARY_SYSTEM_INSTRUCTION. Deliberately tolerant of the model not
    following the format exactly (extra bullet styles, no blank line,
    etc.) — falls back to treating the whole response as the summary
    with no key points rather than raising, since a slightly-malformed
    summary is still useful and a hard failure here would be worse.
    """
    lines = [line.strip() for line in raw_text.strip().splitlines()]
    tldr_lines: list[str] = []
    key_points: list[str] = []
    for line in lines:
        if not line:
            continue
        if line.startswith(("- ", "* ", "\u2022 ")):
            key_points.append(line.lstrip("-*\u2022 ").strip())
        else:
            tldr_lines.append(line)
    summary = " ".join(tldr_lines).strip() or raw_text.strip()
    return summary, key_points
