from app.services.prompt_builder import (
    FALLBACK_ANSWER,
    QA_SYSTEM_INSTRUCTION,
    build_qa_prompt,
    build_summary_prompt,
    parse_summary_response,
)
from app.services.vector_store import RetrievedChunk


def test_qa_system_instruction_pins_the_exact_fallback_phrase():
    # Downstream code relies on the model reproducing this exact string
    # verbatim — if this instruction is ever reworded, it must still
    # contain the literal phrase.
    assert FALLBACK_ANSWER in QA_SYSTEM_INSTRUCTION


def test_build_qa_prompt_includes_question_and_all_chunks():
    chunks = [
        RetrievedChunk(
            text="Paris is the capital of France.", chunk_index=0, distance=0.1
        ),
        RetrievedChunk(
            text="The Eiffel Tower is in Paris.", chunk_index=1, distance=0.2
        ),
    ]
    prompt = build_qa_prompt("What is the capital of France?", chunks)
    assert "What is the capital of France?" in prompt
    assert "Paris is the capital of France." in prompt
    assert "The Eiffel Tower is in Paris." in prompt
    assert "[Excerpt 1]" in prompt and "[Excerpt 2]" in prompt


def test_build_qa_prompt_with_no_chunks_still_produces_valid_prompt():
    prompt = build_qa_prompt("Anything?", [])
    assert "Anything?" in prompt


def test_build_summary_prompt_includes_title_when_present():
    prompt = build_summary_prompt("My Article Title", "Some article content.")
    assert "My Article Title" in prompt
    assert "Some article content." in prompt


def test_build_summary_prompt_omits_title_header_when_blank():
    prompt = build_summary_prompt("", "Some article content.")
    assert "Page title:" not in prompt


def test_parse_summary_response_splits_tldr_and_bullets():
    raw = "This page explains chunking strategies.\n\n- Uses paragraph boundaries\n- Adds overlap between chunks\n- Falls back to sentence splitting"
    summary, key_points = parse_summary_response(raw)
    assert summary == "This page explains chunking strategies."
    assert key_points == [
        "Uses paragraph boundaries",
        "Adds overlap between chunks",
        "Falls back to sentence splitting",
    ]


def test_parse_summary_response_tolerates_alternate_bullet_styles():
    raw = "Summary here.\n* First point\n\u2022 Second point"
    summary, key_points = parse_summary_response(raw)
    assert summary == "Summary here."
    assert key_points == ["First point", "Second point"]


def test_parse_summary_response_never_raises_on_malformed_output():
    raw = "Just a single unstructured paragraph with no bullets at all."
    summary, key_points = parse_summary_response(raw)
    assert summary == raw
    assert key_points == []
