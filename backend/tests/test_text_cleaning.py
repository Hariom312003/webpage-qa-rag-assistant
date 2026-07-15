from app.utils.text_cleaning import clean_text, content_hash


def test_empty_and_none_like_input():
    assert clean_text("") == ""
    assert clean_text("   \n\n   ") == ""


def test_collapses_excessive_blank_lines():
    text = "Paragraph one.\n\n\n\n\n\nParagraph two."
    result = clean_text(text)
    assert "\n\n\n" not in result
    assert "Paragraph one." in result and "Paragraph two." in result


def test_collapses_repeated_spaces_and_tabs():
    text = "Too    many     spaces\tand\t\ttabs"
    result = clean_text(text)
    assert "    " not in result
    assert "\t\t" not in result


def test_strips_control_characters():
    text = "Hello\x00World\x0b\x0c!"
    result = clean_text(text)
    assert "\x00" not in result
    assert "\x0b" not in result
    assert "Hello" in result and "World" in result


def test_clean_text_is_idempotent():
    text = "Some   messy\n\n\n\ntext\x00here."
    once = clean_text(text)
    twice = clean_text(once)
    assert once == twice


def test_content_hash_is_deterministic_and_sensitive_to_change():
    a = content_hash("hello world")
    b = content_hash("hello world")
    c = content_hash("hello world!")
    assert a == b
    assert a != c
    assert len(a) == 64  # sha256 hex digest length
