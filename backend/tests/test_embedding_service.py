"""
Tests for EmbeddingService itself.

Everywhere else in this test suite, EmbeddingService is replaced
wholesale by FakeEmbeddingService (see conftest.py) so RAGService/API
tests don't need a real model. That means the real EmbeddingService
class — its fallback logic and its degrade-instead-of-crash behavior —
had no direct coverage until this file.

sentence-transformers is not installed in this environment (see
requirements.txt's comment on why), so instead of skipping this
entirely, a fake `sentence_transformers` module is injected into
sys.modules. This exercises the real control flow in
EmbeddingService._load_model / _try_load exactly as it runs in
production, without needing the actual multi-hundred-MB dependency.
"""

from __future__ import annotations

import sys
import types

import pytest

from app.core.errors import EmbeddingModelError


class _ListWithTolist(list):
    """Real sentence-transformers .encode() returns a numpy array;
    EmbeddingService._encode calls .tolist() on the result unconditionally.
    This stands in for that without requiring numpy directly."""

    def tolist(self):
        return list(self)


@pytest.fixture()
def fake_sentence_transformers_module(monkeypatch):
    """Installs a fake `sentence_transformers` module for the duration of
    a test and returns the fake module so tests can configure its
    SentenceTransformer class's behavior."""
    fake_module = types.ModuleType("sentence_transformers")
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    return fake_module


def test_falls_back_when_only_primary_fails(fake_sentence_transformers_module):
    load_calls: list[str] = []

    class _FakeModel:
        def __init__(self, name, **kwargs):
            load_calls.append(name)
            if name == "gated/primary":
                raise RuntimeError("401 Unauthorized: gated repo, no token")
            self.name = name

    fake_sentence_transformers_module.SentenceTransformer = _FakeModel

    from app.services.embeddings import EmbeddingService

    service = EmbeddingService(
        model_name="gated/primary", fallback_model_name="open/fallback"
    )

    assert service.is_available is True
    assert service.active_model_name == "open/fallback"
    assert load_calls == ["gated/primary", "open/fallback"]


def test_degrades_without_crashing_when_both_models_fail(
    fake_sentence_transformers_module,
):
    class _AlwaysFails:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("simulated: no network route to huggingface.co")

    fake_sentence_transformers_module.SentenceTransformer = _AlwaysFails

    from app.services.embeddings import EmbeddingService

    # Must NOT raise — a total failure degrades the service, it doesn't
    # crash app startup.
    service = EmbeddingService(
        model_name="primary/model", fallback_model_name="fallback/model"
    )

    assert service.is_available is False
    assert service.active_model_name == "unavailable"

    with pytest.raises(EmbeddingModelError):
        service.embed_queries(["some question"])
    with pytest.raises(EmbeddingModelError):
        service.embed_documents(["some chunk"])


def test_missing_package_is_treated_as_a_load_failure_not_a_crash(monkeypatch):
    """If sentence_transformers genuinely isn't installed at all (as in
    this build environment), importing it raises ModuleNotFoundError.
    That must be caught exactly like any other load failure, not escape
    from __init__ uncaught."""
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    monkeypatch.setattr(
        "builtins.__import__",
        _raise_module_not_found_for("sentence_transformers"),
    )

    from app.services.embeddings import EmbeddingService

    service = EmbeddingService(
        model_name="primary/model", fallback_model_name="fallback/model"
    )
    assert service.is_available is False


def _raise_module_not_found_for(blocked_name: str):
    real_import = __import__

    def _fake_import(name, *args, **kwargs):
        if name == blocked_name:
            raise ModuleNotFoundError(f"No module named {blocked_name!r}")
        return real_import(name, *args, **kwargs)

    return _fake_import


def test_encode_prefers_dedicated_query_and_document_methods(
    fake_sentence_transformers_module,
):
    from app.services.embeddings import EmbeddingService

    class _ModelWithNamedMethods:
        def encode_query(self, texts, **kwargs):
            return _ListWithTolist([[1.0, 0.0] for _ in texts])

        def encode_document(self, texts, **kwargs):
            return _ListWithTolist([[0.0, 1.0] for _ in texts])

        def encode(self, *args, **kwargs):
            raise AssertionError(
                "plain encode() should not be called when named methods exist"
            )

    model = _ModelWithNamedMethods()
    assert EmbeddingService._encode(model, ["a", "b"], "query", batch_size=8) == [
        [1.0, 0.0],
        [1.0, 0.0],
    ]
    assert EmbeddingService._encode(model, ["a"], "document", batch_size=8) == [
        [0.0, 1.0]
    ]


def test_encode_falls_back_to_prompt_name_then_plain_encode(
    fake_sentence_transformers_module,
):
    from app.services.embeddings import EmbeddingService

    class _ModelWithPromptSupport:
        def encode(self, texts, prompt_name=None, **kwargs):
            if prompt_name is not None:
                return _ListWithTolist([[9.0] for _ in texts])
            return _ListWithTolist([[1.0] for _ in texts])

    assert EmbeddingService._encode(
        _ModelWithPromptSupport(), ["a"], "query", batch_size=8
    ) == [[9.0]]

    class _ModelWithNoPromptSupport:
        def encode(self, texts, prompt_name=None, **kwargs):
            if prompt_name is not None:
                raise TypeError("unexpected keyword argument 'prompt_name'")
            return _ListWithTolist([[1.0] for _ in texts])

    assert EmbeddingService._encode(
        _ModelWithNoPromptSupport(), ["a"], "query", batch_size=8
    ) == [[1.0]]


def test_embed_queries_and_documents_return_empty_list_for_empty_input(
    fake_sentence_transformers_module,
):
    class _FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            raise AssertionError("should never be called for empty input")

    fake_sentence_transformers_module.SentenceTransformer = _FakeModel

    from app.services.embeddings import EmbeddingService

    service = EmbeddingService(model_name="m", fallback_model_name="f")
    assert service.embed_queries([]) == []
    assert service.embed_documents([]) == []
