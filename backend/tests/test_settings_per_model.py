from app.config import Settings
from app.services.vector_store import VectorStoreService


def test_fallback_model_skips_no_question_by_default():
    settings = Settings(_env_file=None)
    assert settings.distance_threshold_for(settings.embedding_fallback_model) == 2.0
    assert settings.distance_threshold_for(settings.embedding_model) == 0.65


def test_switching_embedding_model_does_not_reuse_the_old_index(tmp_path):
    settings = Settings(_env_file=None)
    for size, model in ((384, settings.embedding_fallback_model), (768, settings.embedding_model)):
        store = VectorStoreService(str(tmp_path), settings.collection_name_for(model))
        store.upsert_chunks("https://example.com/", "t", ["text"], [[0.1] * size], "h", 0.0)
        assert store.count_for_url("https://example.com/") == 1
