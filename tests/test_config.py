from app.config import Settings


def test_an_empty_embedding_model_means_the_default(monkeypatch):
    default = Settings.model_fields["embed_model"].default
    monkeypatch.setenv("EMBED_MODEL", "")
    assert Settings().embed_model == default
    monkeypatch.setenv("EMBED_MODEL", "other")
    assert Settings().embed_model == "other"
