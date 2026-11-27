"""Settings centralize all runtime configuration in one object."""

from src.config import Settings, get_settings


def test_defaults_are_available_without_environment(monkeypatch):
    monkeypatch.delenv("NOTIMATICO_QDRANT__URL", raising=False)
    monkeypatch.delenv("NOTIMATICO_LLM__MODEL", raising=False)

    # _env_file=None: the defaults in code, whatever the local .env sets.
    settings = Settings(_env_file=None)

    assert settings.qdrant.collection == "umss_noticias"
    assert settings.llm.model == "swift-1.5-iq3_xxs"
    assert settings.agent.top_k == 5
    assert settings.scraper.base_url == "https://www.umss.edu.bo"


def test_nested_environment_variable_overrides_default(monkeypatch):
    monkeypatch.setenv("NOTIMATICO_QDRANT__URL", "http://qdrant.example:1234")

    assert get_settings().qdrant.url == "http://qdrant.example:1234"


def test_legacy_llm_api_key_variable_is_accepted(monkeypatch):
    monkeypatch.delenv("NOTIMATICO_LLM__API_KEY", raising=False)
    monkeypatch.setenv("LLAMACPP_API_KEY", "legacy-secret")

    settings = Settings(_env_file=None)

    assert settings.llm.api_key.get_secret_value() == "legacy-secret"
