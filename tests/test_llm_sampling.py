"""The chat model carries sampling that keeps the small local model generating."""

from src.agents.factory import build_llm
from src.config import Settings, get_settings


def test_llm_config_defaults_keep_generation_bounded():
    """Greedy decoding loops on a 3B quantized model; defaults must sample."""
    llm = Settings(_env_file=None).llm

    assert llm.temperature > 0
    assert 0 < llm.top_p <= 1
    assert llm.top_k >= 1
    assert 0 < llm.min_p < 1
    assert llm.repetition_penalty >= 1
    assert llm.max_tokens >= 1


def test_build_llm_applies_the_configured_sampling(monkeypatch):
    monkeypatch.setenv("NOTIMATICO_LLM__API_KEY", "test-key")

    model = build_llm()
    llm = get_settings().llm

    assert model.temperature == llm.temperature
    assert model.top_p == llm.top_p
    assert model.max_tokens == llm.max_tokens
    extra_body = model.extra_body or {}

    assert extra_body["top_k"] == llm.top_k
    assert extra_body["min_p"] == llm.min_p
    assert extra_body["repetition_penalty"] == llm.repetition_penalty
    assert model.seed == llm.seed
    assert model.reasoning_effort == llm.reasoning_effort
