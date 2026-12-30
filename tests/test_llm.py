import json

import httpx
import pytest

from app.config import EMBEDDING_DIM, Settings
from app.llm import LLMClient, LLMError, LLMNotConfiguredError


def make_settings(**overrides):
    values = {
        "_env_file": None,
        "mistral_api_key": "test-key",
        "chat_input_price_per_1m": 0.10,
        "chat_output_price_per_1m": 0.30,
        "embedding_price_per_1m": 0.10,
    }
    values.update(overrides)
    return Settings(**values)


def mock_client(client, handler):
    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))


def test_missing_api_key_is_reported_before_any_call():
    client = LLMClient(make_settings(mistral_api_key=""))
    try:
        with pytest.raises(LLMNotConfiguredError):
            client.embed(["bonjour"])
    finally:
        client.close()


def test_embed_sorts_vectors_by_index():
    client = LLMClient(make_settings())
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.2] * EMBEDDING_DIM},
                    {"index": 0, "embedding": [0.1] * EMBEDDING_DIM},
                ],
                "usage": {"prompt_tokens": 10},
            },
        )

    mock_client(client, handler)
    try:
        vectors = client.embed(["un", "deux"])
    finally:
        client.close()

    assert seen["url"] == "https://api.mistral.ai/v1/embeddings"
    assert vectors[0][0] == 0.1
    assert vectors[1][0] == 0.2


def test_chat_returns_answer_usage_and_cost():
    client = LLMClient(make_settings())

    def handler(request):
        payload = json.loads(request.content)
        assert payload["model"] == "mistral-small-latest"
        assert payload["messages"][0]["role"] == "system"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "  Réponse [1].  "}}],
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 500_000},
            },
        )

    mock_client(client, handler)
    try:
        result = client.chat([{"role": "system", "content": "Contexte"}])
    finally:
        client.close()

    assert result.answer == "Réponse [1]."
    assert result.input_tokens == 1_000_000
    assert result.output_tokens == 500_000
    assert result.cost_usd == pytest.approx(0.25)


def test_api_error_is_mapped_to_llm_error():
    client = LLMClient(make_settings())

    def handler(request):
        return httpx.Response(401, json={"message": "Unauthorized"})

    mock_client(client, handler)
    try:
        with pytest.raises(LLMError, match="401.*Unauthorized"):
            client.chat([{"role": "user", "content": "Bonjour"}])
    finally:
        client.close()


def test_unexpected_embedding_dimension_is_rejected():
    client = LLMClient(make_settings())

    def handler(request):
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [0.1, 0.2]}],
                "usage": {"prompt_tokens": 1},
            },
        )

    mock_client(client, handler)
    try:
        with pytest.raises(LLMError, match="Dimension"):
            client.embed(["bonjour"])
    finally:
        client.close()
