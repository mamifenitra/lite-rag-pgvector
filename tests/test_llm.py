import json

import httpx
import pytest

from app.config import EMBEDDING_DIM, Settings
from app.llm import LLMClient, LLMError, LLMNotConfiguredError, estimate_tokens


def make_settings(**overrides):
    values = {
        "_env_file": None,
        "gemini_api_key": "test-key",
        "chat_input_price_per_1m": 0.30,
        "chat_output_price_per_1m": 2.50,
        "embedding_price_per_1m": 0.15,
    }
    values.update(overrides)
    return Settings(**values)


def mock_client(client, handler):
    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))


def test_missing_api_key_is_reported_before_any_call():
    client = LLMClient(make_settings(gemini_api_key=""))
    try:
        with pytest.raises(LLMNotConfiguredError, match="GEMINI_API_KEY"):
            client.embed(["bonjour"])
        with pytest.raises(LLMNotConfiguredError, match="GEMINI_API_KEY"):
            client.chat([{"role": "user", "content": "bonjour"}])
    finally:
        client.close()


def test_embed_sends_batch_request_and_returns_vectors():
    client = LLMClient(make_settings())
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    {"values": [0.1] * EMBEDDING_DIM},
                    {"values": [0.2] * EMBEDDING_DIM},
                ]
            },
        )

    mock_client(client, handler)
    try:
        vectors = client.embed(["un", "deux"], task_type="RETRIEVAL_DOCUMENT")
    finally:
        client.close()

    assert seen["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-embedding-001:batchEmbedContents"
    )
    assert seen["headers"]["x-goog-api-key"] == "test-key"
    requests = seen["payload"]["requests"]
    assert len(requests) == 2
    assert requests[0]["model"] == "models/gemini-embedding-001"
    assert requests[0]["content"] == {"parts": [{"text": "un"}]}
    assert requests[0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert requests[0]["outputDimensionality"] == EMBEDDING_DIM
    assert vectors[0][0] == 0.1
    assert vectors[1][0] == 0.2


def test_chat_sends_system_instruction_and_parses_usage():
    client = LLMClient(make_settings())
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "brouillon interne", "thought": True},
                                {"text": "  Réponse [1].  "},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1_000_000,
                    "candidatesTokenCount": 400_000,
                    "thoughtsTokenCount": 100_000,
                },
            },
        )

    mock_client(client, handler)
    try:
        result = client.chat(
            [
                {"role": "system", "content": "Contexte"},
                {"role": "user", "content": "Question"},
            ]
        )
    finally:
        client.close()

    assert seen["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.5-flash-lite:generateContent"
    )
    assert seen["headers"]["x-goog-api-key"] == "test-key"
    assert seen["payload"]["systemInstruction"] == {"parts": [{"text": "Contexte"}]}
    assert seen["payload"]["contents"] == [
        {"role": "user", "parts": [{"text": "Question"}]}
    ]
    assert seen["payload"]["generationConfig"]["temperature"] == 0.1
    assert result.answer == "Réponse [1]."
    assert result.input_tokens == 1_000_000
    assert result.output_tokens == 500_000
    assert result.cost_usd == pytest.approx(1.55)


def test_chat_maps_assistant_history_to_model_role():
    client = LLMClient(make_settings())
    seen = {}

    def handler(request):
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "Ana."}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2},
            },
        )

    mock_client(client, handler)
    try:
        result = client.chat(
            [
                {"role": "system", "content": "Système"},
                {"role": "user", "content": "Je m'appelle Ana."},
                {"role": "assistant", "content": "Bonjour Ana !"},
                {"role": "user", "content": "Quel est mon prénom ?"},
            ]
        )
    finally:
        client.close()

    assert seen["payload"]["contents"] == [
        {"role": "user", "parts": [{"text": "Je m'appelle Ana."}]},
        {"role": "model", "parts": [{"text": "Bonjour Ana !"}]},
        {"role": "user", "parts": [{"text": "Quel est mon prénom ?"}]},
    ]
    assert result.answer == "Ana."


def test_blocked_response_is_mapped_to_llm_error():
    client = LLMClient(make_settings())

    def handler(request):
        return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    mock_client(client, handler)
    try:
        with pytest.raises(LLMError, match="SAFETY"):
            client.chat([{"role": "user", "content": "Bonjour"}])
    finally:
        client.close()


def test_api_error_is_mapped_to_llm_error():
    client = LLMClient(make_settings())

    def handler(request):
        return httpx.Response(
            429,
            json={"error": {"code": 429, "message": "Quota dépassé", "status": "RESOURCE_EXHAUSTED"}},
        )

    mock_client(client, handler)
    try:
        with pytest.raises(LLMError, match="429.*Quota dépassé"):
            client.chat([{"role": "user", "content": "Bonjour"}])
    finally:
        client.close()


def test_unexpected_embedding_dimension_is_rejected():
    client = LLMClient(make_settings())

    def handler(request):
        return httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2]}]})

    mock_client(client, handler)
    try:
        with pytest.raises(LLMError, match="Dimension"):
            client.embed(["bonjour"])
    finally:
        client.close()


def test_embedding_token_estimate_when_usage_is_missing():
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("") == 1
