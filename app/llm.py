import time
from dataclasses import dataclass

import httpx

from .config import EMBEDDING_DIM, Settings
from .metrics import LLM_COST_USD, LLM_REQUEST_DURATION, LLM_TOKENS

EMBED_BATCH_SIZE = 32


class LLMError(RuntimeError):
    """Erreur lors d'un appel à l'API Mistral."""


class LLMNotConfiguredError(LLMError):
    """Clé API absente."""


@dataclass(frozen=True)
class ChatResult:
    answer: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> float:
    return (input_tokens * input_price_per_1m + output_tokens * output_price_per_1m) / 1_000_000


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = httpx.Client(timeout=settings.request_timeout_s)

    def close(self) -> None:
        self._client.close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.settings.mistral_api_key.strip():
            raise LLMNotConfiguredError("MISTRAL_API_KEY n'est pas configurée.")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            data = self._post(
                "/embeddings",
                {"model": self.settings.embedding_model, "input": batch},
                "embedding",
            )
            try:
                items = data["data"]
                if not isinstance(items, list) or len(items) != len(batch):
                    raise ValueError
                ordered = sorted(enumerate(items), key=lambda pair: pair[1].get("index", pair[0]))
                batch_vectors = [item["embedding"] for _, item in ordered]
            except (KeyError, TypeError, AttributeError, ValueError) as exc:
                raise LLMError("Réponse d'embedding invalide de l'API Mistral.") from exc

            for vector in batch_vectors:
                if not isinstance(vector, list) or len(vector) != EMBEDDING_DIM:
                    raise LLMError(
                        f"Dimension d'embedding inattendue (attendu : {EMBEDDING_DIM})."
                    )
            vectors.extend(batch_vectors)

            usage = data.get("usage") or {}
            tokens = int(usage.get("total_tokens") or usage.get("prompt_tokens") or 0)
            cost = estimate_cost(tokens, 0, self.settings.embedding_price_per_1m, 0.0)
            self._record_usage("embedding", tokens, 0, cost)

        return vectors

    def chat(self, messages: list[dict[str, str]]) -> ChatResult:
        if not self.settings.mistral_api_key.strip():
            raise LLMNotConfiguredError("MISTRAL_API_KEY n'est pas configurée.")

        data = self._post(
            "/chat/completions",
            {
                "model": self.settings.chat_model,
                "messages": messages,
                "temperature": 0.1,
            },
            "chat",
        )
        try:
            answer = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Réponse de génération invalide de l'API Mistral.") from exc
        if not isinstance(answer, str) or not answer.strip():
            raise LLMError("L'API Mistral a renvoyé une réponse vide.")

        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        cost = estimate_cost(
            input_tokens,
            output_tokens,
            self.settings.chat_input_price_per_1m,
            self.settings.chat_output_price_per_1m,
        )
        self._record_usage("chat", input_tokens, output_tokens, cost)
        return ChatResult(answer.strip(), input_tokens, output_tokens, cost)

    def _post(self, path: str, payload: dict, operation: str) -> dict:
        url = f"{self.settings.mistral_base_url.rstrip('/')}{path}"
        headers = {"Authorization": f"Bearer {self.settings.mistral_api_key}"}
        started = time.perf_counter()
        try:
            response = self._client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMError("L'API Mistral n'a pas répondu à temps.") from exc
        except httpx.HTTPError as exc:
            raise LLMError("Impossible de joindre l'API Mistral.") from exc
        finally:
            LLM_REQUEST_DURATION.labels(operation=operation).observe(time.perf_counter() - started)

        if response.is_error:
            detail = ""
            try:
                body = response.json()
                detail = body.get("message") or (body.get("error") or {}).get("message") or ""
            except (ValueError, AttributeError):
                pass
            suffix = f" : {detail[:200]}" if detail else ""
            raise LLMError(
                f"L'API Mistral a renvoyé une erreur ({response.status_code}){suffix}."
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("Réponse invalide de l'API Mistral.") from exc
        if not isinstance(data, dict):
            raise LLMError("Réponse invalide de l'API Mistral.")
        return data

    @staticmethod
    def _record_usage(
        operation: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
    ) -> None:
        if input_tokens:
            LLM_TOKENS.labels(operation=operation, kind="input").inc(input_tokens)
        if output_tokens:
            LLM_TOKENS.labels(operation=operation, kind="output").inc(output_tokens)
        LLM_COST_USD.labels(operation=operation).inc(cost_usd)
