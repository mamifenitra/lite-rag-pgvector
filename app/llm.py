import time
from dataclasses import dataclass

import httpx

from .config import EMBEDDING_DIM, Settings
from .metrics import LLM_COST_USD, LLM_REQUEST_DURATION, LLM_TOKENS

EMBED_BATCH_SIZE = 32


class LLMError(RuntimeError):
    """Erreur lors d'un appel à l'API Gemini."""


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


def estimate_tokens(text: str) -> int:
    # gemini-embedding-001 ne renvoie pas usageMetadata : approximation ~4 caractères/token.
    return max(1, (len(text) + 3) // 4)


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = httpx.Client(timeout=settings.request_timeout_s)

    def close(self) -> None:
        self._client.close()

    def embed(self, texts: list[str], *, task_type: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        self._require_key()
        model = self.settings.embedding_model.removeprefix("models/")
        vectors: list[list[float]] = []

        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            requests = []
            for text in batch:
                item = {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text}]},
                    "outputDimensionality": EMBEDDING_DIM,
                }
                if task_type:
                    item["taskType"] = task_type
                requests.append(item)

            data = self._post(f"/models/{model}:batchEmbedContents", {"requests": requests}, "embedding")
            try:
                items = data["embeddings"]
                if not isinstance(items, list) or len(items) != len(batch):
                    raise ValueError
                batch_vectors = [item["values"] for item in items]
            except (KeyError, TypeError, AttributeError, ValueError) as exc:
                raise LLMError("Réponse d'embedding invalide de l'API Gemini.") from exc

            for vector in batch_vectors:
                if not isinstance(vector, list) or len(vector) != EMBEDDING_DIM:
                    raise LLMError(
                        f"Dimension d'embedding inattendue (attendu : {EMBEDDING_DIM})."
                    )
            vectors.extend(batch_vectors)

            usage = data.get("usageMetadata") or {}
            tokens = int(usage.get("promptTokenCount") or 0)
            if tokens <= 0:
                tokens = sum(estimate_tokens(text) for text in batch)
            cost = estimate_cost(tokens, 0, self.settings.embedding_price_per_1m, 0.0)
            self._record_usage("embedding", tokens, 0, cost)

        return vectors

    def chat(self, messages: list[dict[str, str]]) -> ChatResult:
        self._require_key()
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        contents = [
            {
                "role": "model" if m.get("role") in {"assistant", "model"} else "user",
                "parts": [{"text": str(m.get("content", ""))}],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        if not contents:
            raise LLMError("Aucun message à envoyer à l'API Gemini.")

        payload: dict = {
            "contents": contents,
            "generationConfig": {"temperature": 0.1},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        model = self.settings.chat_model.removeprefix("models/")
        data = self._post(f"/models/{model}:generateContent", payload, "chat")

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            feedback = data.get("promptFeedback") or {}
            reason = feedback.get("blockReason") if isinstance(feedback, dict) else None
            suffix = f" ({reason})" if reason else ""
            raise LLMError(f"Réponse bloquée ou vide de l'API Gemini{suffix}.")

        candidate = candidates[0]
        try:
            parts = candidate["content"]["parts"]
            if not isinstance(parts, list):
                raise ValueError
            answer = "".join(
                part.get("text", "")
                for part in parts
                if isinstance(part, dict) and not part.get("thought")
            ).strip()
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            finish = candidate.get("finishReason") if isinstance(candidate, dict) else None
            suffix = f" ({finish})" if finish else ""
            raise LLMError(f"Réponse de génération invalide de l'API Gemini{suffix}.") from exc
        if not answer:
            raise LLMError("L'API Gemini a renvoyé une réponse vide.")

        usage = data.get("usageMetadata") or {}
        input_tokens = int(usage.get("promptTokenCount") or 0)
        output_tokens = int(usage.get("candidatesTokenCount") or 0) + int(
            usage.get("thoughtsTokenCount") or 0
        )
        cost = estimate_cost(
            input_tokens,
            output_tokens,
            self.settings.chat_input_price_per_1m,
            self.settings.chat_output_price_per_1m,
        )
        self._record_usage("chat", input_tokens, output_tokens, cost)
        return ChatResult(answer, input_tokens, output_tokens, cost)

    def _require_key(self) -> str:
        key = self.settings.gemini_api_key.strip()
        if not key:
            raise LLMNotConfiguredError("GEMINI_API_KEY n'est pas configurée.")
        return key

    def _post(self, path: str, payload: dict, operation: str) -> dict:
        url = f"{self.settings.gemini_base_url.rstrip('/')}{path}"
        headers = {"x-goog-api-key": self._require_key()}
        started = time.perf_counter()
        try:
            response = self._client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMError("L'API Gemini n'a pas répondu à temps.") from exc
        except httpx.HTTPError as exc:
            raise LLMError("Impossible de joindre l'API Gemini.") from exc
        finally:
            LLM_REQUEST_DURATION.labels(operation=operation).observe(time.perf_counter() - started)

        if response.is_error:
            detail = ""
            try:
                body = response.json()
                error = body.get("error") if isinstance(body, dict) else None
                if isinstance(error, dict):
                    detail = error.get("message") or error.get("status") or ""
                elif isinstance(body, dict):
                    detail = body.get("message") or ""
            except (ValueError, AttributeError):
                pass
            suffix = f" : {detail[:200]}" if detail else ""
            raise LLMError(
                f"L'API Gemini a renvoyé une erreur ({response.status_code}){suffix}."
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("Réponse invalide de l'API Gemini.") from exc
        if not isinstance(data, dict):
            raise LLMError("Réponse invalide de l'API Gemini.")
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
