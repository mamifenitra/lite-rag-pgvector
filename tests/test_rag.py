from app import rag
from app.config import Settings
from app.llm import ChatResult


class FakeLLM:
    def __init__(self):
        self.embed_calls = []
        self.chat_calls = []

    def embed(self, texts, **kwargs):
        self.embed_calls.append((texts, kwargs))
        return [[0.1] * 1024 for _ in texts]

    def chat(self, messages):
        self.chat_calls.append(messages)
        return ChatResult("Réponse appuyée sur [1].", 120, 30, 0.000021)


def test_answer_question_without_chunks_skips_generation(monkeypatch):
    monkeypatch.setattr(rag, "search_chunks", lambda pool, embedding, top_k: [])
    llm = FakeLLM()

    result = rag.answer_question(
        "Une question ?",
        4,
        pool=object(),
        llm=llm,
        settings=Settings(_env_file=None),
    )

    assert result["sources"] == []
    assert result["usage"]["estimated_cost_usd"] == 0.0
    assert llm.chat_calls == []


def test_answer_question_builds_context_and_returns_sources(monkeypatch):
    chunks = [
        {
            "document_id": 7,
            "filename": "guide.md",
            "chunk_index": 0,
            "content": "Le projet utilise FastAPI et pgvector.",
            "similarity": 0.91234,
        }
    ]
    monkeypatch.setattr(rag, "search_chunks", lambda pool, embedding, top_k: chunks)
    llm = FakeLLM()

    result = rag.answer_question(
        "Quelle est la stack ?",
        3,
        pool=object(),
        llm=llm,
        settings=Settings(_env_file=None),
    )

    assert result["answer"] == "Réponse appuyée sur [1]."
    assert result["sources"] == [
        {
            "index": 1,
            "document_id": 7,
            "filename": "guide.md",
            "chunk_index": 0,
            "similarity": 0.9123,
            "excerpt": "Le projet utilise FastAPI et pgvector.",
        }
    ]
    assert result["usage"] == {
        "input_tokens": 120,
        "output_tokens": 30,
        "estimated_cost_usd": 0.000021,
    }

    assert llm.embed_calls[0][1] == {"task_type": "RETRIEVAL_QUERY"}
    messages = llm.chat_calls[0]
    assert messages[0]["role"] == "system"
    assert "Le projet utilise FastAPI et pgvector." in messages[1]["content"]
    assert "Quelle est la stack ?" in messages[1]["content"]
    assert "[1] Source : guide.md (extrait 1)" in messages[1]["content"]
