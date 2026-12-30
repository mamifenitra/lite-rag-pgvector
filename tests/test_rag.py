from app import rag
from app.config import Settings
from app.llm import ChatResult


class FakeLLM:
    def __init__(
        self,
        answer="Réponse appuyée sur [1].",
        input_tokens=120,
        output_tokens=30,
        cost_usd=0.000021,
    ):
        self.embed_calls = []
        self.chat_calls = []
        self.result = ChatResult(answer, input_tokens, output_tokens, cost_usd)

    def embed(self, texts, **kwargs):
        self.embed_calls.append((texts, kwargs))
        return [[0.1] * 1024 for _ in texts]

    def chat(self, messages):
        self.chat_calls.append(messages)
        return self.result


def test_chat_without_documents_uses_general_prompt_and_history(monkeypatch):
    monkeypatch.setattr(rag, "has_documents", lambda pool: False)
    settings = Settings(_env_file=None)
    llm = FakeLLM(answer="Bonjour ! Comment puis-je vous aider ?")
    history = [
        {"role": "user", "content": "Je m'appelle Ana."},
        {"role": "assistant", "content": "Bonjour Ana !"},
    ]

    result = rag.answer_question(
        "Salut, tu te souviens de moi ?",
        4,
        pool=object(),
        llm=llm,
        settings=settings,
        history=history,
    )

    assert result["answer"] == "Bonjour ! Comment puis-je vous aider ?"
    assert result["sources"] == []
    assert result["usage"] == {
        "input_tokens": 120,
        "output_tokens": 30,
        "estimated_cost_usd": 0.000021,
    }
    assert result["model"] == settings.chat_model
    assert llm.embed_calls == []
    assert llm.chat_calls == [
        [
            {"role": "system", "content": rag.CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Je m'appelle Ana."},
            {"role": "assistant", "content": "Bonjour Ana !"},
            {"role": "user", "content": "Salut, tu te souviens de moi ?"},
        ]
    ]


def test_answer_question_with_documents_builds_context_and_returns_cited_sources(monkeypatch):
    chunks = [
        {
            "document_id": 7,
            "filename": "guide.md",
            "chunk_index": 0,
            "content": "Le projet utilise FastAPI et pgvector.",
            "similarity": 0.91234,
        },
        {
            "document_id": 8,
            "filename": "notes.md",
            "chunk_index": 1,
            "content": "Les sauvegardes sont quotidiennes.",
            "similarity": 0.8,
        },
    ]
    monkeypatch.setattr(rag, "has_documents", lambda pool: True)
    monkeypatch.setattr(rag, "search_chunks", lambda pool, embedding, top_k: chunks)
    history = [
        {"role": "user", "content": "Question précédente"},
        {"role": "assistant", "content": "Réponse précédente"},
    ]
    llm = FakeLLM(answer="Réponse appuyée sur [2].")

    result = rag.answer_question(
        "Quelle est la stack ?",
        3,
        pool=object(),
        llm=llm,
        settings=Settings(_env_file=None),
        history=history,
    )

    assert result["answer"] == "Réponse appuyée sur [2]."
    assert result["sources"] == [
        {
            "index": 2,
            "document_id": 8,
            "filename": "notes.md",
            "chunk_index": 1,
            "similarity": 0.8,
            "excerpt": "Les sauvegardes sont quotidiennes.",
        }
    ]
    assert result["usage"] == {
        "input_tokens": 120,
        "output_tokens": 30,
        "estimated_cost_usd": 0.000021,
    }

    assert llm.embed_calls[0][1] == {"task_type": "RETRIEVAL_QUERY"}
    messages = llm.chat_calls[0]
    assert messages[0] == {"role": "system", "content": rag.SYSTEM_PROMPT}
    assert messages[1:3] == history
    assert messages[-1]["role"] == "user"
    assert "[1] Source : guide.md (extrait 1)" in messages[-1]["content"]
    assert "[2] Source : notes.md (extrait 2)" in messages[-1]["content"]
    assert "Quelle est la stack ?" in messages[-1]["content"]


def test_document_mode_without_citations_returns_no_sources(monkeypatch):
    chunks = [
        {
            "document_id": 7,
            "filename": "guide.md",
            "chunk_index": 0,
            "content": "Le projet utilise FastAPI et pgvector.",
            "similarity": 0.9,
        }
    ]
    monkeypatch.setattr(rag, "has_documents", lambda pool: True)
    monkeypatch.setattr(rag, "search_chunks", lambda pool, embedding, top_k: chunks)
    llm = FakeLLM(answer="Bonjour ! Comment puis-je vous aider ?")

    result = rag.answer_question(
        "Bonjour",
        4,
        pool=object(),
        llm=llm,
        settings=Settings(_env_file=None),
    )

    assert result["answer"] == "Bonjour ! Comment puis-je vous aider ?"
    assert result["sources"] == []
    messages = llm.chat_calls[0]
    assert messages[0] == {"role": "system", "content": rag.SYSTEM_PROMPT}
    assert "CONTEXTE" in messages[-1]["content"]


def test_cited_indices_handles_single_and_grouped_citations():
    assert rag._cited_indices("Voir [1], [2, 3] et [3].") == {1, 2, 3}
