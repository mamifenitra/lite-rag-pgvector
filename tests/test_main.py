import pytest
from pydantic import ValidationError

from app.main import QueryRequest


def test_query_request_accepts_and_trims_history():
    request = QueryRequest(
        question="  Et ensuite ?  ",
        history=[
            {"role": "user", "content": "  Bonjour  "},
            {"role": "assistant", "content": "  Salut !  "},
        ],
    )

    assert request.question == "Et ensuite ?"
    assert [item.model_dump() for item in request.history] == [
        {"role": "user", "content": "Bonjour"},
        {"role": "assistant", "content": "Salut !"},
    ]


def test_query_request_rejects_too_many_history_messages():
    history = [{"role": "user", "content": "message"}] * 13

    with pytest.raises(ValidationError):
        QueryRequest(question="Question", history=history)


def test_query_request_rejects_invalid_history_entries():
    with pytest.raises(ValidationError):
        QueryRequest(question="Question", history=[{"role": "system", "content": "x"}])
    with pytest.raises(ValidationError):
        QueryRequest(question="Question", history=[{"role": "user", "content": "   "}])
    with pytest.raises(ValidationError):
        QueryRequest(
            question="Question",
            history=[{"role": "user", "content": "x" * 4001}],
        )
