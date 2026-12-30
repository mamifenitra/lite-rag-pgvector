import pytest

from app.llm import estimate_cost


def test_estimate_cost():
    assert estimate_cost(1_000_000, 500_000, 0.10, 0.30) == pytest.approx(0.25)


def test_estimate_cost_zero_tokens():
    assert estimate_cost(0, 0, 10.0, 20.0) == 0.0
