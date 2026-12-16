from types import SimpleNamespace

import anthropic
import httpx
import pytest

from src import generator
from src.generator import GenerationError, answer, build_context
from src.loader import Chunk
from src.retriever import Result


def make_results():
    return [
        Result(Chunk("نص عن التعلم الآلي", "a.pdf", 1), 0.9),
        Result(Chunk("نص عن الشبكات العصبية", "b.pdf", 4), 0.8),
    ]


class FakeClient:
    """عميل وهمي يسجل الطلب ويرجع جواباً ثابتاً."""

    def __init__(self, text="الجواب المولّد", error=None):
        self.calls = []
        self.error = error
        self._text = text
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self._text)])


def test_build_context_has_sources_and_pages():
    ctx = build_context(make_results())
    assert "[1] (a.pdf، ص 1)" in ctx
    assert "[2] (b.pdf، ص 4)" in ctx
    assert "نص عن الشبكات العصبية" in ctx


def test_answer_without_results_does_not_call_client():
    client = FakeClient()
    assert "لم أجد" in answer("سؤال", [], client=client)
    assert client.calls == []


def test_answer_sends_question_and_context():
    client = FakeClient("جواب")
    assert answer("ما هو التعلم الآلي؟", make_results(), client=client) == "جواب"
    call = client.calls[0]
    assert call["model"] == generator.MODEL
    assert call["system"] == generator.SYSTEM_PROMPT
    content = call["messages"][0]["content"]
    assert "ما هو التعلم الآلي؟" in content
    assert "نص عن التعلم الآلي" in content


def test_answer_missing_key_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(GenerationError, match="ANTHROPIC_API_KEY"):
        answer("سؤال", make_results())


def test_answer_converts_auth_error():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(401, request=request)
    err = anthropic.AuthenticationError("bad key", response=response, body=None)
    with pytest.raises(GenerationError, match="غير صحيح"):
        answer("سؤال", make_results(), client=FakeClient(error=err))
