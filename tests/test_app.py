"""اختبار دخاني للواجهة: يشغل الصفحة فعلياً بنموذج متجهات وهمي."""

import sys
import types
from pathlib import Path

import pytest

from tests.test_retriever import FakeEmbedder

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parent.parent / "src" / "app.py"


@pytest.fixture
def fake_embedder_module(monkeypatch):
    stub = types.ModuleType("src.embeddings")
    stub.Embedder = FakeEmbedder
    monkeypatch.setitem(sys.modules, "src.embeddings", stub)
    monkeypatch.setattr("src.generator.has_api_key", lambda: False)


def test_sample_file_then_question(fake_embedder_module):
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception

    at.button[0].click().run()  # زر الملف التجريبي
    assert not at.exception

    at.text_input[0].set_value("ما هو التعلم الآلي؟").run()
    assert not at.exception

    captions = " ".join(c.value for c in at.caption)
    assert "ai_article.pdf" in captions  # ظهر مصدر المقطع المسترجع
    assert "وضع البحث فقط" in captions


def test_question_without_documents_shows_warning(fake_embedder_module):
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.text_input[0].set_value("سؤال").run()
    assert not at.exception
    assert any("ارفع ملفاً أولاً" in w.value for w in at.warning)
