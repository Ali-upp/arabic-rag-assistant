import zlib

import numpy as np

from src.loader import Chunk
from src.retriever import Retriever


class FakeEmbedder:
    """نموذج وهمي سريع: كل كلمة تُحوَّل لموضع في متجه (bag of words).

    يكفي لاختبار منطق الفهرسة والبحث بدون تنزيل أي نموذج حقيقي.
    """

    DIM = 128

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.DIM, dtype="float32")
        for word in text.split():
            v[zlib.crc32(word.encode("utf-8")) % self.DIM] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, query):
        return np.stack([self._vec(query)])


def make_chunks():
    return [
        Chunk("التعلم الآلي يستخرج الأنماط من البيانات", "a.pdf", 1),
        Chunk("الشبكات العصبية تتكون من طبقات متعددة", "a.pdf", 2),
        Chunk("الهيئة السعودية للبيانات والذكاء الاصطناعي أُنشئت لدعم القطاع", "a.pdf", 3),
    ]


def test_search_returns_most_relevant_first():
    r = Retriever(FakeEmbedder())
    r.add(make_chunks())
    results = r.search("الشبكات العصبية طبقات", k=3)
    assert results[0].chunk.page == 2
    assert results[0].score >= results[1].score >= results[2].score


def test_search_k_larger_than_chunks():
    r = Retriever(FakeEmbedder())
    r.add(make_chunks())
    assert len(r.search("التعلم", k=10)) == 3


def test_search_on_empty_retriever():
    assert Retriever(FakeEmbedder()).search("أي سؤال") == []


def test_add_empty_list_is_noop():
    r = Retriever(FakeEmbedder())
    r.add([])
    assert r.index is None
    assert r.chunks == []


def test_add_multiple_batches():
    r = Retriever(FakeEmbedder())
    chunks = make_chunks()
    r.add(chunks[:1])
    r.add(chunks[1:])
    assert len(r.chunks) == 3
    assert r.search("الهيئة السعودية", k=1)[0].chunk.page == 3
