"""تحويل النصوص إلى متجهات (embeddings) بنموذج يدعم العربية."""

from __future__ import annotations

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"


class Embedder:
    """غلاف بسيط حول نموذج multilingual-e5.

    نموذج e5 يحتاج بادئة: "query: " للأسئلة و "passage: " للمقاطع.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        # استيراد متأخر: المكتبة ثقيلة، فلا نحمّلها إلا عند إنشاء النموذج فعلاً.
        # هذا يخلي الاختبارات سريعة ولا تحتاج تنزيل أي نموذج.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        inputs = [f"passage: {t}" for t in texts]
        return self._encode(inputs)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode([f"query: {query}"])

    def _encode(self, inputs: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            inputs,
            normalize_embeddings=True,  # مع التطبيع، الضرب الداخلي = تشابه الكوساين
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")
