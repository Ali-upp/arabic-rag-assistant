"""قراءة ملفات PDF وتقسيمها إلى مقاطع نصية."""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    """مقطع نصي مع معلومات مصدره."""

    text: str
    source: str
    page: int


def clean_text(text: str) -> str:
    """ينظف النص من المسافات والأسطر الزائدة."""
    # بعض ملفات PDF (مثل المحفوظة من المتصفح) تخزن الحروف العربية بأشكالها المتصلة
    # (Presentation Forms). التطبيع يرجعها للحروف العادية.
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def split_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """يقسم النص إلى مقاطع بطول تقريبي (بالكلمات) مع تداخل بينها."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


def load_pdf(path: str | Path, chunk_size: int = 500, overlap: int = 100) -> list[Chunk]:
    """يقرأ ملف PDF ويرجع قائمة مقاطع مع رقم الصفحة."""
    path = Path(path)
    reader = PdfReader(str(path))
    chunks: list[Chunk] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            logger.exception("فشل استخراج النص من الصفحة %d في %s", page_number, path.name)
            continue

        text = clean_text(raw)
        for piece in split_text(text, chunk_size, overlap):
            chunks.append(Chunk(text=piece, source=path.name, page=page_number))

    pages_with_text = len({c.page for c in chunks})
    if pages_with_text < len(reader.pages) * 0.5:
        logger.warning(
            "%s: النص موجود في %d صفحة فقط من %d. قد يكون الملف ممسوحاً ضوئياً (يحتاج OCR).",
            path.name,
            pages_with_text,
            len(reader.pages),
        )

    logger.info("تم تحميل %d مقطع من %s", len(chunks), path.name)
    return chunks
