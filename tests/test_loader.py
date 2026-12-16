import pytest

from src.loader import clean_text, split_text


def test_clean_text_collapses_whitespace():
    assert clean_text("  مرحبا   بكم \n\n\n في   المشروع ") == "مرحبا بكم\nفي المشروع"


def test_clean_text_normalizes_arabic_presentation_forms():
    # أشكال متصلة كما تُستخرج من بعض ملفات PDF
    assert clean_text("ﺍﻟﺬﻛﺎﺀ ﺍﻻﺻﻄﻨﺎﻋﻲ") == "الذكاء الاصطناعي"


def test_split_text_empty():
    assert split_text("") == []


def test_split_text_overlap():
    text = " ".join(str(i) for i in range(10))
    chunks = split_text(text, chunk_size=4, overlap=1)
    assert chunks[0] == "0 1 2 3"
    assert chunks[1] == "3 4 5 6"
    assert chunks[-1].endswith("9")


def test_split_text_short_text_single_chunk():
    assert split_text("كلمة واحدة فقط", chunk_size=50, overlap=10) == ["كلمة واحدة فقط"]


def test_split_text_invalid_args():
    with pytest.raises(ValueError):
        split_text("a b c", chunk_size=0)
    with pytest.raises(ValueError):
        split_text("a b c", chunk_size=5, overlap=5)
