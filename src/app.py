"""واجهة Streamlit: ارفع PDF واسأل عن محتواه."""

import logging
import sys
import tempfile
from pathlib import Path

# عند التشغيل بـ `streamlit run src/app.py` لا يكون مجلد المشروع في مسار الاستيراد
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.embeddings import Embedder  # noqa: E402
from src.generator import GenerationError, answer, has_api_key  # noqa: E402
from src.loader import load_pdf  # noqa: E402
from src.retriever import Retriever  # noqa: E402

logging.basicConfig(level=logging.INFO)

TOP_K = 4
SAMPLE_PDF = ROOT / "data" / "ai_article.pdf"

st.set_page_config(page_title="مساعد المستندات", page_icon="📄")
st.markdown(
    "<style>.stApp {direction: rtl; text-align: right;}</style>",
    unsafe_allow_html=True,
)
st.title("📄 اسأل مستنداتك")


@st.cache_resource(show_spinner="جاري تحميل نموذج المتجهات (أول مرة فقط)...")
def get_embedder() -> Embedder:
    # النموذج يُحمّل مرة واحدة ويُشارك بين الجلسات
    return Embedder()


def get_retriever() -> Retriever:
    # الفهرس لكل جلسة، حتى لا تختلط مستندات المستخدمين ببعض
    if "retriever" not in st.session_state:
        st.session_state.retriever = Retriever(get_embedder())
        st.session_state.indexed = []
    return st.session_state.retriever


def index_pdf(path: Path, name: str) -> int:
    """يفهرس الملف ويرجع عدد المقاطع المستخرجة."""
    chunks = load_pdf(path)
    get_retriever().add(chunks)
    st.session_state.indexed.append(name)
    return len(chunks)


retriever = get_retriever()

uploaded = st.file_uploader("ارفع ملفات PDF", type="pdf", accept_multiple_files=True)
for file in uploaded or []:
    if file.name in st.session_state.indexed:
        continue
    with st.spinner(f"جاري معالجة {file.name}..."):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / file.name
            path.write_bytes(file.getvalue())
            count = index_pdf(path, file.name)
    if count:
        st.success(f"تمت إضافة {file.name} ({count} مقطع)")
    else:
        st.warning(f"لم أجد نصاً قابلاً للقراءة في {file.name}. قد يكون ملفاً ممسوحاً ضوئياً.")

if SAMPLE_PDF.exists() and SAMPLE_PDF.name not in st.session_state.indexed:
    if st.button("جرّب بملف تجريبي"):
        with st.spinner("جاري معالجة الملف التجريبي..."):
            index_pdf(SAMPLE_PDF, SAMPLE_PDF.name)
        st.success("تمت إضافة الملف التجريبي. اسأل عن الذكاء الاصطناعي.")

question = st.text_input("اكتب سؤالك")

if question:
    if not st.session_state.indexed:
        st.warning("ارفع ملفاً أولاً أو جرّب الملف التجريبي.")
    else:
        results = retriever.search(question, k=TOP_K)
        if has_api_key():
            try:
                with st.spinner("جاري كتابة الجواب..."):
                    st.write(answer(question, results))
            except GenerationError as e:
                st.error(str(e))
        else:
            st.caption("وضع البحث فقط (لا يوجد مفتاح API): هذي أقرب المقاطع لسؤالك.")

        with st.expander("المقاطع المستخدمة", expanded=not has_api_key()):
            for r in results:
                st.caption(f"{r.chunk.source} — ص {r.chunk.page} (تشابه {r.score:.2f})")
                st.write(r.chunk.text)

with st.sidebar:
    st.header("الحالة")
    if has_api_key():
        st.success("وضع الإجابة الكاملة (Claude)")
    else:
        st.info("وضع البحث فقط: لا يوجد مفتاح API.")
    st.subheader("المستندات")
    if st.session_state.indexed:
        for name in st.session_state.indexed:
            st.write(f"• {name}")
    else:
        st.write("لا يوجد مستندات بعد.")
