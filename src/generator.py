"""توليد الجواب من المقاطع المسترجعة باستخدام Claude."""

from __future__ import annotations

import os

import anthropic
from dotenv import load_dotenv

from .retriever import Result

# يقرأ المفتاح من ملف .env إن وُجد (الملف مستثنى من GitHub عبر .gitignore)
load_dotenv()

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = (
    "أنت مساعد يجيب عن أسئلة المستخدم اعتماداً على المقاطع المرفقة فقط. "
    "أجب بالعربية بشكل واضح ومختصر. "
    "اذكر مصدر كل معلومة بالشكل [اسم الملف، ص رقم الصفحة]. "
    "إذا لم تجد الجواب في المقاطع، قل بوضوح أنك لم تجده في المستندات ولا تخمّن. "
    "ملاحظة: المقاطع مستخرجة من ملفات PDF، وقد يكون ترتيب الكلمات حول الأرقام "
    "والتواريخ مخلوطاً. إذا لم تكن متأكداً من ربط رقم أو تاريخ بحدث معين، "
    "فاذكر ذلك صراحة بدل أن تجزم."
)


class GenerationError(RuntimeError):
    """خطأ مفهوم يُعرض للمستخدم عند فشل توليد الجواب."""


def has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def build_context(results: list[Result]) -> str:
    parts = []
    for i, r in enumerate(results, start=1):
        c = r.chunk
        parts.append(f"[{i}] ({c.source}، ص {c.page})\n{c.text}")
    return "\n\n".join(parts)


def answer(question: str, results: list[Result], client=None) -> str:
    """يولّد جواباً من المقاطع. يمكن تمرير client جاهز (يُستخدم في الاختبارات)."""
    if not results:
        return "لم أجد مقاطع ذات صلة. ارفع مستنداً أولاً."

    if client is None:
        if not has_api_key():
            raise GenerationError("لم يُضبط مفتاح ANTHROPIC_API_KEY. انظر README.")
        client = anthropic.Anthropic()

    try:
        message = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"المقاطع:\n{build_context(results)}\n\nالسؤال: {question}",
                }
            ],
        )
    except anthropic.AuthenticationError as e:
        raise GenerationError("مفتاح API غير صحيح. تأكد من نسخه كاملاً.") from e
    except anthropic.RateLimitError as e:
        raise GenerationError("تجاوزت حد الطلبات. انتظر قليلاً وجرب مرة ثانية.") from e
    except anthropic.APIConnectionError as e:
        raise GenerationError("تعذر الاتصال بالخدمة. تأكد من الإنترنت.") from e
    except anthropic.APIStatusError as e:
        raise GenerationError(f"رفضت الخدمة الطلب ({e.status_code}): {e.message}") from e

    return "".join(b.text for b in message.content if b.type == "text")
