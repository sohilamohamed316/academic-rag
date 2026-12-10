from __future__ import annotations

import hashlib
import hmac
import html
import logging
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from config import ConfigurationError, Settings, get_settings
from health import check_assistant_health, check_provider_health
from ingestion import (
    FileIngestionSummary,
    IngestionError,
    ProgressEvent,
    delete_indexed_file,
    filter_active_records,
    forget_chroma_dir,
    ingest_pdf,
    list_indexed_files,
    load_embedding_model,
    open_collection,
)
from llm import (
    PROVIDER_MODE_GROQ_PRIMARY,
    PROVIDER_MODE_OLLAMA_PRIMARY,
    CloudPolicyDisabledError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    OllamaAdapter,
    build_llm_adapter,
    generate_answer,
    generate_followup_questions,
    generate_suggested_questions,
)

from retriever import (
    RetrievalError,
    RetrievalResult,
    RetrievedChunk,
    load_reranker_model,
    retrieve,
    rewrite_followup_query,
)


logger = logging.getLogger(__name__)

# Settings are loaded lazily in main(), after st.set_page_config():
# get_settings() may probe st.secrets, and Streamlit requires
# set_page_config to be the first command in the script.  A bad .env /
# secret must show a friendly error page, not crash at import.
settings: Settings | None = None
_CONFIG_ERROR: str | None = None
_SETTINGS_LOADED = False


def _load_settings() -> Settings | None:
    global settings, _CONFIG_ERROR, _SETTINGS_LOADED
    if _SETTINGS_LOADED:
        return settings
    _SETTINGS_LOADED = True
    try:
        settings = get_settings()
        _CONFIG_ERROR = None
    except ConfigurationError as exc:
        settings = None
        _CONFIG_ERROR = str(exc)
    except Exception as exc:  # noqa: BLE001 - never traceback before the UI
        logger.exception("Could not load settings")
        settings = None
        _CONFIG_ERROR = f"Configuration could not be loaded: {exc}"
    return settings


_TEXT = {
    "english": {
        "title": "Academic Study Assistant",
        "tagline": "A clear space to learn from your course materials.",
        "step_upload": "1. Upload your files",
        "step_ask": "2. Ask your question",
        "step_sources": "3. Review the sources",
        "start_analysis": "Start analysis",
        "reading": "Reading your file…",
        "preparing": "Getting it ready for questions…",
        "thinking": "Thinking…",
        "files_metric": "Files",
        "pages_metric": "Pages ready",
        "friendly_error": "The assistant is busy right now. Please try again in a moment.",
        "ready_summary": "{files} ready ({pages}).",
        "partial_summary": "{files} only partially indexed — some pages were flagged or skipped (see details below).",
        "failed_summary": "{files} could not be prepared.",
        "upload": "Upload PDF study materials",
        "ocr": "Improve reading of scanned pages",
        "reranker": "Improve the relevance of results",
        "files": "Your files",
        "no_files": "No files have been added yet.",
        "delete": "Remove file",
        "filter": "Study from",
        "all_files": "All files",
        "question": "Ask about your materials",
        "not_found": "Not found in the uploaded materials.",
        "no_matching_files": "No indexed material matches this file filter.",
        "below_threshold": "The available material does not match your question closely enough.",
        "unsupported": "I could not find enough supporting material to answer confidently.",
        "invalid_citations": "Some references could not be verified and were left out.",
        "sources": "Sources",
        "upload_status": "File summary",
        "empty_query": "Enter a question before submitting.",
        "upload_success": "Your files are ready.",
        "upload_partial": "Some files could not be fully prepared. See the file summary below.",
        "empty_upload": "Choose one or more PDF files first.",
        "advanced_options": "More options",
        "top_k": "Number of passages to review",
        "threshold": "Minimum answer relevance",
        "delete_success": "File removed.",
        "assistant_ready": "Your study assistant is ready.",
        "assistant_warming": "Your study assistant is starting. You can upload files while it gets ready.",
        "assistant_model_missing": "The configured Ollama model {model} is not installed. Run `ollama pull {model}` and try again.",
        "config_error": "Configuration error — please fix the setting below and restart the app:",
        "starter_general": "General starter questions (not generated from your files — no answer service was reachable):",
        "flagged_pages": "Flagged pages: {pages}",
        "partial_file": "Partially indexed — some pages were flagged or had no usable text.",
        "pages_chunks": "{pages} · {chunks}",
        "provider_status": "Answer services",
        "provider_mode": "Answer provider mode",
        "provider_mode_ollama": "Ollama primary + Groq standby + Gemini standby",
        "provider_mode_groq": "Groq primary + Gemini standby (no Ollama)",
        "provider_mode_help": "Standby providers are always enabled. The default tries Ollama first, then Groq, then Gemini. Groq-primary mode never calls Ollama; it tries Groq, then Gemini. When a cloud provider answers, the question and relevant excerpts are sent to that provider.",
        "provider_mode_no_cloud": "No Groq/Gemini API key is configured, so Groq-primary mode cannot answer. Configure a cloud key or switch back to Ollama-primary mode.",
        "answered_locally": "Answered locally by Ollama — nothing left this machine.",
        "answered_cloud": "Answered via {provider} (cloud) — the question and relevant excerpts were sent to {provider}.",
        "session_note": "Your files are private to this browser session and are not shared with other visitors. They may be lost when the session or server restarts; abandoned session folders are cleaned up after 7 days.",
        "password_title": "Password required",
        "password_prompt": "Enter the access password to continue.",
        "password_button": "Enter",
        "password_wrong": "Incorrect password. Please try again.",
        "password_locked": "Too many incorrect attempts. Wait {seconds} seconds and try again.",
        "quota_questions": "You have reached this session's question limit ({limit}). Start a new session to continue.",
        "rate_limited": "Too many requests in a short time. Wait {seconds} seconds and try again.",
        "cloud_policy_off": "Cloud providers are disabled by the server policy (ALLOW_CLOUD_FALLBACK=false); Ollama-primary mode stays on this machine.",
        "cloud_policy_off_groq_mode": "Cloud providers are disabled by the server policy (ALLOW_CLOUD_FALLBACK=false), and Ollama is excluded in Groq-primary mode, so this mode cannot answer. Switch to Ollama-primary mode.",
        "progress_file": "File {current} of {total}: {name}",
    },
    "arabic": {
        "title": "مساعد الدراسة الأكاديمية",
        "tagline": "مساحة منظمة للمذاكرة من ملفاتك الدراسية.",
        "step_upload": "١. ارفع ملفاتك",
        "step_ask": "٢. اسأل سؤالك",
        "step_sources": "٣. راجع المصادر",
        "start_analysis": "ابدأ التحليل",
        "reading": "جاري قراءة الملف…",
        "preparing": "جاري تجهيز الملف للأسئلة…",
        "thinking": "جاري التفكير…",
        "files_metric": "الملفات",
        "pages_metric": "الصفحات الجاهزة",
        "friendly_error": "المساعد مشغول حاليًا. حاول تاني بعد لحظات.",
        "ready_summary": "تم تجهيز {files} ({pages}).",
        "partial_summary": "تمت فهرسة {files} جزئيًا فقط — بعض الصفحات بها مشاكل أو تم تخطيها (التفاصيل بالأسفل).",
        "failed_summary": "تعذر تجهيز {files}.",
        "upload": "رفع ملفات PDF دراسية",
        "ocr": "تحسين قراءة الصفحات المصورة",
        "reranker": "تحسين صلة النتائج بالسؤال",
        "files": "ملفاتك",
        "no_files": "لم تتم إضافة ملفات بعد.",
        "delete": "حذف الملف",
        "filter": "المذاكرة من",
        "all_files": "كل الملفات",
        "question": "اسأل عن المواد",
        "not_found": "لم يتم العثور على الإجابة في المواد المرفوعة.",
        "no_matching_files": "لا توجد مواد مفهرسة تطابق عامل تصفية الملفات.",
        "below_threshold": "المادة المتاحة مش مرتبطة بسؤالك بدرجة كافية.",
        "unsupported": "مش لاقي أدلة كفاية في المادة عشان أجاوب بثقة.",
        "invalid_citations": "تم استبعاد بعض المراجع لعدم إمكانية التحقق منها.",
        "sources": "المصادر",
        "upload_status": "ملخص الملفات",
        "empty_query": "أدخل سؤالًا قبل الإرسال.",
        "upload_success": "ملفاتك جاهزة.",
        "upload_partial": "تعذر تجهيز بعض الملفات بالكامل. راجع ملخص الملفات بالأسفل.",
        "empty_upload": "اختر ملف PDF واحدًا أو أكثر أولًا.",
        "advanced_options": "خيارات إضافية",
        "top_k": "عدد الفقرات التي تتم مراجعتها",
        "threshold": "الحد الأدنى لصلة الإجابة بالسؤال",
        "delete_success": "تم حذف الملف.",
        "assistant_ready": "مساعد الدراسة جاهز.",
        "assistant_warming": "مساعد الدراسة بيبدأ التشغيل. تقدر ترفع ملفاتك لحد ما يجهز.",
        "assistant_model_missing": "نموذج Ollama المضبوط {model} مش متثبت. شغّل `ollama pull {model}` وحاول تاني.",
        "config_error": "خطأ في الإعدادات — صلّح الإعداد التالي وأعد تشغيل التطبيق:",
        "starter_general": "أسئلة بداية عامة (مش متولدة من ملفاتك — مفيش خدمة إجابة متاحة حاليًا):",
        "flagged_pages": "صفحات بها مشاكل: {pages}",
        "partial_file": "تمت الفهرسة جزئيًا — بعض الصفحات بها مشاكل أو مفيهاش نص قابل للاستخدام.",
        "pages_chunks": "{pages} · {chunks}",
        "provider_status": "خدمات الإجابة",
        "provider_mode": "وضع مزوّد الإجابة",
        "provider_mode_ollama": "Ollama أساسي + Groq احتياطي + Gemini احتياطي",
        "provider_mode_groq": "Groq أساسي + Gemini احتياطي (بدون Ollama)",
        "provider_mode_help": "المزوّدون الاحتياطيون شغالين دايمًا. الوضع الافتراضي بيجرّب Ollama الأول، وبعده Groq، وبعده Gemini. وضع Groq الأساسي مش بيستدعي Ollama خالص؛ بيجرّب Groq وبعده Gemini. لما مزوّد سحابي يجاوب، السؤال والمقاطع المرتبطة بيه بيتبعتوا للمزوّد ده.",
        "provider_mode_no_cloud": "مفيش مفتاح Groq/Gemini مُعدّ، فوضع Groq الأساسي مش هيقدر يجاوب. عدّ مفتاح سحابي أو ارجع لوضع Ollama الأساسي.",
        "answered_locally": "تمت الإجابة محليًا بواسطة Ollama — لم يغادر أي شيء هذا الجهاز.",
        "answered_cloud": "تمت الإجابة عبر {provider} (سحابي) — تم إرسال السؤال والمقاطع المرتبطة إلى {provider}.",
        "session_note": "ملفاتك خاصة بجلسة المتصفح دي ومش بتتشارك مع زوار تانيين. ممكن تضيع لو الجلسة أو السيرفر اتعاد تشغيله، ومجلدات الجلسات المهجورة بتتنضف بعد 7 أيام.",
        "password_title": "مطلوب كلمة مرور",
        "password_prompt": "ادخل كلمة مرور الوصول عشان تكمل.",
        "password_button": "دخول",
        "password_wrong": "كلمة المرور غير صحيحة. حاول تاني.",
        "password_locked": "محاولات خاطئة كتير. استنى {seconds} ثانية وحاول تاني.",
        "quota_questions": "وصلت لحد الأسئلة في الجلسة دي ({limit}). ابدأ جلسة جديدة عشان تكمل.",
        "rate_limited": "طلبات كتير في وقت قصير. استنى {seconds} ثانية وحاول تاني.",
        "cloud_policy_off": "المزوّدون السحابيون مقفولون بسياسة السيرفر (ALLOW_CLOUD_FALLBACK=false)؛ وضع Ollama الأساسي بيخلي الإجابات على الجهاز ده.",
        "cloud_policy_off_groq_mode": "المزوّدون السحابيون مقفولون بسياسة السيرفر (ALLOW_CLOUD_FALLBACK=false)، وOllama مستبعد في وضع Groq الأساسي، فالوضع ده مش هيقدر يجاوب. بدّل لوضع Ollama الأساسي.",
        "progress_file": "ملف {current} من {total}: {name}",
    },
}

def _count_phrase(language: str, count: int, kind: str) -> str:
    """Count-aware noun phrase ("1 file" / "ملف واحد" / "3 ملفات" / "11 ملفًا").

    Arabic pluralization: 1 singular, 2 dual, 3-10 plural, 11+ singular
    accusative — so summaries never read "تم تجهيز 1 ملفات".
    """
    forms = {
        "english": {
            "files": ("1 file", "{n} files"),
            "pages": ("1 page", "{n} pages"),
            "chunks": ("1 chunk", "{n} chunks"),
        },
        "arabic": {
            "files": ("ملف واحد", "ملفان", "{n} ملفات", "{n} ملفًا"),
            "pages": ("صفحة واحدة", "صفحتان", "{n} صفحات", "{n} صفحة"),
            "chunks": ("مقطع واحد", "مقطعان", "{n} مقاطع", "{n} مقطعًا"),
        },
    }
    if language == "arabic":
        one, two, few, many = forms["arabic"][kind]
        if count == 1:
            return one
        if count == 2:
            return two
        if 3 <= count <= 10:
            return few.format(n=count)
        return many.format(n=count)
    one, other = forms["english"][kind]
    return one if count == 1 else other.format(n=count)


# Localized ingestion outcomes, rendered from the summary's message_code.
# Raw exception text is never shown in the UI (it can contain server paths).
_INGESTION_MESSAGES = {
    "english": {
        "indexed": "Indexed {chunks} from {pages}.",
        "indexed_partial": " {flagged} flagged, {skipped} without indexed text.",
        "already_indexed": "This exact file version is already indexed.",
        "duplicate": "Identical content is already indexed as {other_name}; not duplicating it.",
        "empty_text": "No usable text was found; no chunks were indexed.",
        "too_large": "File exceeds the {limit_mb} MB limit.",
        "not_pdf": "The uploaded file is empty or is not a valid PDF.",
        "encrypted": "This PDF is password-protected. Remove its password and try again.",
        "too_many_pages": "This PDF has {pages} pages; the limit is {limit_pages} pages.",
        "missing_file": "The file could not be found.",
        "unreadable": "The file could not be read. Please try again.",
        "unreadable_upload": "The uploaded file could not be read. Please try again.",
        "save_failed": "The file could not be saved. Please try again.",
        "prepare_failed": "The file could not be prepared. Please check it and try again.",
        "embedding_mismatch": "This index was built with a different embedding model. Use a fresh session/index for the new model, or restore the previous model setting.",
        "embedding_context": "The embedding model {model} accepts at most {max_seq_length} tokens, but chunks are {chunk_max_tokens} tokens. Lower CHUNK_MAX_TOKENS or use a model with a longer context.",
        "quota_files": "This session already holds the maximum of {limit} files. Remove a file first.",
        "quota_size": "This session's upload limit of {limit_mb} MB would be exceeded. Remove a file first.",
        "rate_limited": "Too many uploads in a short time. Wait a minute and try again.",
        "failed": "The file could not be prepared. Please check it and try again.",
    },
    "arabic": {
        "indexed": "تمت فهرسة {chunks} من {pages}.",
        "indexed_partial": " {flagged} بها مشاكل، و{skipped} من غير نص مفهرس.",
        "already_indexed": "نسخة الملف دي مفهرسة بالفعل.",
        "duplicate": "المحتوى نفسه مفهرس بالفعل باسم {other_name}؛ لن يتم تكراره.",
        "empty_text": "لم يتم العثور على نص قابل للاستخدام؛ لم تتم فهرسة أي مقاطع.",
        "too_large": "الملف أكبر من الحد المسموح ({limit_mb} ميجابايت).",
        "not_pdf": "الملف المرفوع فارغ أو ليس ملف PDF صالحًا.",
        "encrypted": "ملف PDF ده محمي بكلمة مرور. شيل كلمة المرور وحاول تاني.",
        "too_many_pages": "ملف PDF ده فيه {pages} صفحة؛ الحد المسموح {limit_pages} صفحة.",
        "missing_file": "تعذر العثور على الملف.",
        "unreadable": "تعذرت قراءة الملف. حاول مرة أخرى.",
        "unreadable_upload": "تعذرت قراءة الملف المرفوع. حاول مرة أخرى.",
        "save_failed": "تعذر حفظ الملف. حاول مرة أخرى.",
        "prepare_failed": "تعذر تجهيز الملف. راجعه وحاول مرة أخرى.",
        "embedding_mismatch": "الفهرس ده اتبنى بنموذج تضمين مختلف. استخدم جلسة/فهرس جديد للنموذج الجديد، أو ارجع لإعداد النموذج السابق.",
        "embedding_context": "نموذج التضمين {model} يقبل {max_seq_length} توكن كحد أقصى، لكن المقاطع {chunk_max_tokens} توكن. قلّل CHUNK_MAX_TOKENS أو استخدم نموذجًا بسياق أطول.",
        "quota_files": "الجلسة دي فيها الحد الأقصى من الملفات ({limit}). احذف ملف الأول.",
        "quota_size": "الملف ده هيعدي حد الرفع في الجلسة ({limit_mb} ميجابايت). احذف ملف الأول.",
        "rate_limited": "رفع ملفات كتير في وقت قصير. استنى دقيقة وحاول تاني.",
        "failed": "تعذر تجهيز الملف. راجعه وحاول مرة أخرى.",
    },
}


def _ingestion_message(
    code: str, params: dict[str, Any] | None, language: str
) -> str:
    """Localized ingestion outcome from its code (never raw exception text)."""
    templates = _INGESTION_MESSAGES.get(language, _INGESTION_MESSAGES["english"])
    values = dict(params or {})
    if code == "indexed":
        message = templates["indexed"].format(
            chunks=_count_phrase(language, int(values.get("chunks", 0)), "chunks"),
            pages=_count_phrase(language, int(values.get("pages", 0)), "pages"),
        )
        if values.get("partial"):
            message += templates["indexed_partial"].format(
                flagged=_count_phrase(
                    language, int(values.get("flagged", 0)), "pages"
                ),
                skipped=_count_phrase(
                    language, int(values.get("skipped", 0)), "pages"
                ),
            )
        return message
    template = templates.get(code) or templates["failed"]
    try:
        return template.format(**values)
    except (KeyError, IndexError, ValueError):
        return templates["failed"]


def _provider_badge(provider: str | None, text: dict[str, str]) -> str | None:
    """Where the answer came from, so cloud fallback is never invisible."""
    if not provider:
        return None
    if provider == "ollama":
        return text["answered_locally"]
    return text["answered_cloud"].format(provider=provider.capitalize())


# ---------------------------------------------------------------------------
# Access gate, quotas, rate limits (deployment hardening)
# ---------------------------------------------------------------------------
# Optional shared-password gate (APP_PASSWORD) plus per-session quotas and
# simple sliding-window rate limits.  This is a speed bump for a small
# shared deployment, NOT real multi-user auth: sessions are ephemeral and
# there are no accounts.  A public multi-user deployment still needs SSO /
# a reverse proxy with auth and persistent storage (see README).


def _password_matches(configured: str | None, supplied: str | None) -> bool:
    """Constant-time password comparison; no configured password = open."""
    if not configured:
        return True
    if not supplied:
        return False
    return hmac.compare_digest(
        configured.encode("utf-8"), supplied.encode("utf-8")
    )


def _rate_limit_wait(
    events: list[float], limit_per_minute: int, now: float
) -> float:
    """Seconds to wait before another event is allowed (0 = allowed now).

    ``events`` is the session's list of past event timestamps (pruned in
    place to the trailing 60 s window).  A limit of 0 means unlimited.
    """
    cutoff = now - 60.0
    events[:] = [stamp for stamp in events if stamp > cutoff]
    if limit_per_minute <= 0 or len(events) < limit_per_minute:
        return 0.0
    return max(0.0, events[0] + 60.0 - now)


def _upload_quota_refusal(
    *,
    existing_files: int,
    existing_bytes: int,
    incoming_bytes: int,
    is_new_file: bool,
    max_files: int,
    max_upload_mb: int,
) -> str | None:
    """Refusal message_code if accepting this upload breaks a quota.

    Re-uploading an already-indexed file (``is_new_file`` False) never
    counts against the file quota; its bytes are already on disk, so it
    does not count against the size quota either.  0 = unlimited.
    """
    if is_new_file and max_files > 0 and existing_files >= max_files:
        return "quota_files"
    if (
        is_new_file
        and max_upload_mb > 0
        and existing_bytes + incoming_bytes > max_upload_mb * 1024 * 1024
    ):
        return "quota_size"
    return None


def _password_gate(config: Settings, text: dict[str, str]) -> bool:
    """Render the shared-password gate; True when the session may proceed."""
    configured = getattr(config, "app_password", None)
    if not configured or st.session_state.get("authenticated"):
        return True
    st.subheader(text["password_title"])
    locked_until = float(st.session_state.get("password_locked_until", 0.0))
    now = time.time()
    if now < locked_until:
        st.error(
            text["password_locked"].format(
                seconds=max(1, int(locked_until - now + 0.999))
            )
        )
        return False
    supplied = st.text_input(
        text["password_prompt"], type="password", key="password_input"
    )
    if st.button(text["password_button"], type="primary"):
        if _password_matches(configured, supplied):
            st.session_state["authenticated"] = True
            st.session_state["password_failures"] = 0
            st.rerun()
        failures = int(st.session_state.get("password_failures", 0)) + 1
        st.session_state["password_failures"] = failures
        # Per-session throttle only (a fresh session resets it) — real
        # brute-force protection belongs at the reverse proxy.
        if failures >= 5:
            st.session_state["password_locked_until"] = now + 60.0
            st.session_state["password_failures"] = 0
            st.error(text["password_locked"].format(seconds=60))
        else:
            st.error(text["password_wrong"])
    return False


_PROVIDER_STATUS_LABELS = {
    "english": {
        "ready": "ready",
        "configured": "configured",
        "not_configured": "not configured",
        "model_missing": "model missing",
        "unauthorized": "key rejected",
        "offline": "offline",
        "unused": "unused",
    },
    "arabic": {
        "ready": "جاهز",
        "configured": "مُعدّ",
        "not_configured": "مش مُعدّ",
        "model_missing": "النموذج ناقص",
        "unauthorized": "المفتاح مرفوض",
        "offline": "غير متاح",
        "unused": "غير مستخدم",
    },
}


def _model_missing_message(text: dict[str, str], model: str) -> str:
    """Exact recovery command for a missing Ollama model."""
    return text["assistant_model_missing"].format(model=model)


# ---------------------------------------------------------------------------
# Per-session isolation
# ---------------------------------------------------------------------------
# Every Streamlit session gets its own upload directory, Chroma directory and
# collection name under <data_dir>/sessions/<session-id>/.  One session can
# therefore never list, query, or delete another session's files, even on a
# shared deployment.  Sessions are ephemeral by design: a new browser session
# starts empty, and nothing here is a durable multi-user store (see README).


@dataclass(frozen=True)
class SessionNamespace:
    session_id: str
    upload_dir: Path
    chroma_dir: Path
    collection_name: str


_SESSION_ID_RE = re.compile(r"^[a-f0-9]{32}$")


def _session_paths(data_dir: Path, session_id: str) -> SessionNamespace:
    """Pure path/collection derivation for one session (unit-testable)."""
    if not _SESSION_ID_RE.fullmatch(session_id):
        raise ValueError("Invalid session id.")
    base = Path(data_dir) / "sessions" / session_id
    return SessionNamespace(
        session_id=session_id,
        upload_dir=base / "uploads",
        chroma_dir=base / "chroma",
        # Chroma collection names: 3-63 chars, [A-Za-z0-9_-].
        collection_name=f"session_{session_id}",
    )


# Abandoned session folders are removed after this many days.  Cleanup
# runs once per process, skips every session active in this process, and
# only touches directories whose name is a session id.
_SESSION_RETENTION_DAYS = 7
_ACTIVE_SESSION_IDS: set[str] = set()
_CLEANUP_DONE = False
_CLEANUP_LOCK = threading.Lock()


def _cleanup_stale_sessions(
    data_dir: Path,
    *,
    max_age_days: float = _SESSION_RETENTION_DAYS,
    active_session_ids: set[str] | None = None,
    now: float | None = None,
) -> int:
    """Delete abandoned session folders older than the retention window.

    Safe by construction: only ``<data_dir>/sessions/<32-hex-id>`` folders
    are considered, sessions active in this process are never deleted,
    and failures are logged and skipped.  Returns how many were removed.
    """
    sessions_root = Path(data_dir) / "sessions"
    if not sessions_root.is_dir():
        return 0
    active = _ACTIVE_SESSION_IDS if active_session_ids is None else active_session_ids
    cutoff = (time.time() if now is None else now) - max_age_days * 86400
    removed = 0
    try:
        entries = list(sessions_root.iterdir())
    except OSError:
        logger.exception("Could not list session folders for cleanup")
        return 0
    for entry in entries:
        if not _SESSION_ID_RE.fullmatch(entry.name) or entry.name in active:
            continue
        try:
            if not entry.is_dir() or entry.stat().st_mtime >= cutoff:
                continue
        except OSError:
            continue
        try:
            forget_chroma_dir(entry / "chroma")
            shutil.rmtree(entry)
            removed += 1
        except OSError:
            logger.exception("Could not remove stale session %s", entry.name)
    if removed:
        logger.info("Removed %d stale session folder(s)", removed)
    return removed


def _session_namespace(config: Settings) -> SessionNamespace:
    global _CLEANUP_DONE
    session_id = st.session_state.get("session_namespace_id")
    if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
        session_id = uuid.uuid4().hex
        st.session_state["session_namespace_id"] = session_id
    _ACTIVE_SESSION_IDS.add(session_id)
    namespace = _session_paths(config.data_dir, session_id)
    namespace.upload_dir.mkdir(parents=True, exist_ok=True)
    namespace.chroma_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Keep the folder's mtime fresh so active sessions never look stale.
        os.utime(namespace.upload_dir.parent, None)
    except OSError:
        pass
    with _CLEANUP_LOCK:
        should_clean = not _CLEANUP_DONE
        _CLEANUP_DONE = True
    if should_clean:
        _cleanup_stale_sessions(config.data_dir)
    return namespace


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def _delete_indexed_file_and_pdf(
    source_path: str,
    config: Settings,
    namespace: SessionNamespace,
) -> bool:
    """Delete index rows *and* the PDF on disk, session-scoped only.

    Refuses (returns False) when the path is outside this session's upload
    directory, so a tampered/foreign path can never delete another
    session's file or an arbitrary file on disk.
    """
    target = Path(source_path)
    if not _is_within(target, namespace.upload_dir):
        logger.warning("Refused to delete file outside session uploads: %s", target.name)
        return False
    delete_indexed_file(
        str(target.resolve()),
        config,
        collection_name=namespace.collection_name,
        chroma_dir=namespace.chroma_dir,
    )
    try:
        target.resolve().unlink(missing_ok=True)
    except OSError:
        logger.exception("Index rows deleted but PDF could not be unlinked")
        raise
    return True


# ---------------------------------------------------------------------------
# Cached resources / health
# ---------------------------------------------------------------------------
# Cache keys deliberately contain only non-secret settings (URLs, model
# names, numbers, "is a key configured" booleans) — never API key material.


def _provider_health(config: Settings) -> dict[str, str]:
    """Provider statuses; never raises, falls back to Ollama-only health."""
    try:
        result = check_provider_health(config)
        if isinstance(result, dict) and result:
            return {str(k): str(v) for k, v in result.items()}
    except Exception:  # noqa: BLE001 - health must never break the UI
        logger.exception("Provider health check failed")
    try:
        status = check_assistant_health(
            config.ollama_base_url,
            config.ollama_model,
            api_key=getattr(config, "ollama_api_key", None),
        )
    except Exception:  # noqa: BLE001
        logger.exception("Assistant health check failed")
        status = "offline"
    return {"ollama": status}


@st.cache_data(ttl=45, show_spinner=False)
def _cached_provider_health(
    base_url: str,
    model_name: str,
    groq_configured: bool,
    gemini_configured: bool,
    groq_model: str,
    gemini_model: str,
) -> dict[str, str]:
    # Arguments are the cache key (non-secret); the live settings object
    # supplies any keys to the health check itself.
    assert settings is not None
    return _provider_health(settings)


def _selected_provider_mode() -> str:
    mode = str(
        st.session_state.get("provider_mode", PROVIDER_MODE_OLLAMA_PRIMARY)
    )
    return (
        mode
        if mode in {PROVIDER_MODE_OLLAMA_PRIMARY, PROVIDER_MODE_GROQ_PRIMARY}
        else PROVIDER_MODE_OLLAMA_PRIMARY
    )


def _any_provider_ready(
    health: dict[str, str], provider_mode: str | None = None
) -> bool:
    mode = provider_mode or _selected_provider_mode()
    relevant = (
        ("groq", "gemini")
        if mode == PROVIDER_MODE_GROQ_PRIMARY
        else ("ollama", "groq", "gemini")
    )
    return any(
        health.get(name) in {"ready", "configured"} for name in relevant
    )


def _display_health(
    health: dict[str, str], provider_mode: str
) -> dict[str, str]:
    display = dict(health)
    if provider_mode == PROVIDER_MODE_GROQ_PRIMARY:
        display["ollama"] = "unused"
    return display


@st.cache_resource(show_spinner=False)
def _embedding_model(model_name: str, device: str, chunk_max_tokens: int) -> Any:
    return load_embedding_model(model_name, device, chunk_max_tokens)


@st.cache_resource(show_spinner=False)
def _cross_encoder(model_name: str) -> Any:
    return load_reranker_model(model_name)


@st.cache_resource(show_spinner=False)
def _llm_adapter(
    base_url: str,
    model_name: str,
    timeout_seconds: float,
    max_retries: int,
    num_predict: int,
    num_ctx: int,
    groq_configured: bool,
    gemini_configured: bool,
    groq_model: str,
    gemini_model: str,
    provider_mode: str,
    ollama_known_offline: bool,
) -> Any:
    """Provider-chain adapter for the selected mode from settings."""
    assert settings is not None
    return build_llm_adapter(
        settings,
        # Standbys are always enabled in the UI; only the server-side
        # ALLOW_CLOUD_FALLBACK=false policy can disable cloud providers.
        allow_cloud_fallback=True,
        ollama_known_offline=ollama_known_offline,
        provider_mode=provider_mode,
    )


@st.cache_resource(show_spinner=False)
def _suggestion_adapter(
    base_url: str,
    model_name: str,
    num_ctx: int,
    groq_configured: bool,
    gemini_configured: bool,
    groq_model: str,
    gemini_model: str,
    provider_mode: str,
    ollama_known_offline: bool,
) -> Any:
    """Short-timeout adapter for starter/follow-up questions.

    Suggestion generation must never block the UI for the full answer
    timeout (180 s by default) per file, so it gets a capped timeout and no
    retries.  The fallback chain still applies through generate().
    """
    assert settings is not None
    timeout = min(20.0, float(settings.ollama_timeout_seconds))
    return OllamaAdapter(
        settings=settings,
        timeout_seconds=timeout,
        max_retries=0,
        num_predict=min(300, int(settings.ollama_num_predict)),
        allow_cloud_fallback=True,
        ollama_known_offline=ollama_known_offline,
        provider_mode=provider_mode,
    )


def _adapter_for(
    config: Settings,
    *,
    suggestion: bool = False,
    health: dict[str, str] | None = None,
) -> Any:
    groq_configured = bool(getattr(config, "groq_api_key", None))
    gemini_configured = bool(getattr(config, "gemini_api_key", None))
    groq_model = str(getattr(config, "groq_model", "openai/gpt-oss-120b"))
    gemini_model = str(getattr(config, "gemini_model", "gemini-3.6-flash"))
    num_ctx = int(getattr(config, "ollama_num_ctx", 8192))
    # The only UI control is the provider-mode selector. Standbys are
    # always enabled; ALLOW_CLOUD_FALLBACK=false remains an admin/server
    # policy enforced inside llm.py, not a per-session opt-in.
    provider_mode = _selected_provider_mode()
    # If the latest health check already knows Ollama is down (or its model
    # is missing), skip the full local timeout and go straight to standby.
    ollama_known_offline = bool(
        health and health.get("ollama") in {"offline", "model_missing"}
    )
    if suggestion:
        return _suggestion_adapter(
            config.ollama_base_url,
            config.ollama_model,
            num_ctx,
            groq_configured,
            gemini_configured,
            groq_model,
            gemini_model,
            provider_mode,
            ollama_known_offline,
        )
    return _llm_adapter(
        config.ollama_base_url,
        config.ollama_model,
        float(config.ollama_timeout_seconds),
        int(config.ollama_max_retries),
        int(config.ollama_num_predict),
        num_ctx,
        groq_configured,
        gemini_configured,
        groq_model,
        gemini_model,
        provider_mode,
        ollama_known_offline,
    )


def _session_collection(config: Settings, namespace: SessionNamespace) -> Any:
    """This session's Chroma collection via ingestion's shared client.

    The app must not create its own PersistentClient; routing through
    ingestion.open_collection keeps one client per directory and the
    cosine-space check.  retriever.retrieve() accepts a collection object,
    so the per-session collection is passed explicitly there.
    """
    return open_collection(
        config,
        collection_name=namespace.collection_name,
        chroma_dir=namespace.chroma_dir,
    )


# ---------------------------------------------------------------------------
# Filename handling (Arabic names must not collide)
# ---------------------------------------------------------------------------

_WINDOWS_RESERVED = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _safe_filename(filename: str) -> str:
    """Unicode-preserving sanitization: Arabic (and other) letters survive.

    Path separators, control/format characters (including bidi overrides
    that could spoof a name) and filesystem-hostile punctuation become
    ``_``; letters/digits in any script, spaces, dots, dashes, underscores
    and parentheses are kept.  ``محاضرة الجبر.pdf`` and
    ``محاضرة الهندسة.pdf`` therefore stay distinct.
    """
    basename = filename.replace("\\", "/").split("/")[-1]
    basename = unicodedata.normalize("NFC", basename)
    cleaned_chars: list[str] = []
    for char in basename:
        category = unicodedata.category(char)
        if char.isalnum() or char in "._- ()":
            cleaned_chars.append(char)
        elif category.startswith("M"):  # combining marks (Arabic diacritics)
            cleaned_chars.append(char)
        else:
            cleaned_chars.append("_")
    cleaned = re.sub(r"_+", "_", "".join(cleaned_chars)).strip(" .")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return "uploaded.pdf"
    path = Path(cleaned)
    stem, suffix = path.stem.strip(" ."), path.suffix
    if suffix.casefold() != ".pdf":
        # Uploads are PDFs; normalize a missing/foreign suffix so the stored
        # name always ends in .pdf (stem keeps any inner dots).
        stem = cleaned.strip(" .")
        suffix = ".pdf"
    if not stem:
        stem = "uploaded"
    if stem.casefold() in _WINDOWS_RESERVED:
        stem = f"_{stem}"
    max_stem = 120 - len(suffix)
    if len(stem) > max_stem:
        stem = stem[:max_stem].rstrip(" .") or "uploaded"
    return f"{stem}{suffix}"


def _display_name(safe_name: str, digest: str) -> str:
    """Hash-suffixed display identity, used only when names collide.

    Two different files that share a name (``lecture.pdf`` twice, or the
    same Arabic title) coexist as ``lecture [a1b2c3d4].pdf`` /
    ``lecture [e5f6a7b8].pdf``; a uniquely named file keeps its plain
    name.  Nothing is ever deleted by display name alone.
    """
    path = Path(safe_name)
    return f"{path.stem} [{digest[:8]}]{path.suffix}"


_HASH_SUFFIX_RE = re.compile(r" \[[0-9a-f]{8}\](\.[^.]+)$")


def _visible_file_labels(files: list[dict[str, Any]]) -> dict[str, str]:
    """Sidebar/filter labels with the hash suffix hidden when unambiguous.

    Files indexed before the suffix became conditional (or after a
    same-named file was deleted) should not keep showing ``[a1b2c3d4]``
    when no other file shares their base name.
    """
    bases: dict[str, int] = {}
    for item in files:
        base = _HASH_SUFFIX_RE.sub(r"\1", str(item["source_file"]))
        bases[base.casefold()] = bases.get(base.casefold(), 0) + 1
    labels: dict[str, str] = {}
    for item in files:
        name = str(item["source_file"])
        base = _HASH_SUFFIX_RE.sub(r"\1", name)
        labels[str(item["source_path"])] = (
            base if bases.get(base.casefold(), 0) == 1 else name
        )
    return labels


def _unique_filename(filename: str, used_names: set[str]) -> str:
    path = Path(filename)
    candidate = filename
    suffix = 2
    while candidate.casefold() in used_names:
        candidate = f"{path.stem} ({suffix}){path.suffix}"
        suffix += 1
    used_names.add(candidate.casefold())
    return candidate


# ---------------------------------------------------------------------------
# Markdown sanitization
# ---------------------------------------------------------------------------
# Document snippets, source labels and answers are untrusted text.  Raw HTML
# is escaped and Markdown image/link syntax is neutralized so a malicious
# PDF cannot make the student's browser load tracker images or follow
# planted links.  Ordinary formatting (bold, lists, headings) in answers is
# preserved; snippets/labels use plain=True and render as literal text.

_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_IMAGE_REF_RE = re.compile(r"!\[([^\]]*)\]\[[^\]]*\]")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_LINK_REF_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_LINK_DEF_RE = re.compile(r"^[ \t]{0,3}\[[^\]]+\]:\s*\S+.*$", re.MULTILINE)
_AUTOLINK_RE = re.compile(r"<((?:https?|data|javascript):[^>\s]+)>", re.IGNORECASE)
_BARE_URL_RE = re.compile(r"\b(https?)://", re.IGNORECASE)
_PLAIN_ESCAPE_RE = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~])")


def _sanitize_markdown(value: str, *, plain: bool = False) -> str:
    text = str(value)
    # Reference-style link definitions can smuggle URLs; drop the lines.
    text = _LINK_DEF_RE.sub("", text)
    # Images become their alt text (never loaded); links keep only label.
    text = _IMAGE_RE.sub(lambda m: m.group(1), text)
    text = _IMAGE_REF_RE.sub(lambda m: m.group(1), text)
    text = _LINK_RE.sub(lambda m: m.group(1), text)
    text = _LINK_REF_RE.sub(lambda m: m.group(1), text)
    # Autolinks and bare URLs are defanged so nothing auto-loads/clicks.
    text = _AUTOLINK_RE.sub(lambda m: m.group(1), text)
    text = _BARE_URL_RE.sub(lambda m: f"{m.group(1)}[://]", text)
    # Escape raw HTML (<img onerror=...>, <script>, ...).  Markdown syntax
    # does not use <, > or &, so answer formatting survives.
    text = html.escape(text, quote=False)
    if plain:
        text = _PLAIN_ESCAPE_RE.sub(r"\\\1", text)
    return text


# ---------------------------------------------------------------------------
# Question chips (rendered once per run, stable unique keys)
# ---------------------------------------------------------------------------


def _unique_questions(questions: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for question in questions:
        cleaned = " ".join(str(question).split()).strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique


def _chip_key(key_prefix: str, index: int, question: str) -> str:
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:8]
    return f"{key_prefix}_{index}_{digest}"


def _render_question_chips(questions: list[str], key_prefix: str) -> None:
    """Render chips once.  Callers must not render the same group twice in
    one run (after answering/ingesting they st.rerun() instead), and keys
    are stable across reruns so clicks register, while the index keeps
    identical fallback questions from colliding."""
    unique = _unique_questions(questions)
    if not unique:
        return
    columns = st.columns(min(len(unique), 5))
    for index, question in enumerate(unique):
        with columns[index % len(columns)]:
            if st.button(question, key=_chip_key(key_prefix, index, question)):
                st.session_state["pending_question"] = question
                st.rerun()


class _UnavailableAdapter:
    """Raises instantly so llm.py returns its generic fallback questions
    without any network call when no provider is reachable."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        raise RuntimeError("Question generation is unavailable.")


# ---------------------------------------------------------------------------
# Direction-aware rendering
# ---------------------------------------------------------------------------


def _message_direction(value: str, fallback_language: str) -> str:
    """Direction follows the message's own language, not the UI language."""
    arabic = sum(1 for ch in value if "\u0600" <= ch <= "\u06ff" and ch.isalpha())
    latin = sum(1 for ch in value if ch.isascii() and ch.isalpha())
    if arabic == 0 and latin == 0:
        return "rtl" if fallback_language == "arabic" else "ltr"
    return "rtl" if arabic >= latin else "ltr"


def _render_directional_text(
    value: str, language: str, *, plain: bool = False
) -> None:
    text_segments = re.split(r"(```[\s\S]*?```)", str(value))
    for segment in text_segments:
        if not segment:
            continue
        if segment.startswith("```") and segment.endswith("```") and len(segment) > 6:
            code = segment[3:-3]
            first_line, separator, body = code.partition("\n")
            language_hint = (
                first_line.strip()
                if separator and " " not in first_line and first_line.strip()
                else ""
            )
            st.code(body if language_hint else code, language=language_hint or None)
            continue
        direction = _message_direction(segment, language)
        alignment = "right" if direction == "rtl" else "left"
        sanitized = _sanitize_markdown(segment, plain=plain)
        # Sanitized text contains no raw HTML, so the direction wrapper is
        # safe with unsafe_allow_html.
        st.markdown(
            f'<div dir="{direction}" style="text-align:{alignment}">\n\n'
            f"{sanitized}\n\n</div>",
            unsafe_allow_html=True,
        )


def _direction_css(rtl: bool) -> str:
    direction = "rtl" if rtl else "ltr"
    alignment = "right" if rtl else "left"
    # No Google Fonts @import: it needs internet and leaks the
    # visitor's IP.  System stacks render Arabic well on all platforms.
    return f"""
    <style>
    :root {{ --page:#F7F4EC; --card:#FFFFFF; --border:#E3DDCF; --navy:#1F3A5F; --navy-hover:#2B4F80; --teal:#2F7D6B; --gold:#C9A227; --ink:#1E2430; --muted:#5B6475; }}
    .stApp {{ background:var(--page); color:var(--ink); direction: {direction}; text-align:{alignment};
      font-family:"Segoe UI", Tahoma, "Noto Kufi Arabic", "Helvetica Neue", Arial, sans-serif; }}
    [data-testid="stHeader"] {{ background:transparent; }}
    [data-testid="stMainBlockContainer"] {{ max-width:1120px; padding-top:1.7rem; padding-bottom:4rem; }}
    [data-testid="stSidebar"] {{ background:#F0EDE4; border-inline-end:1px solid var(--border); }}
    [data-testid="stSidebar"] > div {{ padding-top:1.4rem; }}
    h1,h2,h3 {{ color:var(--navy) !important; letter-spacing:-.02em; }}
    p,label,[data-testid="stCaptionContainer"] {{ color:var(--muted); }}
    .hero-card {{ padding:2rem 2.1rem; margin:0 0 1.3rem; border:1px solid var(--border); border-radius:20px; background:var(--card); box-shadow:0 8px 28px rgba(31,58,95,.07); text-align:{alignment}; }}
    .hero-kicker {{ color:var(--teal); font-size:.82rem; font-weight:700; margin-bottom:.8rem; }}
    .hero-title {{ color:var(--navy); font-size:clamp(1.8rem,4vw,2.5rem); font-weight:750; line-height:1.25; margin-bottom:.5rem; }}
    .hero-subtitle {{ color:var(--muted); font-size:1rem; }}
    [data-testid="stMetric"] {{ background:var(--card); border:1px solid var(--border); padding:.9rem 1rem; border-radius:14px; box-shadow:0 4px 16px rgba(31,58,95,.04); }}
    [data-testid="stMetricLabel"] p {{ color:var(--muted) !important; }}
    [data-testid="stMetricValue"] {{ color:var(--navy) !important; font-weight:700; }}
    [data-testid="stFileUploader"] {{ background:var(--card); border:1px dashed #A9B3C0; border-radius:16px; padding:.5rem; }}
    .stButton > button {{ border:1px solid var(--navy); border-radius:10px; background:var(--navy); color:#fff; font-weight:650; min-height:2.6rem; }}
    .stButton > button:hover {{ border-color:var(--navy-hover); background:var(--navy-hover); color:#fff; }}
    [data-testid="stExpander"] {{ border:1px solid var(--border); border-radius:12px; background:var(--card); }}
    [data-testid="stChatMessage"] {{ border:1px solid var(--border); border-radius:15px; background:var(--card); padding:1rem; }}
    [data-testid="stChatInput"] {{ border:1px solid #B9C1CC; border-radius:13px; background:#fff; }}
    [data-baseweb="select"] > div,[data-baseweb="input"] > div {{ border-color:#B9C1CC; background:#fff; border-radius:9px; }}
    pre,code,.stCode {{ direction:ltr !important; text-align:left !important; }}
    :focus-visible {{ outline:3px solid var(--gold) !important; outline-offset:2px; }}
    @media(max-width:700px) {{ [data-testid="stMainBlockContainer"] {{ padding:1rem .8rem 3rem; }} .hero-card {{ padding:1.35rem; }} }}
    </style>
    """


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------


def _resolve_language(
    label: str | None, previous: str | None, default: str
) -> str:
    """UI language from the segmented control.

    Clicking the already-selected segment makes segmented_control return
    None; that must keep the current language, not flip to English.
    """
    if label in {"العربية", "Arabic"}:
        return "arabic"
    if label in {"الإنجليزية", "English"}:
        return "english"
    if previous in {"arabic", "english"}:
        return previous
    return default if default in {"arabic", "english"} else "arabic"


def main() -> None:
    # Page config first (Streamlit requirement); settings load after it.
    ui_language = (
        "english"
        if os.getenv("UI_LANGUAGE", "").strip().lower() == "english"
        else "arabic"
    )
    st.set_page_config(
        page_title="مساعد الدراسة الأكاديمية" if ui_language == "arabic" else "Academic Study Assistant",
        page_icon="📚",
        layout="wide",
    )
    config = _load_settings()
    if config is None:
        # Friendly configuration error page instead of a traceback.
        text = _TEXT[ui_language]
        st.error(text["config_error"])
        st.code(_CONFIG_ERROR or "Unknown configuration error.", language=None)
        st.stop()
        return
    # Optional shared-password gate (APP_PASSWORD).  Checked before any
    # session namespace/files are created; unset = no gate (local use).
    if not _password_gate(config, _TEXT[config.ui_language]):
        st.stop()
        return
    namespace = _session_namespace(config)

    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("ingestion_rows", [])
    st.session_state.setdefault("suggested_questions_by_hash", {})
    st.session_state.setdefault("suggested_questions", [])
    st.session_state.setdefault("suggested_grounded", False)
    st.session_state.setdefault("followup_questions", [])
    st.session_state.setdefault("uploader_epoch", 0)
    st.session_state.setdefault("flash_messages", [])

    language_options = ["الإنجليزية", "العربية"] if config.ui_language == "arabic" else ["English", "Arabic"]
    language_label = st.sidebar.segmented_control(
        "اللغة" if config.ui_language == "arabic" else "Language",
        options=language_options,
        default=language_options[1] if config.ui_language == "arabic" else language_options[0],
        key="language_toggle",
        label_visibility="collapsed",
    )
    language = _resolve_language(
        language_label,
        st.session_state.get("ui_language"),
        config.ui_language,
    )
    st.session_state["ui_language"] = language
    text = _TEXT[language]

    cloud_configured = bool(
        getattr(config, "groq_api_key", None)
        or getattr(config, "gemini_api_key", None)
    )
    # The mode selector is the only provider UI control. Standbys are
    # always enabled; ALLOW_CLOUD_FALLBACK=false is an admin/server policy
    # only and still wins inside llm.py in both modes.
    cloud_policy_allowed = bool(getattr(config, "allow_cloud_fallback", True))
    if st.session_state.get("provider_mode") not in {
        PROVIDER_MODE_OLLAMA_PRIMARY,
        PROVIDER_MODE_GROQ_PRIMARY,
    }:
        st.session_state["provider_mode"] = PROVIDER_MODE_OLLAMA_PRIMARY
    provider_mode_labels = {
        PROVIDER_MODE_OLLAMA_PRIMARY: text["provider_mode_ollama"],
        PROVIDER_MODE_GROQ_PRIMARY: text["provider_mode_groq"],
    }
    st.sidebar.radio(
        text["provider_mode"],
        options=[PROVIDER_MODE_OLLAMA_PRIMARY, PROVIDER_MODE_GROQ_PRIMARY],
        format_func=lambda mode: provider_mode_labels[mode],
        key="provider_mode",
        help=text["provider_mode_help"],
    )
    provider_mode = _selected_provider_mode()
    if not cloud_policy_allowed:
        st.sidebar.caption(
            text["cloud_policy_off_groq_mode"]
            if provider_mode == PROVIDER_MODE_GROQ_PRIMARY
            else text["cloud_policy_off"]
        )
    elif provider_mode == PROVIDER_MODE_GROQ_PRIMARY and not cloud_configured:
        st.sidebar.caption(text["provider_mode_no_cloud"])

    health = _cached_provider_health(
        config.ollama_base_url,
        config.ollama_model,
        bool(getattr(config, "groq_api_key", None)),
        bool(getattr(config, "gemini_api_key", None)),
        str(getattr(config, "groq_model", "openai/gpt-oss-120b")),
        str(getattr(config, "gemini_model", "gemini-3.6-flash")),
    )
    if _any_provider_ready(health, provider_mode):
        st.success(text["assistant_ready"])
    if (
        provider_mode == PROVIDER_MODE_OLLAMA_PRIMARY
        and health.get("ollama") == "model_missing"
    ):
        st.info(_model_missing_message(text, config.ollama_model))
    elif not _any_provider_ready(health, provider_mode):
        st.info(text["assistant_warming"])
    # Ollama is excluded in Groq-primary mode; do not present its health
    # as a problem the user needs to fix.
    display_health = _display_health(health, provider_mode)
    labels = _PROVIDER_STATUS_LABELS[language]
    st.sidebar.caption(
        text["provider_status"]
        + ": "
        + " · ".join(
            f"{name} ({labels.get(status, status)})"
            for name, status in display_health.items()
        )
    )
    st.sidebar.caption(text["session_note"])

    is_rtl_ui = language == "arabic"
    st.markdown(_direction_css(is_rtl_ui), unsafe_allow_html=True)
    st.markdown(
        f"""<section class="hero-card" dir="{'rtl' if is_rtl_ui else 'ltr'}">
          <div class="hero-kicker">📚 {html.escape(text['step_upload'])}　·　{html.escape(text['step_ask'])}　·　{html.escape(text['step_sources'])}</div>
          <div class="hero-title">{html.escape(text['title'])}</div>
          <div class="hero-subtitle">{html.escape(text['tagline'])}</div>
        </section>""",
        unsafe_allow_html=True,
    )

    for kind, message in st.session_state.pop("flash_messages", []):
        getattr(st, kind, st.info)(message)

    enable_reranker, top_k, threshold = _render_upload_panel(
        text, config, namespace, language, health
    )
    if st.session_state.get("suggested_questions"):
        if not st.session_state.get("suggested_grounded"):
            st.caption(text["starter_general"])
        _render_question_chips(
            st.session_state["suggested_questions"], "starter_questions"
        )
    files = _render_indexed_files(text, config, namespace)
    # Distinct indexed pages per file (list_indexed_files now reports them).
    total_pages = sum(
        len(item.get("page_numbers") or []) or int(item.get("pages", 0))
        for item in files
    )
    metrics = st.columns(2)
    with metrics[0]:
        st.metric(text["files_metric"], len(files))
    with metrics[1]:
        st.metric(text["pages_metric"], total_pages)
    st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)
    _render_ingestion_summary(text, language)
    _render_chat(
        language,
        text,
        config,
        namespace,
        files,
        health,
        enable_reranker=enable_reranker,
        top_k=top_k,
        threshold=threshold,
    )


def _render_upload_panel(
    text: dict[str, str],
    config: Settings,
    namespace: SessionNamespace,
    language: str,
    health: dict[str, str],
) -> tuple[bool, int, float]:
    st.subheader(text["upload"])
    # Rotating the uploader key after a successful ingestion clears its
    # state, so re-clicking cannot reprocess the same uploads.
    epoch = int(st.session_state.get("uploader_epoch", 0))
    uploads = st.file_uploader(
        text["upload"],
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_upload_{epoch}",
    )
    with st.expander(text["advanced_options"]):
        controls = st.columns(2)
        with controls[0]:
            enable_ocr = st.checkbox(
                text["ocr"],
                value=config.ocr_enabled_by_default,
                key="enable_ocr",
            )
        with controls[1]:
            enable_reranker = st.checkbox(
                text["reranker"],
                value=config.reranker_enabled,
                key="enable_reranker",
            )
        top_k = st.number_input(
            text["top_k"],
            min_value=1,
            max_value=20,
            value=min(config.retrieval_top_k, 20),
            step=1,
            key="retrieval_top_k",
        )
        threshold = st.slider(
            text["threshold"],
            min_value=0.0,
            max_value=1.0,
            value=config.abstention_threshold,
            step=0.01,
            key="abstention_threshold",
        )
    if st.button(text["start_analysis"], type="primary"):
        if not uploads:
            st.warning(text["empty_upload"])
        else:
            _ingest_uploads(
                list(uploads), enable_ocr, text, config, namespace, language, health
            )
            # Clear/rotate uploader state and re-render from persisted
            # state (flash messages, ingestion rows, starter questions).
            st.session_state["uploader_epoch"] = epoch + 1
            st.rerun()
    return enable_reranker, int(top_k), float(threshold)


def _ingest_uploads(
    uploads: list[Any],
    enable_ocr: bool,
    text: dict[str, str],
    config: Settings,
    namespace: SessionNamespace,
    language: str,
    health: dict[str, str],
) -> None:
    namespace.upload_dir.mkdir(parents=True, exist_ok=True)
    overall = st.progress(0.0, text=text["preparing"])
    status = st.empty()
    summaries: list[FileIngestionSummary] = []
    total_files = len(uploads)
    max_bytes = config.max_pdf_size_mb * 1024 * 1024
    # Names already indexed in this session (name -> content hash), so the
    # hash suffix is shown only when a different file shares the name.
    existing_names: dict[str, str] = {}
    existing_hashes: set[str] = set()
    existing_file_count = 0
    try:
        records = list_indexed_files(
            config,
            collection_name=namespace.collection_name,
            chroma_dir=namespace.chroma_dir,
        )
        existing_file_count = len(records)
        for record in records:
            existing_names[str(record["source_file"]).casefold()] = str(
                record.get("file_hash", "")
            )
            if record.get("file_hash"):
                existing_hashes.add(str(record["file_hash"]))
    except (IngestionError, OSError, RuntimeError, ValueError):
        logger.exception("Could not list indexed files before upload")
    # Per-session quotas (0 = unlimited).  Bytes are measured on disk so
    # deletions free quota immediately.
    try:
        existing_bytes = sum(
            item.stat().st_size
            for item in namespace.upload_dir.iterdir()
            if item.is_file()
        )
    except OSError:
        existing_bytes = 0
    accepted_new_files = 0
    accepted_new_bytes = 0
    accepted_hashes: set[str] = set()
    upload_events: list[float] = st.session_state.setdefault("upload_events", [])
    batch_names: dict[str, str] = {}

    # One file at a time: never hold every upload's bytes in RAM at once.
    # (Streamlit itself buffers uploads server-side; .streamlit/config.toml
    # caps each file at the same limit enforced here.)
    for file_index, upload in enumerate(uploads):
        safe_name = _safe_filename(str(getattr(upload, "name", "uploaded.pdf")))
        # Sliding-window upload rate limit (per file processed).
        now = time.time()
        if _rate_limit_wait(
            upload_events,
            int(getattr(config, "rate_limit_uploads_per_minute", 0)),
            now,
        ) > 0:
            summaries.append(
                FileIngestionSummary(
                    source_file=safe_name,
                    status="error",
                    message="Too many uploads in a short time.",
                    message_code="rate_limited",
                )
            )
            overall.progress((file_index + 1) / total_files, text=text["preparing"])
            continue
        upload_events.append(now)
        declared_size = getattr(upload, "size", None)
        if isinstance(declared_size, int) and declared_size > max_bytes:
            summaries.append(
                FileIngestionSummary(
                    source_file=safe_name,
                    status="error",
                    message=f"File exceeds the {config.max_pdf_size_mb} MB limit.",
                    message_code="too_large",
                    message_params={"limit_mb": config.max_pdf_size_mb},
                )
            )
            overall.progress((file_index + 1) / total_files, text=text["preparing"])
            continue
        try:
            data = upload.getvalue()
        except Exception:  # noqa: BLE001 - unreadable upload entry
            logger.exception("Could not read uploaded file %s", safe_name)
            summaries.append(
                FileIngestionSummary(
                    source_file=safe_name,
                    status="error",
                    message="The uploaded file could not be read. Please try again.",
                    message_code="unreadable_upload",
                )
            )
            overall.progress((file_index + 1) / total_files, text=text["preparing"])
            continue
        try:
            if not data or len(data) < 8 or b"%PDF-" not in data[:1024]:
                summaries.append(
                    FileIngestionSummary(
                        source_file=safe_name,
                        status="error",
                        message="The uploaded file is empty or is not a valid PDF.",
                        message_code="not_pdf",
                    )
                )
                continue
            if len(data) > max_bytes:
                summaries.append(
                    FileIngestionSummary(
                        source_file=safe_name,
                        status="error",
                        message=f"File exceeds the {config.max_pdf_size_mb} MB limit.",
                        message_code="too_large",
                        message_params={"limit_mb": config.max_pdf_size_mb},
                    )
                )
                continue
            digest = hashlib.sha256(data).hexdigest()
            is_new_file = (
                digest not in existing_hashes and digest not in accepted_hashes
            )
            refusal = _upload_quota_refusal(
                existing_files=existing_file_count + accepted_new_files,
                existing_bytes=existing_bytes + accepted_new_bytes,
                incoming_bytes=len(data),
                is_new_file=is_new_file,
                max_files=int(getattr(config, "session_max_files", 0)),
                max_upload_mb=int(getattr(config, "session_max_upload_mb", 0)),
            )
            if refusal is not None:
                summaries.append(
                    FileIngestionSummary(
                        source_file=safe_name,
                        status="error",
                        message="Session upload quota reached.",
                        message_code=refusal,
                        message_params={
                            "limit": int(getattr(config, "session_max_files", 0)),
                            "limit_mb": int(
                                getattr(config, "session_max_upload_mb", 0)
                            ),
                        },
                    )
                )
                continue
            if is_new_file:
                accepted_new_files += 1
                accepted_new_bytes += len(data)
                accepted_hashes.add(digest)
            name_key = safe_name.casefold()
            collides = (
                existing_names.get(name_key, digest) != digest
                or batch_names.get(name_key, digest) != digest
                or _display_name(safe_name, digest).casefold() in existing_names
                and existing_names[_display_name(safe_name, digest).casefold()]
                != digest
            )
            display_name = (
                _display_name(safe_name, digest) if collides else safe_name
            )
            batch_names[name_key] = digest
            target = namespace.upload_dir / f"{digest[:16]}-{safe_name}"
            target_existed = target.exists()
            try:
                if not target_existed:
                    target.write_bytes(data)
            except OSError:
                summaries.append(
                    FileIngestionSummary(
                        source_file=display_name,
                        status="error",
                        message="The file could not be saved. Please try again.",
                        message_code="save_failed",
                    )
                )
                continue
        finally:
            del data

        def update_progress(
            event: ProgressEvent,
            _file_index: int = file_index,
            _total_files: int = total_files,
            _name: str = display_name,
        ) -> None:
            stage_text = (
                text["reading"] if event.stage == "parsing" else text["preparing"]
            )
            if event.total > 0:
                fraction = min(1.0, max(0.0, event.current / event.total))
                overall.progress(
                    min(1.0, (_file_index + fraction) / _total_files),
                    text=stage_text,
                )
            # Clearer stage feedback while ingestion runs on the main
            # thread (known limitation; no job queue by design).
            status.info(
                text["progress_file"].format(
                    current=_file_index + 1, total=_total_files, name=_name
                )
                + " — "
                + stage_text
            )

        try:
            summary = ingest_pdf(
                target,
                enable_ocr=enable_ocr,
                settings=config,
                display_name=display_name,
                progress_callback=update_progress,
                collection_name=namespace.collection_name,
                chroma_dir=namespace.chroma_dir,
            )
        except (IngestionError, OSError, RuntimeError, ValueError):
            logger.exception("Unexpected ingestion error for %s", display_name)
            summary = FileIngestionSummary(
                source_file=display_name,
                status="error",
                message="The file could not be prepared. Please check it and try again.",
                message_code="prepare_failed",
            )
        summaries.append(summary)
        # Do not leave orphan PDFs behind: a duplicate (skipped), empty, or
        # failed upload that this session did not already have indexed is
        # removed from disk.  An already-indexed identical file (same
        # target path) is kept.  Nothing is deleted by display name alone,
        # so same-named different files coexist.
        if summary.status != "indexed" and not target_existed:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove non-indexed upload %s", target.name)
        overall.progress((file_index + 1) / total_files, text=text["preparing"])

    rows = [_ingestion_row(item) for item in summaries]
    st.session_state.ingestion_rows = rows
    flash: list[tuple[str, str]] = []
    if any(
        item.status in {"error", "indexed_empty"} or getattr(item, "partial", False)
        for item in summaries
    ):
        flash.append(("warning", text["upload_partial"]))
    else:
        flash.append(("success", text["upload_success"]))
    # Surface duplicate / failure explanations localized from the code;
    # raw exception text (which can contain server paths) is never shown.
    for item in summaries:
        if item.status in {"skipped", "error"}:
            localized = _ingestion_message(
                item.message_code or "failed", item.message_params, language
            )
            kind = "info" if item.status == "skipped" else "error"
            flash.append((kind, f"{item.source_file}: {localized}"))
    st.session_state.flash_messages = flash

    _prepare_starter_questions(summaries, config, namespace, language, health)


def _ingestion_row(item: FileIngestionSummary) -> dict[str, Any]:
    return {
        "File": item.source_file,
        "Status": item.status,
        "Partial": bool(getattr(item, "partial", False)),
        "Message": item.message,
        "Message code": item.message_code,
        "Message params": dict(item.message_params),
        "Pages": item.page_count,
        "Indexed": item.pages_indexed,
        "Indexed pages": list(getattr(item, "indexed_page_numbers", ()) or ()),
        "Skipped": item.pages_skipped,
        "OCR": item.pages_ocr,
        "Flagged": item.pages_flagged,
        "Flagged pages": list(getattr(item, "flagged_page_numbers", ()) or ()),
        "Chunks": item.chunks_indexed,
        "Page flags": "; ".join(
            f"{page_number}: {', '.join(flags)}"
            for page_number, flags in sorted(item.flags.items())
        ),
    }


def _prepare_starter_questions(
    summaries: list[FileIngestionSummary],
    config: Settings,
    namespace: SessionNamespace,
    language: str,
    health: dict[str, str],
) -> None:
    """Starter questions for *all* newly indexed files, one combined call.

    Gated on provider health: with no provider reachable there
    is no network call at all and generic fallback questions are shown,
    labelled as general rather than evidence-grounded.  Cache keys include
    the language, so switching UI language never serves stale questions.
    """
    indexed = [
        item
        for item in summaries
        if item.status in {"indexed", "skipped"} and item.file_hash
    ]
    if not indexed:
        return
    cache: dict[str, list[str]] = st.session_state.suggested_questions_by_hash
    cached_sets = [
        cache[f"{item.file_hash}:{language}"]
        for item in indexed
        if f"{item.file_hash}:{language}" in cache
    ]
    uncached = [
        item for item in indexed if f"{item.file_hash}:{language}" not in cache
    ]
    combined: list[str] = []
    for questions in cached_sets:
        combined.extend(questions)
    grounded = bool(cached_sets)

    if uncached:
        if _any_provider_ready(health):
            sample_chunks = _sample_chunks(config, namespace, uncached)
            try:
                questions = generate_suggested_questions(
                    sample_chunks,
                    adapter=_adapter_for(config, suggestion=True, health=health),
                    language=language,
                )
            except Exception:  # noqa: BLE001 - suggestions are optional
                logger.exception("Could not prepare starter questions")
                questions = generate_suggested_questions(
                    [], adapter=_UnavailableAdapter(), language=language
                )
            # generate_suggested_questions silently falls back to generic
            # questions on failure; only claim grounding when we actually
            # sent evidence and got questions back.
            grounded = grounded or bool(sample_chunks and questions)
            for item in uncached:
                cache[f"{item.file_hash}:{language}"] = questions
            combined.extend(questions)
        else:
            # No provider reachable: instant generic fallback, not cached
            # (so a later upload can generate real ones once a provider is
            # up) and not claimed to be evidence-grounded.
            combined.extend(
                generate_suggested_questions(
                    [], adapter=_UnavailableAdapter(), language=language
                )
            )

    st.session_state.suggested_questions = _unique_questions(combined)[:8]
    st.session_state.suggested_grounded = grounded


def _sample_chunks(
    config: Settings,
    namespace: SessionNamespace,
    summaries: list[FileIngestionSummary],
    *,
    per_file: int = 2,
    limit: int = 8,
) -> list[RetrievedChunk]:
    """A few chunks from each file, via this session's collection only."""
    try:
        collection = _session_collection(config, namespace)
    except (IngestionError, OSError, RuntimeError, ValueError):
        logger.exception("Could not open session collection for suggestions")
        return []
    chunks: list[RetrievedChunk] = []
    for summary in summaries:
        if len(chunks) >= limit:
            break
        try:
            stored = collection.get(
                where={"file_hash": summary.file_hash},
                include=["documents", "metadatas"],
            )
        except (OSError, RuntimeError, ValueError):
            logger.exception("Could not sample chunks for %s", summary.source_file)
            continue
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        # Only the active generation: staging/superseded chunks from an
        # in-flight or crashed re-index must never be sampled.
        _, documents, metadatas = filter_active_records(
            stored.get("ids") or [],
            documents,
            metadatas,
            getattr(collection, "metadata", None),
        )
        documents = documents or []
        records = sorted(
            zip(documents, metadatas),
            key=lambda pair: int((pair[1] or {}).get("chunk_index", 0)),
        )
        if not records:
            continue
        picks = sorted({0, len(records) // 2, len(records) - 1})[:per_file]
        for pick in picks:
            if len(chunks) >= limit:
                break
            chunks.append(
                RetrievedChunk(
                    chunk_id=f"S{len(chunks) + 1}",
                    text=str(records[pick][0] or ""),
                    metadata=records[pick][1] or {},
                    dense_cosine_similarity=0.0,
                    rrf_score=0.0,
                )
            )
    return chunks


def _render_ingestion_summary(text: dict[str, str], language: str) -> None:
    rows = st.session_state.ingestion_rows
    if not rows:
        return
    ready = sum(
        row.get("Status") in {"indexed", "skipped"} and not row.get("Partial")
        for row in rows
    )
    partial = sum(
        row.get("Status") in {"indexed", "skipped", "partial"}
        and (row.get("Partial") or row.get("Status") == "partial")
        for row in rows
    )
    pages = sum(int(row.get("Indexed", 0)) for row in rows)
    st.subheader(text["upload_status"])
    if ready:
        st.success(
            text["ready_summary"].format(
                files=_count_phrase(language, ready, "files"),
                pages=_count_phrase(language, pages, "pages"),
            )
        )
    if partial:
        st.warning(
            text["partial_summary"].format(
                files=_count_phrase(language, partial, "files")
            )
        )
    failed = len(rows) - ready - partial
    if failed:
        st.warning(
            text["failed_summary"].format(
                files=_count_phrase(language, failed, "files")
            )
        )
    # Per-file detail: status, message, flags and flagged pages.
    for row in rows:
        with st.expander(f"{row.get('File', '')} — {row.get('Status', '')}"):
            if row.get("Partial"):
                st.warning(text["partial_file"])
            localized = _ingestion_message(
                str(row.get("Message code") or "failed"),
                row.get("Message params") or {},
                language,
            )
            st.caption(localized)
            st.caption(
                text["pages_chunks"].format(
                    pages=_count_phrase(
                        language, int(row.get("Indexed", 0)), "pages"
                    ),
                    chunks=_count_phrase(
                        language, int(row.get("Chunks", 0)), "chunks"
                    ),
                )
            )
            flagged_pages = row.get("Flagged pages") or []
            if flagged_pages:
                st.caption(
                    text["flagged_pages"].format(
                        pages=", ".join(str(page) for page in flagged_pages)
                    )
                )
            if row.get("Page flags"):
                st.caption(str(row["Page flags"]))


def _render_indexed_files(
    text: dict[str, str],
    config: Settings,
    namespace: SessionNamespace,
) -> list[dict[str, Any]]:
    st.sidebar.subheader(text["files"])
    try:
        files = list_indexed_files(
            config,
            collection_name=namespace.collection_name,
            chroma_dir=namespace.chroma_dir,
        )
    except (IngestionError, OSError, RuntimeError, ValueError):
        logger.exception("Could not load indexed file list")
        st.sidebar.error(text["friendly_error"])
        return []
    if not files:
        st.sidebar.caption(text["no_files"])
        return files
    visible_labels = _visible_file_labels(files)
    language = str(st.session_state.get("ui_language") or "arabic")
    for item in files:
        label = visible_labels.get(
            str(item["source_path"]), str(item["source_file"])
        )
        with st.sidebar.expander(label):
            page_count = len(item.get("page_numbers") or []) or int(
                item.get("pages", 0)
            )
            st.caption(
                text["pages_chunks"].format(
                    pages=_count_phrase(language, page_count, "pages"),
                    chunks=_count_phrase(
                        language, int(item.get("chunks", 0)), "chunks"
                    ),
                )
            )
            if st.button(
                text["delete"],
                key="delete_"
                + hashlib.sha256(str(item["source_path"]).encode()).hexdigest()[:16],
            ):
                try:
                    removed = _delete_indexed_file_and_pdf(
                        str(item["source_path"]), config, namespace
                    )
                except (IngestionError, OSError, RuntimeError, ValueError):
                    logger.exception("Could not delete indexed file")
                    st.sidebar.error(text["friendly_error"])
                else:
                    if removed:
                        st.session_state.flash_messages = [
                            ("success", text["delete_success"])
                        ]
                        st.session_state.suggested_questions = []
                        st.session_state.followup_questions = []
                        st.rerun()
                    else:
                        st.sidebar.error(text["friendly_error"])
    return files


def _file_filter_options(
    files: list[dict[str, Any]], all_files_label: str
) -> tuple[list[str], dict[str, str]]:
    """Selectbox options keyed by source_path so same-named files are
    distinguishable; labels carry name + page count."""
    labels: dict[str, str] = {"": all_files_label}
    options = [""]
    visible_labels = _visible_file_labels(files)
    for item in files:
        path = str(item["source_path"])
        page_count = len(item.get("page_numbers") or []) or int(item.get("pages", 0))
        labels[path] = f"{visible_labels.get(path, item['source_file'])} ({page_count}p)"
        options.append(path)
    return options, labels


def _render_chat(
    language: str,
    text: dict[str, str],
    config: Settings,
    namespace: SessionNamespace,
    files: list[dict[str, Any]],
    health: dict[str, str],
    *,
    enable_reranker: bool,
    top_k: int,
    threshold: float,
) -> None:
    source_path: str | None = None
    if files:
        options, labels = _file_filter_options(files, text["all_files"])
        if st.session_state.get("file_filter_path") not in options:
            st.session_state["file_filter_path"] = ""
        selected = st.selectbox(
            text["filter"],
            options,
            key="file_filter_path",
            format_func=lambda value: labels.get(value, value),
        )
        source_path = selected or None

    for item in st.session_state.chat_history:
        with st.chat_message("user"):
            _render_directional_text(item["question"], language)
        with st.chat_message("assistant"):
            if item.get("warning"):
                st.warning(item["warning"])
            _render_directional_text(item["answer"], language)
            badge = _provider_badge(item.get("provider"), text)
            if badge:
                st.caption(badge)
            _render_saved_sources(item.get("sources", []), text, language)

    # Follow-up chips are rendered exactly once per run, here.  After a new
    # answer the turn is appended to history and the script reruns, so the
    # chips render once on the next run.
    _render_question_chips(
        st.session_state.get("followup_questions", []), "followup_questions"
    )
    pending_question = st.session_state.pop("pending_question", None)
    question = st.chat_input(text["question"])
    if pending_question is not None:
        question = pending_question
    if question is None:
        return
    if not question.strip():
        st.error(text["empty_query"])
        return
    # Per-session question quota + sliding-window rate limit (0 = off).
    max_questions = int(getattr(config, "session_max_questions", 0))
    question_count = int(st.session_state.get("question_count", 0))
    if max_questions > 0 and question_count >= max_questions:
        st.error(text["quota_questions"].format(limit=max_questions))
        return
    question_events: list[float] = st.session_state.setdefault(
        "question_events", []
    )
    wait = _rate_limit_wait(
        question_events,
        int(getattr(config, "rate_limit_questions_per_minute", 0)),
        time.time(),
    )
    if wait > 0:
        st.error(
            text["rate_limited"].format(seconds=max(1, int(wait + 0.999)))
        )
        return
    question_events.append(time.time())
    st.session_state["question_count"] = question_count + 1

    with st.chat_message("user"):
        _render_directional_text(question, language)
    response: dict[str, Any]
    retrieval: RetrievalResult | None = None
    with st.chat_message("assistant"):
        try:
            with st.spinner(text["thinking"]):
                retrieval_query = rewrite_followup_query(
                    question, st.session_state.chat_history[-3:]
                )
                retrieval = retrieve(
                    retrieval_query,
                    settings=config,
                    top_k=top_k,
                    threshold=threshold,
                    source_path=source_path,
                    reranker_enabled=enable_reranker,
                    reranker=(
                        _cross_encoder(config.reranker_model)
                        if enable_reranker
                        else None
                    ),
                    embedding_model=_embedding_model(
                        config.embedding_model,
                        config.embedding_device,
                        config.chunk_max_tokens,
                    ),
                    # retriever.retrieve() takes a collection object (no
                    # collection_name/chroma_dir kwargs yet); pass this
                    # session's collection so retrieval is isolated too.
                    collection=_session_collection(config, namespace),
                )
                response = _answer_from_retrieval(
                    retrieval,
                    config,
                    text,
                    question=question,
                    health=health,
                    history=st.session_state.chat_history[-3:],
                )
        except CloudPolicyDisabledError:
            # Admin policy forbids cloud and Groq-primary mode excludes
            # Ollama: give the clear localized outcome, not a generic error.
            logger.warning("Chat turn blocked by cloud server policy")
            response = {
                "answer": text["cloud_policy_off_groq_mode"],
                "warning": None,
                "sources": [],
                "error": True,
                "provider": None,
            }
        except (
            RetrievalError,
            IngestionError,
            LLMTimeoutError,
            LLMConnectionError,
            LLMError,
            OSError,
            RuntimeError,
            ValueError,
        ):
            # The question and the error turn persist in history across
            # reruns; a clicked suggestion is not lost.
            logger.exception("Chat turn failed")
            response = {
                "answer": text["friendly_error"],
                "warning": None,
                "sources": [],
                "error": True,
                "provider": None,
            }
        if response.get("warning"):
            st.warning(response["warning"])
        _render_directional_text(response["answer"], language)
        badge = _provider_badge(response.get("provider"), text)
        if badge:
            st.caption(badge)
        _render_saved_sources(response.get("sources", []), text, language)

    st.session_state.chat_history.append(
        {
            "question": question,
            "answer": response["answer"],
            "warning": response.get("warning"),
            "sources": response.get("sources", []),
            "error": bool(response.get("error")),
            "provider": response.get("provider"),
        }
    )
    # Bound session-state growth on long study sessions.
    del st.session_state.chat_history[:-50]
    if (
        retrieval is not None
        and retrieval.chunks
        and response.get("sources")
        and not response.get("error")
    ):
        if _any_provider_ready(health):
            try:
                st.session_state.followup_questions = generate_followup_questions(
                    question,
                    response["answer"],
                    retrieval.chunks,
                    adapter=_adapter_for(config, suggestion=True, health=health),
                    language=language,
                )
            except Exception:  # noqa: BLE001 - follow-ups are optional
                logger.exception("Could not prepare follow-up questions")
                st.session_state.followup_questions = generate_followup_questions(
                    question,
                    response["answer"],
                    retrieval.chunks,
                    adapter=_UnavailableAdapter(),
                    language=language,
                )
        else:
            # No provider reachable: instant generic fallback, no blocking.
            st.session_state.followup_questions = generate_followup_questions(
                question,
                response["answer"],
                retrieval.chunks,
                adapter=_UnavailableAdapter(),
                language=language,
            )
    # Re-render once from persisted history; chips appear exactly once.
    st.rerun()


def _answer_from_retrieval(
    retrieval: RetrievalResult,
    config: Settings,
    text: dict[str, str],
    *,
    question: str | None = None,
    health: dict[str, str] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if retrieval.abstained:
        return {
            "answer": text["not_found"],
            "warning": (
                text["no_matching_files"]
                if retrieval.best_relevance_score is None
                else text["below_threshold"]
            ),
            "sources": [],
            "provider": None,
        }
    result = generate_answer(
        question or retrieval.query,
        retrieval.chunks,
        adapter=_adapter_for(config, health=health),
        history=history,
    )
    if result.unsupported:
        return {
            "answer": text["unsupported"],
            "warning": None,
            "sources": [],
            "provider": result.provider,
        }
    sources: list[dict[str, Any]] = []
    for chunk_id in result.valid_chunk_ids:
        index = int(chunk_id[1:]) - 1
        if index < 0 or index >= len(retrieval.chunks):
            continue
        chunk = retrieval.chunks[index]
        metadata = chunk.metadata
        start = int(metadata.get("page_start", 0))
        end = int(metadata.get("page_end", start))
        page_label = str(start) if start == end else f"{start}-{end}"
        source = {
            "label": f"[{metadata.get('source_file', 'Unknown file')}, p. {page_label}]",
            "source_file": str(metadata.get("source_file", "Unknown file")),
            "page_start": start,
            "page_end": end,
            "snippet": chunk.text,
            "content_type": str(metadata.get("content_type", "text")),
        }
        if source not in sources:
            sources.append(source)
    warning = text["invalid_citations"] if result.invalid_chunk_ids else None
    # Inline [C1] markers become readable source labels; markers pointing
    # at chunks that were not validated are removed rather than shown.
    labels_by_id: dict[str, str] = {}
    for chunk_id in result.valid_chunk_ids:
        index = int(chunk_id[1:]) - 1
        if 0 <= index < len(retrieval.chunks):
            metadata = retrieval.chunks[index].metadata
            start = int(metadata.get("page_start", 0))
            end = int(metadata.get("page_end", start))
            page_label = str(start) if start == end else f"{start}-{end}"
            labels_by_id[chunk_id] = (
                f"[{metadata.get('source_file', 'Unknown file')}, "
                f"p. {page_label}]"
            )

    def _replace_inline(match: re.Match[str]) -> str:
        return labels_by_id.get(f"C{int(match.group(1))}", "")

    answer = re.sub(r"\[\s*[Cc](\d+)\s*\]", _replace_inline, result.answer)
    answer = re.sub(r"[ \t]{2,}", " ", answer).strip()
    return {
        "answer": answer,
        "warning": warning,
        "sources": sources,
        "provider": result.provider,
    }


def _render_saved_sources(
    sources: list[dict[str, Any]],
    text: dict[str, str],
    language: str,
) -> None:
    if not sources:
        return
    with st.expander(text["sources"]):
        for source in sources:
            # Labels/snippets are untrusted document text: plain-escaped so
            # Markdown images/links in a malicious PDF cannot load.
            st.markdown(f"**{_sanitize_markdown(str(source['label']), plain=True)}**")
            if source.get("content_type") == "code":
                st.code(source["snippet"], language=None)
            else:
                _render_directional_text(source["snippet"], language, plain=True)


if __name__ == "__main__":
    main()
