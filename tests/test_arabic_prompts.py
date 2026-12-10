"""Arabic prompting: answer/repair/suggestion language instructions."""
from __future__ import annotations

import app
from prompts import (
    ARABIC_ANSWER_INSTRUCTION,
    ARABIC_QUESTION_INSTRUCTION,
    ARABIC_REPAIR_INSTRUCTION,
    build_messages,
    build_repair_messages,
    build_suggestion_messages,
)
from retriever import RetrievedChunk

CHUNK = RetrievedChunk(
    "c1",
    "تتصل رؤوس الرسم البياني بالحواف، وعدد الحواف في المثال ٤٢ حافة.",
    {"section_heading": "الرسوم البيانية"},
    0.9,
    0.1,
)


def test_arabic_question_gets_arabic_answer_instruction() -> None:
    messages = build_messages("ما عدد حواف الرسم البياني في المثال؟", [CHUNK])
    system = messages[0]["content"]
    assert ARABIC_ANSWER_INSTRUCTION in system
    assert "Modern Standard Arabic by default" in system
    assert "preserve dialect terms" in system
    assert "inline citation markers" in system
    assert "[C1]" in system
    assert "never reverse digit or date-component order" in system
    # JSON schema contract is still present and unchanged.
    assert '"cited_chunk_ids": ["C1"]' in system
    assert '"answerable": true' in system


def test_arabic_question_with_english_terms_still_arabic() -> None:
    messages = build_messages("اشرح دور TCP في نقل البيانات؟", [CHUNK])
    assert ARABIC_ANSWER_INSTRUCTION in messages[0]["content"]


def test_english_question_has_no_arabic_instruction() -> None:
    messages = build_messages("How many edges are in the example?", [CHUNK])
    system = messages[0]["content"]
    assert ARABIC_ANSWER_INSTRUCTION not in system
    assert "Arabic answer instruction" not in system
    # The neutral language-of-question rule remains.
    assert "Respond in the language of" in system


def test_arabic_repair_prompt_carries_same_language_instruction() -> None:
    messages = build_repair_messages(
        "ما عدد الحواف؟",
        [CHUNK],
        '{"answer": "عدد الحواف ٤٢", "cited_chunk_ids": ["C1"]',
    )
    system = messages[0]["content"]
    assert ARABIC_REPAIR_INSTRUCTION in system
    assert "Modern Standard Arabic by default" in system
    assert "inline citation markers" in system
    assert "never reverse digit or date-component order" in system
    assert '"cited_chunk_ids": ["C1"]' in system


def test_english_repair_prompt_has_no_arabic_instruction() -> None:
    messages = build_repair_messages(
        "How many edges are there?",
        [CHUNK],
        '{"answer": "42 edges", "cited_chunk_ids": ["C1"]',
    )
    assert ARABIC_REPAIR_INSTRUCTION not in messages[0]["content"]
    assert "Arabic repair instruction" not in messages[0]["content"]


def test_arabic_suggestion_prompt_instruction() -> None:
    messages = build_suggestion_messages([CHUNK], "arabic")
    assert ARABIC_QUESTION_INSTRUCTION in messages[0]["content"]
    followup = build_suggestion_messages(
        [CHUNK], "arabic", followup=("ما عدد الحواف؟", "٤٢ حافة [C1].")
    )
    assert ARABIC_QUESTION_INSTRUCTION in followup[0]["content"]


def test_english_suggestion_prompt_has_no_arabic_instruction() -> None:
    messages = build_suggestion_messages([CHUNK], "english")
    assert ARABIC_QUESTION_INSTRUCTION not in messages[0]["content"]


def test_model_missing_message_gives_exact_pull_command() -> None:
    for language in ("english", "arabic"):
        message = app._model_missing_message(
            app._TEXT[language], "qwen2.5:7b-instruct"
        )
        assert "`ollama pull qwen2.5:7b-instruct`" in message
