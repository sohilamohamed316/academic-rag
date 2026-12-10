from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import app
from app import (
    _chip_key,
    _delete_indexed_file_and_pdf,
    _direction_css,
    _display_name,
    _file_filter_options,
    _message_direction,
    _safe_filename,
    _sanitize_markdown,
    _session_paths,
    _unique_filename,
    _unique_questions,
)


def test_upload_names_are_safe_and_collision_free() -> None:
    used_names: set[str] = set()

    assert _safe_filename(r"..\lecture.pdf") == "lecture.pdf"
    assert _unique_filename("lecture.pdf", used_names) == "lecture.pdf"
    assert _unique_filename("LECTURE.PDF", used_names) == "LECTURE (2).PDF"


def test_arabic_filenames_do_not_collide() -> None:
    """Audit #2 repro: two Arabic titles must stay distinct end to end."""
    algebra = _safe_filename("محاضرة الجبر.pdf")
    geometry = _safe_filename("محاضرة الهندسة.pdf")

    assert algebra == "محاضرة الجبر.pdf"
    assert geometry == "محاضرة الهندسة.pdf"
    assert algebra != geometry

    digest_a = hashlib.sha256(b"algebra").hexdigest()
    digest_b = hashlib.sha256(b"geometry").hexdigest()
    assert _display_name(algebra, digest_a) != _display_name(geometry, digest_b)
    # Same name, different content: display names still differ by hash.
    assert _display_name(algebra, digest_a) != _display_name(algebra, digest_b)
    # Identical content maps to the same display name (duplicate detection).
    assert _display_name(algebra, digest_a) == _display_name(algebra, digest_a)


def test_safe_filename_strips_traversal_and_bidi_spoofing() -> None:
    assert _safe_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert "/" not in _safe_filename("a/b/c.pdf")
    # U+202E RIGHT-TO-LEFT OVERRIDE must not survive into a stored name.
    assert "\u202e" not in _safe_filename("lecture\u202efdp.pdf")
    assert _safe_filename("") == "uploaded.pdf"
    assert _safe_filename("...") == "uploaded.pdf"


def test_directional_theme_keeps_code_left_to_right() -> None:
    arabic_css = _direction_css(rtl=True)
    english_css = _direction_css(rtl=False)

    assert "direction: rtl" in arabic_css
    assert "direction: ltr" in english_css
    assert "pre,code,.stCode { direction:ltr !important" in arabic_css
    assert "#1F3A5F" in arabic_css
    assert "#F7F4EC" in arabic_css
    # No external font fetch.
    assert "fonts.googleapis.com" not in arabic_css
    assert "@import" not in arabic_css


def test_session_namespaces_are_isolated(tmp_path: Path) -> None:
    first = _session_paths(tmp_path, "a" * 32)
    second = _session_paths(tmp_path, "b" * 32)

    assert first.upload_dir != second.upload_dir
    assert first.chroma_dir != second.chroma_dir
    assert first.collection_name != second.collection_name
    assert first.upload_dir.parent.parent == tmp_path / "sessions"
    with pytest.raises(ValueError):
        _session_paths(tmp_path, "../escape")


def test_delete_removes_index_rows_and_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace = _session_paths(tmp_path, "c" * 32)
    namespace.upload_dir.mkdir(parents=True)
    pdf = namespace.upload_dir / "lecture.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    calls: list[dict[str, Any]] = []

    def fake_delete(source_path: str, config: Any, **kwargs: Any) -> None:
        calls.append({"source_path": source_path, **kwargs})

    monkeypatch.setattr(app, "delete_indexed_file", fake_delete)
    config = SimpleNamespace()

    assert _delete_indexed_file_and_pdf(str(pdf), config, namespace) is True
    assert not pdf.exists()  # the PDF itself is unlinked, not just rows
    assert calls == [
        {
            "source_path": str(pdf.resolve()),
            "collection_name": namespace.collection_name,
            "chroma_dir": namespace.chroma_dir,
        }
    ]


def test_delete_refuses_paths_outside_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mine = _session_paths(tmp_path, "d" * 32)
    theirs = _session_paths(tmp_path, "e" * 32)
    theirs.upload_dir.mkdir(parents=True)
    victim = theirs.upload_dir / "private.pdf"
    victim.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr(
        app,
        "delete_indexed_file",
        lambda *args, **kwargs: pytest.fail("must not delete foreign files"),
    )

    assert (
        _delete_indexed_file_and_pdf(str(victim), SimpleNamespace(), mine)
        is False
    )
    assert victim.exists()


def test_markdown_sanitizer_neutralizes_images_and_links() -> None:
    malicious = (
        "See ![tracker](https://evil.example/pixel.png) and "
        "[click me](https://evil.example/steal) plus "
        "<img src=x onerror=alert(1)> and https://evil.example/bare "
        "and <https://evil.example/auto>."
    )
    cleaned = _sanitize_markdown(malicious)

    assert "evil.example/pixel.png" not in cleaned
    assert "![" not in cleaned
    assert "](https://" not in cleaned
    assert "<img" not in cleaned
    assert "https://" not in cleaned  # bare/autolinks defanged
    assert "tracker" in cleaned  # alt text kept, readable
    assert "click me" in cleaned  # link label kept


def test_markdown_sanitizer_keeps_answer_formatting() -> None:
    answer = "**Vertices** and *edges*:\n\n- one\n- two\n\n`range(5)`"
    cleaned = _sanitize_markdown(answer)
    assert "**Vertices**" in cleaned
    assert "- one" in cleaned
    assert "`range(5)`" in cleaned


def test_markdown_sanitizer_plain_mode_escapes_labels() -> None:
    label = "[محاضرة](https://evil.example) **bold** | pipe"
    cleaned = _sanitize_markdown(label, plain=True)
    assert "https://" not in cleaned
    assert "\\*\\*bold\\*\\*" in cleaned
    assert "\\|" in cleaned


def test_chip_keys_are_unique_for_identical_fallback_questions() -> None:
    questions = ["Summarize this file"] * 3
    keys = [_chip_key("followup_questions", i, q) for i, q in enumerate(questions)]
    assert len(set(keys)) == 3
    # Dedupe keeps one copy, so rendering can never collide either.
    assert _unique_questions(questions) == ["Summarize this file"]
    assert _unique_questions([" A  question ", "a question", "Other"]) == [
        "A question",
        "Other",
    ]


def test_file_filter_distinguishes_same_named_files() -> None:
    files = [
        {
            "source_file": "lecture.pdf",
            "source_path": "/data/sessions/x/uploads/aaa-lecture.pdf",
            "pages": 3,
            "page_numbers": [1, 2, 3],
        },
        {
            "source_file": "lecture.pdf",
            "source_path": "/data/sessions/x/uploads/bbb-lecture.pdf",
            "pages": 5,
            "page_numbers": [1, 2, 3, 4, 5],
        },
    ]
    options, labels = _file_filter_options(files, "All files")
    assert options[0] == ""
    assert len(set(options)) == 3  # keyed by path, not display name
    assert labels[options[1]] != labels[options[2]]


def test_message_direction_follows_message_language() -> None:
    assert _message_direction("ما مكونات الرسم البياني؟", "english") == "rtl"
    assert _message_direction("What does a graph contain?", "arabic") == "ltr"
    assert _message_direction("12345", "arabic") == "rtl"
    assert _message_direction("12345", "english") == "ltr"
