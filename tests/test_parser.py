from __future__ import annotations

from dataclasses import replace
from typing import Any

import pymupdf as fitz
import pytest

import parser as parser_module
from config import get_settings
from parser import (
    _correct_reversed_arabic_words,
    _extract_blocks,
    _has_garbled_english,
    _ocr_is_better,
    _ocr_page,
    _should_try_ocr,
    parse_pdf,
)


def span(text, x0, y0, x1, *, size=11, bold=False, font="Helvetica"):
    return {
        "text": text,
        "bbox": (x0, y0, x1, y0 + size),
        "size": size,
        "flags": 16 if bold else 0,
        "font": font,
    }


def line(spans, y):
    return {
        "spans": spans,
        "bbox": (
            min(s["bbox"][0] for s in spans),
            y,
            max(s["bbox"][2] for s in spans),
            y + 12,
        ),
    }


def block(lines, bbox):
    return {"type": 0, "lines": lines, "bbox": bbox}


def page_dict(blocks, width=600, height=800):
    return {"blocks": blocks, "width": width, "height": height}


def body_block(text="Body text with several ordinary words in it.", y=300):
    return block([line([span(text, 30, y, 420)], y)], (30, y, 420, y + 12))


def test_formatted_paragraph_is_not_a_table() -> None:
    paragraph = block(
        [
            line(
                [
                    span("The graph contains", 30, 100, 150),
                    span("vertices", 154, 100, 205, bold=True),
                    span("and edges.", 209, 100, 275),
                ],
                100,
            ),
            line([span("A path connects them.", 30, 120, 190)], 120),
        ],
        (30, 100, 275, 132),
    )

    blocks = _extract_blocks(page_dict([paragraph, body_block()]), 1)

    assert blocks[0].content_type == "text"
    assert "contains vertices and edges." in blocks[0].text
    assert "|" not in blocks[0].text


def _table_block(font="Helvetica"):
    rows = []
    for row_index, cells in enumerate(
        [("Name", "Score", "Grade"), ("Alpha", "2", "A"), ("Beta", "4", "B")]
    ):
        y = 100 + row_index * 20
        rows.append(
            line(
                [
                    span(cells[0], 30, y, 90, font=font),
                    span(cells[1], 200, y, 240, font=font),
                    span(cells[2], 370, y, 410, font=font),
                ],
                y,
            )
        )
    return block(rows, (30, 100, 410, 152))


def test_aligned_multi_row_block_is_a_table() -> None:
    blocks = _extract_blocks(page_dict([_table_block(), body_block()]), 1)

    assert blocks[0].content_type == "table"
    assert "Alpha | 2 | A" in blocks[0].text


def test_monospace_block_is_code_not_table() -> None:
    blocks = _extract_blocks(
        page_dict([_table_block(font="Courier"), body_block()]), 1
    )

    assert blocks[0].content_type == "code"
    assert "|" not in blocks[0].text


def test_bold_lead_ins_captions_and_sentences_are_not_headings() -> None:
    lead_in = block(
        [line([
            span("Note:", 30, 100, 65, bold=True),
            span("the graph is connected and undirected.", 69, 100, 330),
        ], 100)],
        (30, 100, 330, 112),
    )
    caption = block(
        [line([span("Figure 1: Graph example", 30, 140, 220, bold=True)], 140)],
        (30, 140, 220, 152),
    )
    sentence = block(
        [line([span("The graph is connected.", 30, 180, 230, bold=True)], 180)],
        (30, 180, 230, 192),
    )
    title = block(
        [line([span("Graph Theory Basics", 30, 220, 220, bold=True)], 220)],
        (30, 220, 220, 232),
    )
    numbered = block(
        [line([span("1.2 Graph Theory", 30, 260, 200, bold=True)], 260)],
        (30, 260, 200, 272),
    )

    blocks = _extract_blocks(
        page_dict([lead_in, caption, sentence, title, numbered, body_block()]), 1
    )
    headings = {item.text: item.is_heading for item in blocks}

    assert headings["Note: the graph is connected and undirected."] is False
    assert headings["Figure 1: Graph example"] is False
    assert headings["The graph is connected."] is False
    assert headings["Graph Theory Basics"] is True
    assert headings["1.2 Graph Theory"] is True


def test_two_column_reading_order() -> None:
    title = block(
        [line([span("Lecture Title", 30, 20, 570, size=20, bold=True)], 20)],
        (30, 20, 570, 44),
    )
    left_one = block([line([span("Left one", 30, 100, 280)], 100)], (30, 100, 280, 112))
    left_two = block([line([span("Left two", 30, 200, 280)], 200)], (30, 200, 280, 212))
    right_one = block([line([span("Right one", 320, 100, 570)], 100)], (320, 100, 570, 112))
    right_two = block([line([span("Right two", 320, 200, 570)], 200)], (320, 200, 570, 212))

    blocks = _extract_blocks(
        page_dict([right_one, left_two, title, right_two, left_one]), 1
    )

    assert [item.text for item in blocks] == [
        "Lecture Title", "Left one", "Left two", "Right one", "Right two",
    ]


def test_reversed_arabic_generic_and_mixed_lines() -> None:
    assert _correct_reversed_arabic_words("ةرضاحملا يف بلاطلا") == "الطالب في المحاضرة"
    # English / formulas keep their place and spelling; only the Arabic
    # run is reordered.
    assert (
        _correct_reversed_arabic_words("Python ةغل يف ةجمربلا end")
        == "Python البرمجة في لغة end"
    )
    assert (
        _correct_reversed_arabic_words("O(n^2) ةلداعملا يف")
        == "O(n^2) في المعادلة"
    )
    logical = "الطالب في المحاضرة يدرس البيانات"
    assert _correct_reversed_arabic_words(logical) == logical


def test_ocr_triggers_and_quality_choice() -> None:
    assert _should_try_ocr("", [], True, 1.0)
    assert _should_try_ocr("watermark", ["low_text_density"], True, 1.0)
    assert _should_try_ocr("x" * 500, ["garbled_english"], False, 0.0)
    assert _should_try_ocr("x" * 500, ["garbled_arabic"], False, 0.0)
    assert not _should_try_ocr("Readable lecture text. " * 40, [], True, 0.2)

    long_ocr = " ".join(["graph vertices edges paths cycles trees"] * 20)
    assert _ocr_is_better("watermark", long_ocr)
    clean_layer = " ".join(["The graph contains vertices and edges"] * 20)
    assert not _ocr_is_better(clean_layer, "Th3 gr4ph c0nt41ns v3rt1c3s")
    assert _ocr_is_better("�" * 40 + " xqzj wkpf", long_ocr)
    assert _has_garbled_english("xqzj wkpf zzzq qqqx jjjk vvvw xxxz pppq")


def _make_image_pdf(path, text="watermark"):
    document = fitz.open()
    page = document.new_page(width=600, height=800)
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 80))
    pixmap.clear_with(220)
    page.insert_image(fitz.Rect(0, 0, 600, 800), pixmap=pixmap)
    page.insert_text((30, 40), text, fontsize=11)
    document.save(path)
    document.close()


def test_ocr_replaces_watermark_layer_but_keeps_better_layer(
    tmp_path: Any, monkeypatch: Any
) -> None:
    pdf_path = tmp_path / "scan.pdf"
    _make_image_pdf(pdf_path)
    settings = get_settings()
    good_ocr = " ".join(["Graph theory studies vertices edges and paths."] * 10)
    monkeypatch.setattr(parser_module, "_ocr_page", lambda page, cfg: good_ocr)

    pages = parse_pdf(pdf_path, enable_ocr=True, settings=settings)

    assert pages[0].ocr_used is True
    assert "Graph theory" in pages[0].text
    assert "ocr" in pages[0].flags

    monkeypatch.setattr(parser_module, "_ocr_page", lambda page, cfg: "xq zj")
    pages = parse_pdf(pdf_path, enable_ocr=True, settings=settings)

    assert pages[0].ocr_used is False
    assert "watermark" in pages[0].text
    assert "ocr_kept_text_layer" in pages[0].flags


class _FakePixmap:
    def tobytes(self, fmt: str) -> bytes:
        return b"png-bytes"


class _FakePage:
    def __init__(self) -> None:
        self.matrix = None

    def get_pixmap(self, *, matrix: Any, alpha: bool) -> _FakePixmap:
        self.matrix = matrix
        return _FakePixmap()


def test_ocr_uses_300_dpi_and_timeout(monkeypatch: Any) -> None:
    import pytesseract

    captured: dict[str, Any] = {}

    def fake_image_to_string(image: Any, *, lang: str, timeout: int) -> str:
        captured["lang"] = lang
        captured["timeout"] = timeout
        return "ocr text"

    monkeypatch.setattr(pytesseract, "image_to_string", fake_image_to_string)
    # PIL must open the fake PNG; stub it out.
    import PIL.Image

    class FakeImage:
        def __enter__(self) -> "FakeImage":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(PIL.Image, "open", lambda stream: FakeImage())
    page = _FakePage()
    settings = replace(get_settings(), tesseract_cmd=None)

    assert _ocr_page(page, settings) == "ocr text"  # type: ignore[arg-type]
    assert captured["timeout"] == 60
    assert page.matrix.a == pytest.approx(300 / 72)


def test_custom_tesseract_cmd_does_not_mutate_global(monkeypatch: Any) -> None:
    import pytesseract

    before = pytesseract.pytesseract.tesseract_cmd
    captured: dict[str, Any] = {}

    class Completed:
        returncode = 0
        stdout = "نص".encode()
        stderr = b""

    def fake_run(argv: list[str], **kwargs: Any) -> Completed:
        captured["argv"] = argv
        captured["timeout"] = kwargs["timeout"]
        return Completed()

    monkeypatch.setattr(parser_module.subprocess, "run", fake_run)
    settings = replace(get_settings(), tesseract_cmd="/opt/fake/tesseract")

    assert _ocr_page(_FakePage(), settings) == "نص"  # type: ignore[arg-type]
    assert captured["argv"][0] == "/opt/fake/tesseract"
    assert captured["timeout"] == 60
    assert pytesseract.pytesseract.tesseract_cmd == before
