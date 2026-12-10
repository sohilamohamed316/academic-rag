from __future__ import annotations

import inspect
import logging
import math
import re
import statistics
import subprocess
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz

from config import Settings, get_settings


logger = logging.getLogger(__name__)


class PDFParseError(RuntimeError):
    """A PDF could not be safely opened or parsed.

    Messages carry only the file basename (never a server path or raw
    library error); ``code``/``params`` let the UI render a localized
    message.  Full detail goes to the server log.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str = "failed",
        params: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.params = params or {}


@dataclass(frozen=True)
class ParsedBlock:
    text: str
    page_number: int
    content_type: str = "text"
    is_heading: bool = False
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class ParsedPage:
    page_number: int
    width: float
    height: float
    blocks: list[ParsedBlock] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    ocr_used: bool = False

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks if block.text.strip())


@dataclass(frozen=True)
class ParseProgress:
    source_file: str
    current_page: int
    total_pages: int
    message: str


ProgressCallback = Callable[[ParseProgress], None]

# Bump when extraction behaviour changes in a way that should invalidate a
# previously built index (ingestion mixes this into its config fingerprint).
PARSER_VERSION = 2

_OCR_DPI = 300
_OCR_TIMEOUT_SECONDS = 60
# Below this resolution OCR output is not usable, so a page that cannot be
# rendered within the pixel cap even at this DPI is flagged instead of
# rendered (see _ocr_render_dpi).
_OCR_MIN_DPI = 100
# Fallbacks matching config.Settings defaults, used via getattr so settings
# objects built before these fields existed keep working.
_DEFAULT_OCR_MAX_PAGE_PIXELS = 40_000_000
_DEFAULT_OCR_TIME_BUDGET_SECONDS = 600.0


class OcrResourceLimitError(RuntimeError):
    """OCR was skipped for a page to stay within resource limits.

    ``flag`` is the ParsedPage flag recorded for the page; the message is
    safe to log (page dimensions and limits only, no paths).
    """

    def __init__(self, message: str, *, flag: str) -> None:
        super().__init__(message)
        self.flag = flag

# Words whose *reversed* spelling was observed in visual-order Arabic text
# layers. Kept for backwards compatibility; detection below no longer relies
# on this list alone.
_REVERSED_ARABIC_WORDS = {
    "يف",
    "نم",
    "وه",
    "يه",
    "ىلع",
    "ىلإ",
    "اذه",
    "كلذ",
    "ةيبرعلا",
    "ةرضاحم",
    "فاحو",
    "فاوحو",
    "سوؤر",
    "ينايبلا",
    "مسرلا",
    "نوكتي",
}

# Common logical-order Arabic words. A token whose reversal is one of these
# (while the token itself is not) is strong evidence of visual-order text.
_COMMON_ARABIC_WORDS = {
    "في", "من", "إلى", "على", "أن", "إن", "ما", "لا", "لم", "لن", "هو", "هي",
    "كان", "يكون", "تكون", "هذا", "هذه", "ذلك", "التي", "الذي", "الذين", "مع",
    "عن", "بعد", "قبل", "عند", "لدى", "بين", "غير", "كل", "أي", "أيضا", "كما",
    "قد", "لقد", "يتم", "هناك", "هنا", "حيث", "عندما", "إذا", "لو", "أو", "ثم",
    "بل", "حتى", "منذ", "خلال", "نحو", "ضد", "فيها", "منه", "منها", "عليها",
    "عليه", "به", "بها", "له", "لها", "العربية", "محاضرة", "المحاضرة", "رسم",
    "الرسم", "البياني", "رؤوس", "حواف", "وحواف", "يتكون", "الكتاب", "الطالب",
    "الطلاب", "الجامعة", "الكلية", "القسم", "المادة", "الدرس", "الفصل",
    "الوحدة", "المثال", "مثال", "الحل", "حل", "السؤال", "الإجابة", "النتيجة",
    "القيمة", "الدالة", "المعادلة", "الخوارزمية", "الخوارزميات", "تحليل",
    "البيانات", "قاعدة", "النظام", "البرمجة", "لغة", "الحاسوب", "الشبكة",
    "الذاكرة", "المعالج", "الخوارزم", "المصفوفة", "الشجرة", "العقدة", "العقد",
    "المسار", "الدورة", "الجدول", "الشكل", "الصورة", "النص", "الصفحة",
    "الأول", "الثاني", "الثالث", "التالي", "السابق", "الجديد", "المهم",
    "يمكن", "يجب", "يستخدم", "تستخدم", "يعرف", "تعريف", "شرح", "ملاحظة",
    "قال", "جمال", "كمال", "مجال", "مثاليات", "أمثلة", "تمارين", "مسائل",
    "حلول", "تمرين", "مسألة", "وقت", "يوم", "سنة", "عمل", "علم", "باب",
    "كتاب", "طالب", "جامعة", "كلية", "مدرسة", "المدرسة", "اللغة", "العربي",
    "الإنجليزية", "الرياضيات", "الفيزياء", "الكيمياء", "الهندسة", "الطب",
}

_ARABIC_CHAR = r"\u0600-\u06ff"
_ARABIC_TOKEN = re.compile(rf"[{_ARABIC_CHAR}]+")
_SPACED_ARABIC_LETTERS = re.compile(
    rf"(?<![{_ARABIC_CHAR}])[{_ARABIC_CHAR}](?:\s+[{_ARABIC_CHAR}]){{2,}}"
    rf"(?![{_ARABIC_CHAR}])"
)
_CAPTION_PREFIX = re.compile(
    r"^\s*(?:figure|fig\.?|table|chart|diagram|شكل|جدول|رسم)\s*[\d٠-٩]*\s*[:.\-–)]",
    re.IGNORECASE,
)
_HEADING_NUMBERING = re.compile(
    r"^\s*(?:\d+(?:\.\d+){0,3}\.?|[IVX]{1,5}\.|[A-Z]\.)\s+\S"
    r"|^\s*(?:chapter|section|unit|lecture|module|part|appendix|"
    r"الفصل|المحاضرة|الوحدة|الباب|الدرس)\b",
    re.IGNORECASE,
)
_MONO_MARKERS = ("mono", "courier", "consolas", "typewriter", "menlo", "code")


def parse_pdf(
    pdf_path: str | Path,
    *,
    enable_ocr: bool = False,
    settings: Settings | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[ParsedPage]:
    """Extract ordered page blocks and optionally OCR image-only or suspicious pages."""
    config = settings or get_settings()
    path = Path(pdf_path)
    if not path.is_file():
        raise PDFParseError(
            f"PDF file does not exist: {path.name}", code="missing_file"
        )
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        logger.warning("Unable to stat %s: %s", path.name, exc)
        raise PDFParseError(
            f"Unable to read PDF file {path.name}.", code="unreadable"
        ) from exc
    if file_size < 8:
        raise PDFParseError(
            "The uploaded file is empty or too small to be a PDF.",
            code="not_pdf",
        )
    try:
        with path.open("rb") as pdf_file:
            header = pdf_file.read(1024)
    except OSError as exc:
        logger.warning("Unable to read %s: %s", path.name, exc)
        raise PDFParseError(
            f"Unable to read PDF file {path.name}.", code="unreadable"
        ) from exc
    if b"%PDF-" not in header:
        raise PDFParseError(
            "The uploaded file is not a valid PDF document.", code="not_pdf"
        )
    if file_size > config.max_pdf_size_mb * 1024 * 1024:
        raise PDFParseError(
            f"{path.name} is {file_size / (1024 * 1024):.1f} MB; "
            f"the configured limit is {config.max_pdf_size_mb} MB.",
            code="too_large",
            params={"limit_mb": config.max_pdf_size_mb},
        )

    try:
        document = fitz.open(path)
    except (fitz.FileDataError, fitz.EmptyFileError, OSError) as exc:
        logger.warning("Unable to open %s as PDF: %s", path.name, exc)
        raise PDFParseError(
            f"Unable to open {path.name} as a valid PDF.", code="not_pdf"
        ) from exc

    with document:
        if document.needs_pass:
            raise PDFParseError(
                f"{path.name} is encrypted. Remove its password protection before uploading.",
                code="encrypted",
            )
        total_pages = document.page_count
        if total_pages > config.max_pdf_pages:
            raise PDFParseError(
                f"{path.name} has {total_pages} pages; the configured limit is "
                f"{config.max_pdf_pages} pages.",
                code="too_many_pages",
                params={
                    "pages": total_pages,
                    "limit_pages": config.max_pdf_pages,
                },
            )
        if total_pages == 0:
            raise PDFParseError(
                f"{path.name} contains no pages.", code="empty_text"
            )

        # Cumulative OCR budget for this file (0 = no budget).  Checked
        # before each page so a long scan cannot run OCR unbounded; the
        # per-page timeout is also capped at the remaining budget.
        try:
            ocr_budget = float(
                getattr(
                    config,
                    "ocr_time_budget_seconds",
                    _DEFAULT_OCR_TIME_BUDGET_SECONDS,
                )
                or 0.0
            )
        except (TypeError, ValueError):
            ocr_budget = _DEFAULT_OCR_TIME_BUDGET_SECONDS
        if not math.isfinite(ocr_budget) or ocr_budget < 0:
            ocr_budget = 0.0
        ocr_elapsed_seconds = 0.0

        pages: list[ParsedPage] = []
        for page_index in range(total_pages):
            page_number = page_index + 1
            try:
                page = document.load_page(page_index)
                # sort=False keeps span order inside a block intact (matters
                # for RTL text); block-level reading order is fixed by
                # _order_text_blocks instead of trusting content-stream order.
                page_dict = page.get_text("dict", sort=False)
                blocks = _extract_blocks(page_dict, page_number)
                page_result = ParsedPage(
                    page_number=page_number,
                    width=float(page.rect.width),
                    height=float(page.rect.height),
                    blocks=blocks,
                )
                has_images = _has_image_content(page, page_dict)
                image_coverage = _image_coverage(page, page_dict)
                extracted_text = page_result.text
            except (fitz.FileDataError, RuntimeError, ValueError) as exc:
                # One corrupt page must not lose the whole file: flag it
                # and continue with the remaining pages.  The summary
                # surfaces the flagged page to the user.
                logger.warning(
                    "Unable to extract page %d from %s: %s",
                    page_number,
                    path.name,
                    exc,
                )
                page_result = ParsedPage(
                    page_number=page_number,
                    width=0.0,
                    height=0.0,
                    blocks=[],
                    flags=["extract_failed"],
                )
                page = None
                has_images = False
                image_coverage = 0.0
                extracted_text = ""

            if not extracted_text.strip():
                if "extract_failed" not in page_result.flags:
                    page_result.flags.append(
                        "image_only" if has_images else "blank"
                    )
            else:
                if _has_garbled_arabic(extracted_text):
                    page_result.flags.append("garbled_arabic")
                if _has_garbled_english(extracted_text):
                    page_result.flags.append("garbled_english")
                if _is_low_text_density(extracted_text, has_images, image_coverage):
                    page_result.flags.append("low_text_density")

            if page is not None and enable_ocr and _should_try_ocr(
                extracted_text, page_result.flags, has_images, image_coverage
            ):
                remaining_budget = (
                    ocr_budget - ocr_elapsed_seconds if ocr_budget > 0 else None
                )
                if remaining_budget is not None and (
                    remaining_budget <= 0
                    or (ocr_elapsed_seconds > 0 and remaining_budget < 1.0)
                ):
                    # Budget exhausted (or too little left for a usable
                    # attempt): flag and keep the text layer / blank page
                    # instead of starting another OCR run.
                    page_result.flags.append("ocr_budget_exceeded")
                    logger.warning(
                        "OCR time budget of %.0fs exhausted before page %d "
                        "of %s; skipping OCR for remaining pages",
                        ocr_budget,
                        page_number,
                        path.name,
                    )
                else:
                    ocr_started = time.monotonic()
                    try:
                        ocr_text = _call_ocr_page(page, config, remaining_budget)
                    except OcrResourceLimitError as exc:
                        page_result.flags.append(exc.flag)
                        logger.warning(
                            "OCR skipped on page %d of %s: %s",
                            page_number,
                            path.name,
                            exc,
                        )
                    except (ImportError, OSError, RuntimeError) as exc:
                        message = f"OCR failed on page {page_number}: {exc}"
                        page_result.flags.append("ocr_failed")
                        logger.warning("%s (%s)", message, path.name)
                    else:
                        if ocr_text.strip() and _ocr_is_better(extracted_text, ocr_text):
                            page_result.blocks = _text_blocks_from_ocr(ocr_text, page_number)
                            page_result.ocr_used = True
                            page_result.flags = [
                                flag for flag in page_result.flags
                                if flag not in {
                                    "image_only", "blank", "garbled_arabic",
                                    "garbled_english", "low_text_density",
                                }
                            ]
                            page_result.flags.append("ocr")
                            if _has_garbled_arabic(ocr_text):
                                page_result.flags.append("garbled_arabic")
                        elif ocr_text.strip():
                            # Text layer kept: it scored better than OCR (e.g. a
                            # readable English layer on a garbled-Arabic page).
                            page_result.flags.append("ocr_kept_text_layer")
                        else:
                            page_result.flags.append("ocr_empty")
                    finally:
                        ocr_elapsed_seconds += (
                            time.monotonic() - ocr_started
                        )
            pages.append(page_result)
            if progress_callback is not None:
                progress_callback(
                    ParseProgress(
                        source_file=path.name,
                        current_page=page_number,
                        total_pages=total_pages,
                        message=f"Parsed page {page_number} of {total_pages}",
                    )
                )
    return pages


# --------------------------------------------------------------------------
# Block extraction, reading order, table / heading classification
# --------------------------------------------------------------------------

def _extract_blocks(page_dict: dict, page_number: int) -> list[ParsedBlock]:
    text_blocks = [
        block for block in page_dict.get("blocks", [])
        if block.get("type") == 0 and block.get("lines")
    ]
    page_width = float(page_dict.get("width") or 0.0)
    text_blocks = _order_text_blocks(text_blocks, page_width)
    sizes = [
        float(span.get("size", 0))
        for block in text_blocks
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text", "").strip() and float(span.get("size", 0)) > 0
    ]
    typical_size = statistics.median(sizes) if sizes else 0.0
    result: list[ParsedBlock] = []

    for block in text_blocks:
        lines: list[str] = []
        span_sizes: list[float] = []
        total_chars = 0
        bold_chars = 0
        mono_chars = 0

        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_text = _join_spans(spans)
            if line_text.strip():
                lines.append(line_text)
            for span in spans:
                span_text = str(span.get("text", ""))
                if not span_text.strip():
                    continue
                char_count = len(span_text.strip())
                total_chars += char_count
                span_sizes.append(float(span.get("size", 0)))
                if int(span.get("flags", 0)) & 16:
                    bold_chars += char_count
                font = str(span.get("font", "")).lower()
                if any(marker in font for marker in _MONO_MARKERS):
                    mono_chars += char_count
        if not lines:
            continue

        text = "\n".join(lines).strip()
        if not text:
            continue
        text = _correct_reversed_arabic_words(text)
        mono_ratio = mono_chars / total_chars if total_chars else 0.0
        bold_ratio = bold_chars / total_chars if total_chars else 0.0
        line_data = block.get("lines", [])

        # Monospace wins over table shape: aligned code is code, not a table.
        # A table needs real aligned multi-row structure (see _table_cells);
        # a formatted paragraph (bold/link spans on a line) stays text so
        # heading detection and hard-wrap repair keep working on it.
        if mono_ratio >= 0.5:
            content_type = "code"
        elif _looks_like_table(line_data):
            content_type = "table"
            text = _join_table_rows(line_data)
            text = _correct_reversed_arabic_words(text)
        else:
            content_type = "text"

        largest_size = max(span_sizes, default=typical_size)
        size_ratio = largest_size / typical_size if typical_size > 0 else 1.0
        is_heading = _is_heading(
            text,
            line_count=len(lines),
            content_type=content_type,
            size_ratio=size_ratio,
            bold_ratio=bold_ratio,
        )
        bbox_value = block.get("bbox")
        bbox = (
            tuple(float(value) for value in bbox_value)
            if bbox_value and len(bbox_value) == 4
            else None
        )
        result.append(
            ParsedBlock(
                text=text,
                page_number=page_number,
                content_type=content_type,
                is_heading=is_heading,
                bbox=bbox,
            )
        )
    return result


def _order_text_blocks(blocks: list[dict], page_width: float) -> list[dict]:
    """Column-aware reading order for extracted text blocks.

    Full-width blocks (titles, wide figures captions) segment the page
    vertically; inside a segment, a clear two-column layout is read down the
    left column then down the right, instead of interleaving by y position.
    Anything else falls back to top-to-bottom, left-to-right.
    """
    def bbox(block: dict) -> tuple[float, float, float, float]:
        value = block.get("bbox") or (0.0, 0.0, 0.0, 0.0)
        return tuple(float(item) for item in value[:4])  # type: ignore[return-value]

    if len(blocks) < 2 or page_width <= 0:
        return sorted(blocks, key=lambda b: (bbox(b)[1], bbox(b)[0]))

    ordered: list[dict] = []
    segment: list[dict] = []

    def flush_segment() -> None:
        if segment:
            ordered.extend(_order_segment(segment, page_width, bbox))
            segment.clear()

    for block in sorted(blocks, key=lambda b: (bbox(b)[1], bbox(b)[0])):
        x0, _, x1, _ = bbox(block)
        if x1 - x0 >= page_width * 0.68:
            flush_segment()
            ordered.append(block)
        else:
            segment.append(block)
    flush_segment()
    return ordered


def _order_segment(blocks: list[dict], page_width: float, bbox: Callable) -> list[dict]:
    mid = page_width / 2
    left = [b for b in blocks if (bbox(b)[0] + bbox(b)[2]) / 2 < mid]
    right = [b for b in blocks if (bbox(b)[0] + bbox(b)[2]) / 2 >= mid]
    if left and right:
        left_right_edge = max(bbox(b)[2] for b in left)
        right_left_edge = min(bbox(b)[0] for b in right)
        left_y = (min(bbox(b)[1] for b in left), max(bbox(b)[3] for b in left))
        right_y = (min(bbox(b)[1] for b in right), max(bbox(b)[3] for b in right))
        y_overlap = min(left_y[1], right_y[1]) - max(left_y[0], right_y[0])
        # Disjoint columns that overlap vertically: read column by column.
        if left_right_edge <= right_left_edge + 12 and y_overlap > 0:
            def by_y(b: dict) -> tuple[float, float]:
                return (bbox(b)[1], bbox(b)[0])

            return sorted(left, key=by_y) + sorted(right, key=by_y)
    # Same-row blocks (y within ~one line) read left to right.
    return sorted(blocks, key=lambda b: (round(bbox(b)[1] / 12), bbox(b)[0]))


def _is_heading(
    text: str,
    *,
    line_count: int,
    content_type: str,
    size_ratio: float,
    bold_ratio: float,
) -> bool:
    """Heading needs strong evidence, not merely some bold text.

    Bold lead-ins ("**Note:** the graph ..."), captions, and emphasized
    sentences must not become section breaks. Accepted evidence: a clear
    font-size jump, explicit numbering, or a short title-like bold line
    with no sentence-ending punctuation.
    """
    if content_type != "text" or line_count > 2 or len(text) > 180:
        return False
    stripped = text.strip()
    if not stripped or _CAPTION_PREFIX.match(stripped):
        return False
    words = stripped.split()
    numbered = bool(_HEADING_NUMBERING.match(stripped))
    if size_ratio >= 1.35:
        return True
    if size_ratio >= 1.22 and bold_ratio >= 0.5:
        return True
    if numbered and bold_ratio >= 0.5 and len(words) <= 14:
        return True
    title_like = (
        line_count == 1
        and len(words) <= 10
        and stripped[-1] not in ".!?;؛؟"
        and not re.search(r"[.!?;؛؟]\s+\S", stripped)
        and ":" not in stripped[:-1]
    )
    return bool(title_like and bold_ratio >= 0.8)


def _join_spans(spans: list[dict]) -> str:
    pieces: list[str] = []
    previous_span: dict | None = None
    for span in spans:
        value = str(span.get("text", ""))
        if not value:
            continue
        if previous_span is not None and pieces:
            previous_box = previous_span.get("bbox")
            current_box = span.get("bbox")
            previous_text = pieces[-1]
            if previous_box and current_box and previous_text and value:
                gap = float(current_box[0]) - float(previous_box[2])
                font_size = float(span.get("size", 10))
                if (
                    gap > max(1.5, font_size * 0.18)
                    and not previous_text[-1].isspace()
                    and not value[0].isspace()
                ):
                    pieces.append(" ")
        pieces.append(value)
        previous_span = span
    return "".join(pieces)


def _table_cells(lines: list[dict]) -> list[list[tuple[float, str]]]:
    """Group spans into rows/cells, merging contiguous spans into one cell.

    Spans separated by only a word-space gap belong to the same cell (a bold
    word inside a cell, or inside a paragraph line); a wide gap starts a new
    cell. This is what stops formatted paragraphs looking like tables.
    """
    located: list[tuple[float, float, float, float, str]] = []
    for line in lines:
        line_bbox = line.get("bbox")
        if not line_bbox or len(line_bbox) != 4:
            continue
        vertical_center = (float(line_bbox[1]) + float(line_bbox[3])) / 2
        for span in line.get("spans", []):
            text = str(span.get("text", "")).strip()
            bbox = span.get("bbox")
            if text and bbox and len(bbox) == 4:
                located.append((
                    vertical_center,
                    float(bbox[0]),
                    float(bbox[2]),
                    float(span.get("size", 10) or 10),
                    text,
                ))
    located.sort(key=lambda item: (item[0], item[1]))
    rows: list[list[tuple[float, float, float, str]]] = []
    row_centers: list[float] = []
    for vertical_center, x0, x1, size, text in located:
        if not row_centers or abs(vertical_center - row_centers[-1]) > 3:
            row_centers.append(vertical_center)
            rows.append([])
        row = rows[-1]
        if row:
            prev_x0, prev_x1, prev_size, prev_text = row[-1]
            gap = x0 - prev_x1
            # Contiguous prose: gap no wider than roughly a word space.
            if gap <= max(6.0, max(size, prev_size) * 0.9):
                separator = "" if prev_text.endswith("-") else " "
                row[-1] = (prev_x0, x1, prev_size, f"{prev_text}{separator}{text}")
                continue
        row.append((x0, x1, size, text))
    return [
        [(cell[0], cell[3]) for cell in sorted(row, key=lambda item: item[0])]
        for row in rows
        if row
    ]


def _looks_like_table(lines: list[dict]) -> bool:
    """Require aligned, consistent multi-row structure before saying table."""
    rows = _table_cells(lines)
    if len(rows) < 3:
        return False
    multi_cell = [row for row in rows if len(row) >= 2]
    if len(multi_cell) < 3 or len(multi_cell) < len(rows) * 0.75:
        return False
    column_counts = [len(row) for row in multi_cell]
    common_count = statistics.mode(column_counts)
    consistent = [row for row in multi_cell if len(row) == common_count]
    if len(consistent) < 3 or len(consistent) < len(multi_cell) * 0.75:
        return False
    # Column starts must line up across rows and be genuinely separated.
    for column in range(common_count):
        starts = [row[column][0] for row in consistent]
        if max(starts) - min(starts) > 12:
            return False
        if column and starts[0] - consistent[0][column - 1][0] < 24:
            return False
    return True


def _table_rows(lines: list[dict]) -> list[list[tuple[float, str]]]:
    # Backwards-compatible alias: rows of merged cells.
    return _table_cells(lines)


def _join_table_rows(lines: list[dict]) -> str:
    return "\n".join(
        " | ".join(text for _, text in row)
        for row in _table_cells(lines)
        if row
    )


def _has_image_content(page: fitz.Page, page_dict: dict) -> bool:
    if any(block.get("type") == 1 for block in page_dict.get("blocks", [])):
        return True
    return bool(page.get_images(full=True))


def _image_coverage(page: fitz.Page, page_dict: dict) -> float:
    """Fraction of the page area covered by image blocks (0..1)."""
    width = float(page_dict.get("width") or page.rect.width or 0)
    height = float(page_dict.get("height") or page.rect.height or 0)
    if width <= 0 or height <= 0:
        return 0.0
    area = 0.0
    for block in page_dict.get("blocks", []):
        if block.get("type") != 1:
            continue
        bbox = block.get("bbox")
        if bbox and len(bbox) == 4:
            area += max(0.0, float(bbox[2]) - float(bbox[0])) * max(
                0.0, float(bbox[3]) - float(bbox[1])
            )
    if area == 0.0 and page.get_images(full=True):
        # Images exist but carry no layout bbox; assume meaningful coverage
        # so a watermark-only text layer still triggers OCR.
        return 0.3
    return min(1.0, area / (width * height))


# --------------------------------------------------------------------------
# Reversed (visual-order) Arabic repair and garble detection
# --------------------------------------------------------------------------

def _arabic_core(token: str) -> str:
    return "".join(_ARABIC_TOKEN.findall(unicodedata.normalize("NFKC", token)))


def _reversed_evidence(core: str) -> int:
    """Score how strongly one Arabic token looks character-reversed."""
    if len(core) < 2 or core in _COMMON_ARABIC_WORDS:
        return 0
    score = 0
    if core in _REVERSED_ARABIC_WORDS or core[::-1] in _COMMON_ARABIC_WORDS:
        score += 2
    # ة / ى essentially never start a logical-order word.
    if core[0] in "ةى":
        score += 2
    # Reversed في / من / على / إلى endings on longer words.
    if len(core) > 3 and core.endswith(("يف", "نم", "ىلع", "ىلإ")):
        score += 2
    return score


def _line_is_visual_order_arabic(line: str) -> bool:
    cores = [core for core in (_arabic_core(t) for t in line.split()) if core]
    if len(cores) < 2:
        return False
    suspicious = sum(1 for core in cores if _reversed_evidence(core) >= 2)
    points = sum(_reversed_evidence(core) for core in cores)
    presentation = sum(
        1 for char in line if "\ufb50" <= char <= "\ufeff"
    )
    if presentation >= 4:
        points += 2
    return suspicious >= 2 and suspicious / len(cores) >= 0.3 and points >= 4


def _correct_reversed_arabic_words(text: str) -> str:
    """Repair visual-order Arabic runs without touching anything else.

    Only consecutive Arabic tokens are reordered (token order and each
    token's characters reversed); embedded English, numbers, and formulas
    keep their place and spelling.
    """
    corrected_lines: list[str] = []
    for line in text.splitlines():
        if not _line_is_visual_order_arabic(line):
            corrected_lines.append(line)
            continue
        tokens = line.split()
        output: list[str] = []
        run: list[str] = []

        def flush_run(run: list[str] = run, output: list[str] = output) -> None:
            for token in reversed(run):
                output.append(_reverse_arabic_token(token))
            run.clear()

        for token in tokens:
            if _is_arabic_token(token):
                run.append(token)
            else:
                flush_run()
                output.append(token)
        flush_run()
        corrected_lines.append(" ".join(output))
    return "\n".join(corrected_lines)


def _is_arabic_token(token: str) -> bool:
    has_arabic = bool(_ARABIC_TOKEN.search(token))
    has_latin_or_digit = bool(re.search(r"[A-Za-z0-9]", token))
    return has_arabic and not has_latin_or_digit


def _reverse_arabic_token(token: str) -> str:
    match = re.fullmatch(
        rf"([^{_ARABIC_CHAR}]*)([{_ARABIC_CHAR}]+)([^{_ARABIC_CHAR}]*)",
        unicodedata.normalize("NFKC", token),
    )
    if not match:
        return token
    prefix, core, suffix = match.groups()
    # Visual-order punctuation sits on the wrong side; swap it across.
    return f"{suffix}{core[::-1]}{prefix}"


def _has_garbled_arabic(text: str) -> bool:
    normalized_text = unicodedata.normalize("NFKC", text)
    arabic_letters = [
        character
        for character in normalized_text
        if "\u0600" <= character <= "\u06ff"
        and unicodedata.category(character).startswith("L")
    ]
    if len(arabic_letters) < 8:
        return False

    arabic_words = [
        token for token in _ARABIC_TOKEN.findall(normalized_text)
        if any(unicodedata.category(character).startswith("L") for character in token)
    ]
    if arabic_words:
        suspicious = sum(
            1 for token in arabic_words if _reversed_evidence(token) >= 2
        )
        if suspicious >= 2 and suspicious / len(arabic_words) >= 0.3:
            return True
        single_letters = sum(1 for token in arabic_words if len(token) == 1)
        if len(arabic_words) >= 8 and single_letters / len(arabic_words) > 0.4:
            return True

    spaced_letter_runs = _SPACED_ARABIC_LETTERS.findall(normalized_text)
    if len(spaced_letter_runs) >= 2:
        return True
    bad_chars = sum(
        1 for char in text
        if char == "\ufffd" or "\ue000" <= char <= "\uf8ff"
    )
    return bad_chars >= 4 and bad_chars / max(1, len(text)) > 0.02


def is_garbled_arabic_text(text: str) -> bool:
    """True when a block/line is predominantly unreadable Arabic.

    Used by ingestion to drop only the garbled lines of a page while keeping
    readable English (or readable Arabic) on the same page.
    """
    arabic_letters = sum(1 for char in text if "\u0600" <= char <= "\u06ff")
    latin_letters = sum(1 for char in text if char.isascii() and char.isalpha())
    if arabic_letters < 4 or arabic_letters < latin_letters:
        return False
    if _has_garbled_arabic(text):
        return True
    # Short lines: apply the same signals with a lower letter floor.
    cores = [core for core in (_arabic_core(t) for t in text.split()) if core]
    if cores:
        suspicious = sum(1 for core in cores if _reversed_evidence(core) >= 2)
        if suspicious >= 2 and suspicious / len(cores) >= 0.5:
            return True
        if len(cores) >= 4 and sum(len(c) == 1 for c in cores) / len(cores) > 0.5:
            return True
    return len(_SPACED_ARABIC_LETTERS.findall(text)) >= 1 and arabic_letters >= 6


def _has_garbled_english(text: str) -> bool:
    latin_words = re.findall(r"[A-Za-z]{2,}", text)
    bad_chars = sum(
        1 for char in text
        if char == "\ufffd" or "\ue000" <= char <= "\uf8ff"
        or (unicodedata.category(char) == "Cc" and char not in "\n\t")
    )
    if bad_chars >= 4 and bad_chars / max(1, len(text)) > 0.02:
        return True
    if len(latin_words) < 8:
        return False
    vowelless = sum(
        1 for word in latin_words if not re.search(r"[aeiouAEIOU]", word)
    )
    overlong = sum(1 for word in latin_words if len(word) > 18)
    return vowelless / len(latin_words) > 0.55 or overlong / len(latin_words) > 0.3


# --------------------------------------------------------------------------
# OCR triggering, quality comparison, and execution
# --------------------------------------------------------------------------

def _is_low_text_density(text: str, has_images: bool, image_coverage: float) -> bool:
    """A mostly-image page with very little text is probably a scan whose
    text layer is only a watermark/header."""
    if not has_images:
        return False
    chars = len(text.strip())
    if chars < 40:
        return True
    if image_coverage >= 0.5 and chars < 600:
        return True
    return image_coverage >= 0.25 and chars < 120


def _should_try_ocr(
    text: str,
    flags: list[str],
    has_images: bool,
    image_coverage: float,
) -> bool:
    if not text.strip():
        return True
    if {"garbled_arabic", "garbled_english"} & set(flags):
        return True
    return _is_low_text_density(text, has_images, image_coverage)


def _text_quality(text: str) -> float:
    """Effective readable-character score; higher is better.

    Rewards real words (Latin words with vowels, Arabic words of sane
    length) and penalizes replacement/private-use characters, symbol soup,
    and spaced-out single letters.
    """
    stripped = text.strip()
    if not stripped:
        return 0.0
    words = stripped.split()
    good_word_chars = 0
    for word in words:
        core = word.strip(".,;:!?()[]{}\"'|/\\-–—")
        if not core:
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z'’-]*", core):
            if len(core) <= 18 and (len(core) <= 2 or re.search(r"[aeiouAEIOU]", core)):
                good_word_chars += len(core)
        elif _ARABIC_TOKEN.fullmatch(core):
            if 2 <= len(core) <= 18:
                good_word_chars += len(core)
        elif re.fullmatch(r"[\d.,:%+\-*/=()<>]+", core):
            good_word_chars += len(core)
        elif any(char.isalnum() for char in core) and len(core) <= 24:
            good_word_chars += len(core) // 2
    bad_chars = sum(
        1 for char in stripped
        if char == "\ufffd" or "\ue000" <= char <= "\uf8ff"
    )
    single_letters = sum(1 for word in words if len(word) == 1 and word.isalpha())
    penalty = bad_chars * 4 + max(0, single_letters - len(words) * 0.15) * 2
    return max(0.0, good_word_chars - penalty)


def _ocr_is_better(text_layer: str, ocr_text: str) -> bool:
    """Keep whichever source reads better; OCR must win by a margin so a
    clean text layer is never replaced by noisier OCR of the same page."""
    if not text_layer.strip():
        return bool(ocr_text.strip())
    return _text_quality(ocr_text) > _text_quality(text_layer) * 1.15 + 20


def _call_ocr_page(
    page: fitz.Page, settings: Settings, remaining_budget: float | None
) -> str:
    """Call _ocr_page, capping its timeout at the remaining OCR budget.

    The timeout kwarg is only passed when the callable accepts it, so
    two-argument callables (older code, test doubles) keep working; those
    are still bounded by the between-pages budget check in parse_pdf.
    """
    if remaining_budget is None:
        return _ocr_page(page, settings)
    timeout = min(float(_OCR_TIMEOUT_SECONDS), remaining_budget)
    try:
        parameters = inspect.signature(_ocr_page).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "timeout_seconds" in parameters:
        return _ocr_page(page, settings, timeout_seconds=timeout)
    return _ocr_page(page, settings)


def _ocr_render_dpi(page: fitz.Page, max_pixels: int) -> float:
    """DPI to render ``page`` for OCR without exceeding ``max_pixels``.

    Normal pages render at _OCR_DPI.  Oversized pages (huge MediaBox, e.g.
    a poster-sized scan) render at a reduced DPI so the pixmap area stays
    within the cap instead of allocating an unbounded bitmap.  If even
    _OCR_MIN_DPI would exceed the cap, raise OcrResourceLimitError so the
    page is flagged rather than rendered.  Pages without usable geometry
    (test doubles) fall back to the default DPI.
    """
    rect = getattr(page, "rect", None)
    width = float(getattr(rect, "width", 0.0) or 0.0)
    height = float(getattr(rect, "height", 0.0) or 0.0)
    if width <= 0 or height <= 0 or not math.isfinite(width * height):
        return float(_OCR_DPI)
    try:
        cap = int(max_pixels)
    except (TypeError, ValueError):
        cap = _DEFAULT_OCR_MAX_PAGE_PIXELS
    if cap <= 0:
        cap = _DEFAULT_OCR_MAX_PAGE_PIXELS
    # pixels = (width * dpi / 72) * (height * dpi / 72) <= cap
    dpi_for_cap = 72.0 * math.sqrt(cap / (width * height))
    if dpi_for_cap >= _OCR_DPI:
        return float(_OCR_DPI)
    # Floor so the rendered area is guaranteed within the cap.
    dpi = math.floor(dpi_for_cap)
    if dpi < _OCR_MIN_DPI:
        raise OcrResourceLimitError(
            f"page is {width:.0f}x{height:.0f} pt; rendering it within "
            f"the {cap}-pixel OCR cap would need {dpi_for_cap:.0f} DPI, "
            f"below the {_OCR_MIN_DPI} DPI minimum for usable OCR",
            flag="ocr_page_too_large",
        )
    logger.info(
        "Rendering oversized page %.0fx%.0f pt at %d DPI (cap %d pixels)",
        width,
        height,
        dpi,
        cap,
    )
    return float(dpi)


def _ocr_page(
    page: fitz.Page,
    settings: Settings,
    *,
    timeout_seconds: float | None = None,
) -> str:
    timeout = (
        _OCR_TIMEOUT_SECONDS
        if timeout_seconds is None
        else max(1.0, min(float(_OCR_TIMEOUT_SECONDS), timeout_seconds))
    )
    dpi = _ocr_render_dpi(
        page,
        getattr(
            settings, "ocr_max_page_pixels", _DEFAULT_OCR_MAX_PAGE_PIXELS
        ),
    )
    zoom = dpi / 72.0
    image_bytes = page.get_pixmap(
        matrix=fitz.Matrix(zoom, zoom), alpha=False
    ).tobytes("png")
    if settings.tesseract_cmd:
        # Invoke the configured binary directly instead of mutating
        # pytesseract's process-global tesseract_cmd.
        return _ocr_with_binary(
            settings.tesseract_cmd, image_bytes, settings, timeout
        )
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "OCR requires pytesseract and Pillow; install the project requirements."
        ) from exc
    with Image.open(io.BytesIO(image_bytes)) as image:
        try:
            return pytesseract.image_to_string(
                image,
                lang=settings.ocr_languages,
                timeout=timeout,
            )
        except pytesseract.TesseractNotFoundError as exc:
            raise RuntimeError(
                "Tesseract was not found. Install Tesseract and its Arabic `ara` language pack."
            ) from exc
        except pytesseract.TesseractError as exc:
            raise RuntimeError(
                f"Tesseract could not OCR the page using languages "
                f"{settings.ocr_languages!r}: {exc}"
            ) from exc
        except RuntimeError as exc:
            # pytesseract raises RuntimeError on timeout.
            raise RuntimeError(
                f"Tesseract OCR timed out after {timeout:g}s."
            ) from exc


def _ocr_with_binary(
    command: str,
    image_bytes: bytes,
    settings: Settings,
    timeout: float = _OCR_TIMEOUT_SECONDS,
) -> str:
    try:
        completed = subprocess.run(
            [command, "stdin", "stdout", "-l", settings.ocr_languages, "--psm", "3"],
            input=image_bytes,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Tesseract was not found. Install Tesseract and its Arabic `ara` language pack."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Tesseract OCR timed out after {timeout:g}s."
        ) from exc
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip()[:200]
        raise RuntimeError(
            f"Tesseract could not OCR the page using languages "
            f"{settings.ocr_languages!r}: {detail}"
        )
    return completed.stdout.decode("utf-8", "replace")


def _text_blocks_from_ocr(text: str, page_number: int) -> list[ParsedBlock]:
    blocks = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if paragraph:
            blocks.append(
                ParsedBlock(
                    text=paragraph,
                    page_number=page_number,
                    content_type="text",
                )
            )
    return blocks
