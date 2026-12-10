from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import replace
from typing import Sequence

from parser import ParsedBlock, ParsedPage


_ARABIC_MARKS = {
    "arabic": (0x0600, 0x06FF),
    "supplement": (0x0750, 0x077F),
    "extended_a": (0x08A0, 0x08FF),
}
_LIST_PREFIX = re.compile(r"^\s*(?:[-*•▪◦‣]|\d{1,4}[.)]|[A-Za-z][.)])\s+")
_TERMINAL_PUNCTUATION = frozenset(".!?;:。！？؛؟")


def clean_pages(pages: Sequence[ParsedPage]) -> list[ParsedPage]:
    """Normalize extracted text and remove repeated page-region boilerplate."""
    copied = [
        replace(page, blocks=[replace(block) for block in page.blocks], flags=list(page.flags))
        for page in pages
    ]
    repeated = _repeated_region_lines(copied)
    cleaned_pages: list[ParsedPage] = []
    for page in copied:
        blocks: list[ParsedBlock] = []
        for block in page.blocks:
            lines = []
            for line in block.text.splitlines():
                normalized = normalize_text(line)
                if not normalized.strip():
                    continue
                if _block_is_in_repeated_region(block, page) and _line_signature(normalized) in repeated:
                    continue
                lines.append(normalized)
            if not lines:
                continue
            text = "\n".join(lines)
            if block.content_type == "text" and not block.is_heading:
                text = _repair_hard_wraps(text)
            text = text.strip()
            if text:
                blocks.append(replace(block, text=text))
        cleaned_pages.append(replace(page, blocks=blocks))
    return cleaned_pages


def normalize_text(text: str) -> str:
    """Normalize Arabic presentation forms and marks without folding technical text."""
    normalized = unicodedata.normalize("NFC", text).replace("\u0640", "")
    output: list[str] = []
    for character in normalized:
        codepoint = ord(character)
        if 0xFB50 <= codepoint <= 0xFDFF or 0xFE70 <= codepoint <= 0xFEFF:
            character = unicodedata.normalize("NFKC", character)
            codepoint = ord(character[0]) if character else codepoint
        for normalized_character in character:
            normalized_codepoint = ord(normalized_character)
            in_arabic_block = any(
                start <= normalized_codepoint <= end
                for start, end in _ARABIC_MARKS.values()
            )
            if in_arabic_block and unicodedata.category(normalized_character) == "Mn":
                continue
            output.append(normalized_character)
    return "".join(output)


def _repeated_region_lines(pages: Sequence[ParsedPage]) -> set[str]:
    if len(pages) < 2:
        return set()
    frequencies: Counter[str] = Counter()
    for page in pages:
        page_signatures: set[str] = set()
        for block in page.blocks:
            if not _block_is_in_repeated_region(block, page):
                continue
            for line in block.text.splitlines():
                signature = _line_signature(normalize_text(line))
                if signature:
                    page_signatures.add(signature)
        frequencies.update(page_signatures)

    minimum_pages = max(2, math.ceil(len(pages) * 0.5))
    return {
        signature
        for signature, count in frequencies.items()
        if count >= minimum_pages and len(signature) <= 120
    }


def _block_is_in_repeated_region(block: ParsedBlock, page: ParsedPage) -> bool:
    """True only for a *small* block lying *fully* in a margin zone.

    A tall main-content block that merely starts near the top of the page
    is not a header: requiring the whole block to fit inside the top or
    bottom 15% (and to be short) stops repeated first lines of real
    content from being deleted as boilerplate.
    """
    if block.bbox is None or page.height <= 0:
        return False
    top = block.bbox[1]
    bottom = block.bbox[3]
    if bottom - top > page.height * 0.08:
        return False
    in_header_zone = bottom <= page.height * 0.15
    in_footer_zone = top >= page.height * 0.85
    return in_header_zone or in_footer_zone


def _line_signature(line: str) -> str:
    value = " ".join(line.lower().split())
    value = re.sub(r"\d+", "#", value)
    return re.sub(r"[^\w#]+", "", value, flags=re.UNICODE)


def _repair_hard_wraps(text: str) -> str:
    lines = [line.rstrip() for line in text.splitlines()]
    if len(lines) < 2:
        return text
    merged: list[str] = []
    for line in lines:
        current = line.strip()
        if not current:
            continue
        if not merged:
            merged.append(current)
            continue
        previous = merged[-1]
        if _is_continuation(previous, current):
            if previous.endswith("-") and current[:1].isascii() and current[:1].isalpha():
                merged[-1] = previous[:-1] + current
            else:
                merged[-1] = f"{previous} {current}"
        else:
            merged.append(current)
    return "\n".join(merged)


def _is_continuation(previous: str, current: str) -> bool:
    if _LIST_PREFIX.match(previous) or _LIST_PREFIX.match(current):
        return False
    if previous[-1:] in _TERMINAL_PUNCTUATION:
        return False
    if previous.endswith(":"):
        return False
    first = current[0]
    category = unicodedata.category(first)
    return first.islower() or category.startswith("L")
