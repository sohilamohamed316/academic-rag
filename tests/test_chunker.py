from __future__ import annotations

import re

from ingestion import chunk_pages
from parser import ParsedBlock, ParsedPage


class WordTokenizer:
    def encode(self, text: str, **kwargs: object) -> list[str]:
        return re.findall(r"\S+", text)

    def decode(self, token_ids: list[str], **kwargs: object) -> str:
        return " ".join(token_ids)


def test_chunks_record_pages_headings_and_overlap_text() -> None:
    pages = [
        ParsedPage(
            page_number=1,
            width=600,
            height=800,
            blocks=[
                ParsedBlock("Graph Theory", 1, is_heading=True),
                ParsedBlock(
                    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
                    1,
                ),
            ],
        ),
        ParsedPage(
            page_number=2,
            width=600,
            height=800,
            blocks=[ParsedBlock("nu xi omicron pi rho sigma tau", 2)],
        ),
    ]

    chunks = chunk_pages(
        pages,
        source_file="graph-notes.pdf",
        source_path="graph-notes.pdf",
        file_hash="a" * 64,
        tokenizer=WordTokenizer(),
        max_tokens=6,
        overlap_tokens=2,
    )

    assert len(chunks) >= 3
    assert all(chunk.section_heading == "Graph Theory" for chunk in chunks)
    assert all(chunk.page_start <= chunk.page_end for chunk in chunks)
    assert chunks[0].page_start == 1
    assert any(chunk.page_start == 2 for chunk in chunks)
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[2:4]
    assert chunks[0].chroma_metadata()["content_type"] == "text"


def test_keeps_code_tables_and_worked_examples_whole_when_they_fit() -> None:
    long_code = "for item in items:\n    process(item)\n" * 5
    pages = [
        ParsedPage(
            page_number=3,
            width=600,
            height=800,
            blocks=[
                ParsedBlock("Worked Example", 3, is_heading=True),
                ParsedBlock("Step 1: create the table.", 3),
                ParsedBlock("Row A | 2", 3, "table"),
                ParsedBlock("Row B | 4", 3, "table"),
                ParsedBlock(long_code, 3, "code"),
            ],
        )
    ]

    chunks = chunk_pages(
        pages,
        source_file="examples.pdf",
        source_path="examples.pdf",
        file_hash="b" * 64,
        tokenizer=WordTokenizer(),
        max_tokens=60,
        overlap_tokens=2,
    )

    assert len(chunks) == 1
    assert chunks[0].section_heading == "Worked Example"
    assert "Step 1: create the table." in chunks[0].text
    assert "Row A | 2" in chunks[0].text and "Row B | 4" in chunks[0].text
    assert chunks[0].text.count("process(item)") == 5
    assert chunks[0].page_numbers == (3,)


def test_keeps_inline_worked_example_section_whole_when_it_fits() -> None:
    pages = [
        ParsedPage(
            page_number=1,
            width=600,
            height=800,
            blocks=[
                ParsedBlock(
                    "Example: derive the result from these steps.",
                    1,
                ),
                ParsedBlock("Step 1: set the initial value.", 1),
                ParsedBlock("Step 2: apply the recurrence.", 1),
            ],
        )
    ]

    chunks = chunk_pages(
        pages,
        source_file="worked-example.pdf",
        source_path="worked-example.pdf",
        file_hash="d" * 64,
        tokenizer=WordTokenizer(),
        max_tokens=40,
        overlap_tokens=1,
    )

    assert len(chunks) == 1
    assert "Example: derive the result" in chunks[0].text
    assert "Step 1: set the initial value." in chunks[0].text
    assert "Step 2: apply the recurrence." in chunks[0].text


def test_rejects_invalid_chunk_limits() -> None:
    page = ParsedPage(1, 600, 800, [ParsedBlock("Some text.", 1)])

    try:
        chunk_pages(
            [page],
            source_file="notes.pdf",
            source_path="notes.pdf",
            file_hash="c" * 64,
            tokenizer=WordTokenizer(),
            max_tokens=5,
            overlap_tokens=5,
        )
    except ValueError as exc:
        assert "overlap_tokens" in str(exc)
    else:
        raise AssertionError("Expected invalid chunk limits to raise ValueError")


def _word_count(text: str) -> int:
    return len(text.split())


def test_arabic_analysis_heading_is_not_a_worked_example() -> None:
    body = " ".join(f"word{index}" for index in range(200))
    pages = [
        ParsedPage(
            page_number=1,
            width=600,
            height=800,
            blocks=[
                ParsedBlock("تحليل الخوارزميات", 1, is_heading=True),
                ParsedBlock(body, 1),
            ],
        )
    ]

    chunks = chunk_pages(
        pages,
        source_file="algo.pdf",
        source_path="algo.pdf",
        file_hash="e" * 64,
        tokenizer=WordTokenizer(),
        max_tokens=20,
        overlap_tokens=2,
    )

    assert len(chunks) > 1
    assert all(_word_count(chunk.text) <= 20 for chunk in chunks)


def test_worked_example_code_and_table_chunks_are_capped() -> None:
    pages = [
        ParsedPage(
            page_number=1,
            width=600,
            height=800,
            blocks=[
                ParsedBlock("Worked Example", 1, is_heading=True),
                ParsedBlock(" ".join(f"step{index}" for index in range(80)), 1),
                ParsedBlock(
                    "\n".join(f"Row{index} | value{index}" for index in range(30)),
                    1,
                    "table",
                ),
                ParsedBlock(
                    "\n".join(f"process(item{index})" for index in range(30)),
                    1,
                    "code",
                ),
            ],
        )
    ]

    chunks = chunk_pages(
        pages,
        source_file="example.pdf",
        source_path="example.pdf",
        file_hash="f" * 64,
        tokenizer=WordTokenizer(),
        max_tokens=20,
        overlap_tokens=2,
    )

    assert len(chunks) > 1
    assert all(_word_count(chunk.text) <= 20 for chunk in chunks)
    joined = "\n".join(chunk.text for chunk in chunks)
    assert "step79" in joined
    assert "Row29" in joined
    assert "process(item29)" in joined


def test_table_chunk_page_numbers_include_full_range() -> None:
    pages = [
        ParsedPage(1, 600, 800, [ParsedBlock("A | 1", 1, "table")]),
        ParsedPage(2, 600, 800, [ParsedBlock("B | 2", 2, "table")]),
        ParsedPage(3, 600, 800, [ParsedBlock("C | 3", 3, "table")]),
    ]

    chunks = chunk_pages(
        pages,
        source_file="table.pdf",
        source_path="table.pdf",
        file_hash="1" * 64,
        tokenizer=WordTokenizer(),
        max_tokens=50,
        overlap_tokens=5,
    )

    assert len(chunks) == 1
    assert chunks[0].page_numbers == (1, 2, 3)
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 3


def test_heading_counts_against_token_budget() -> None:
    pages = [
        ParsedPage(
            1,
            600,
            800,
            [
                ParsedBlock("One Two Three Four", 1, is_heading=True),
                ParsedBlock(" ".join(f"w{index}" for index in range(30)), 1),
            ],
        )
    ]

    chunks = chunk_pages(
        pages,
        source_file="h.pdf",
        source_path="h.pdf",
        file_hash="2" * 64,
        tokenizer=WordTokenizer(),
        max_tokens=10,
        overlap_tokens=2,
    )

    assert chunks
    assert all(_word_count(chunk.text) <= 10 for chunk in chunks)
    assert all(chunk.text.startswith("One Two Three Four") for chunk in chunks)


def test_heading_only_sections_are_not_lost() -> None:
    pages = [
        ParsedPage(
            1,
            600,
            800,
            [
                ParsedBlock("Chapter One", 1, is_heading=True),
                ParsedBlock("Graph Theory", 1, is_heading=True),
                ParsedBlock("Vertices and edges form a graph.", 1),
                ParsedBlock("Appendix Topics", 1, is_heading=True),
            ],
        )
    ]

    chunks = chunk_pages(
        pages,
        source_file="h.pdf",
        source_path="h.pdf",
        file_hash="3" * 64,
        tokenizer=WordTokenizer(),
        max_tokens=50,
        overlap_tokens=5,
    )

    assert "Chapter One" in chunks[0].section_heading
    assert "Graph Theory" in chunks[0].section_heading
    assert any("Appendix Topics" in chunk.text for chunk in chunks)


def test_garbled_arabic_page_keeps_readable_english() -> None:
    page = ParsedPage(
        page_number=1,
        width=600,
        height=800,
        blocks=[
            ParsedBlock("The graph contains vertices and edges.", 1),
            ParsedBlock("ا ل ع ر ب ي ة ا ل م ح ا ض ر ة", 1),
        ],
        flags=["garbled_arabic"],
    )

    chunks = chunk_pages(
        [page],
        source_file="mixed.pdf",
        source_path="mixed.pdf",
        file_hash="4" * 64,
        tokenizer=WordTokenizer(),
        max_tokens=50,
        overlap_tokens=5,
    )

    assert len(chunks) == 1
    assert "vertices and edges" in chunks[0].text
    assert "ا ل ع" not in chunks[0].text
