from cleaner import clean_pages, normalize_text
from parser import ParsedBlock, ParsedPage


def test_removes_repeated_header_and_numbered_footer_by_page_region() -> None:
    pages = [
        ParsedPage(
            page_number=1,
            width=600,
            height=800,
            blocks=[
                ParsedBlock("University Course 101", 1, bbox=(20, 10, 250, 30)),
                ParsedBlock("Slide 1", 1, bbox=(520, 770, 580, 790)),
                ParsedBlock("A path connects vertices.", 1, bbox=(30, 180, 400, 220)),
            ],
        ),
        ParsedPage(
            page_number=2,
            width=600,
            height=800,
            blocks=[
                ParsedBlock("University Course 101", 2, bbox=(20, 10, 250, 30)),
                ParsedBlock("Slide 2", 2, bbox=(520, 770, 580, 790)),
                ParsedBlock("A cycle starts and ends at the same vertex.", 2, bbox=(30, 180, 450, 220)),
            ],
        ),
    ]

    cleaned = clean_pages(pages)

    assert all("University Course 101" not in page.text for page in cleaned)
    assert all("Slide " not in page.text for page in cleaned)
    assert "A path connects vertices." in cleaned[0].text
    assert "A cycle starts" in cleaned[1].text


def test_arabic_normalization_removes_diacritics_and_tatweel_only() -> None:
    normalized = normalize_text(
        "\u0627\u0644\u0652\u0639\u064e\u0631\u064e\u0628\u0650\u064a\u0651\u064e\u0629"
        "\u0640 Python O(n^2)"
    )

    assert normalized == "\u0627\u0644\u0639\u0631\u0628\u064a\u0629 Python O(n^2)"


def test_repairs_hard_wraps_without_joining_sentences_or_list_items() -> None:
    page = ParsedPage(
        page_number=1,
        width=600,
        height=800,
        blocks=[
            ParsedBlock(
                "The adjacency representa-\ntion stores each vertex.\n"
                "A sentence ends here.\nAnother starts here.\n"
                "1. First step\n2. Second step",
                1,
            )
        ],
    )

    cleaned = clean_pages([page])
    text = cleaned[0].text

    assert "representation stores" in text
    assert "A sentence ends here.\nAnother starts here." in text
    assert "1. First step\n2. Second step" in text


def test_tall_main_block_repeated_first_line_is_kept() -> None:
    pages = [
        ParsedPage(
            page_number=1,
            width=600,
            height=800,
            blocks=[
                ParsedBlock(
                    "Introduction to graphs\nVertices and edges on page one.",
                    1,
                    bbox=(30, 50, 550, 700),
                )
            ],
        ),
        ParsedPage(
            page_number=2,
            width=600,
            height=800,
            blocks=[
                ParsedBlock(
                    "Introduction to graphs\nPaths and cycles on page two.",
                    2,
                    bbox=(30, 50, 550, 700),
                )
            ],
        ),
    ]

    cleaned = clean_pages(pages)

    assert all("Introduction to graphs" in page.text for page in cleaned)
    assert "Vertices and edges" in cleaned[0].text
    assert "Paths and cycles" in cleaned[1].text


def test_oversized_margin_block_is_not_boilerplate() -> None:
    pages = [
        ParsedPage(
            page_number=number,
            width=600,
            height=800,
            blocks=[
                ParsedBlock(
                    "Repeated course banner\nwith a second line",
                    number,
                    bbox=(30, 10, 550, 100),
                ),
                ParsedBlock(f"Body {number}.", number, bbox=(30, 300, 400, 330)),
            ],
        )
        for number in (1, 2)
    ]

    cleaned = clean_pages(pages)

    assert all("Repeated course banner" in page.text for page in cleaned)
