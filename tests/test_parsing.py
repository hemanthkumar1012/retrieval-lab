import io
from pathlib import Path

import pytest

docx = pytest.importorskip("docx")
pytest.importorskip("pypdf")
pytest.importorskip("lxml")

from app.parsing import ParseError, _unwrap, parse  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def sample(name):
    return parse(name, (SAMPLES / name).read_bytes())


def test_pdf_sections_are_pages():
    parsed = sample("travel-and-expense-policy.pdf")
    assert parsed.title == "Travel and Expense Policy" and parsed.pages == 3
    assert [s.page for s in parsed.sections] == [1, 2, 3]
    assert "Rs. 6,500 a night" in parsed.sections[1].text


def test_word_sections_follow_headings_and_keep_repeated_table_values():
    by_heading = {s.heading: s.text for s in sample("leave-policy.docx").sections}
    assert "Up to 5 unused days" in by_heading["Carrying leave over"]
    # both cells say "4 weeks"; an early version dropped the second as a duplicate
    assert "Partner | 4 weeks | 4 weeks" in by_heading["Parental leave"]


def test_merged_word_cells_appear_once():
    doc = docx.Document()
    table = doc.add_table(rows=1, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Total"
    table.cell(0, 2).text = "10"
    out = io.BytesIO()
    doc.save(out)
    assert parse("a.docx", out.getvalue()).sections[0].text == "Total | 10"


def test_html_drops_navigation_scripts_and_footer():
    parsed = sample("it-and-security-guide.html")
    text = "\n".join(s.text for s in parsed.sections)
    assert parsed.title == "IT and Security Guide"
    assert "extension 4040" in text
    assert "font-family" not in text and "Internal use only" not in text and "Home" not in text


def test_html_without_paragraph_tags_still_has_text():
    assert "plain words" in parse("a.html", b"<body><div>plain words</div></body>").sections[0].text


def test_markdown_headings_and_code_fences():
    md = b"# Guide\nintro\n## Setup\n```\n# not a heading\n```\nafter"
    parsed = parse("guide.md", md)
    assert parsed.title == "Guide"
    assert [s.heading for s in parsed.sections] == [None, "Setup"]
    assert "# not a heading" in parsed.sections[1].text


def test_wrapped_pdf_lines_are_joined_but_lists_are_kept():
    assert _unwrap("the infor-\nmation is\nhere.\nNext") == "the information is here.\nNext"
    assert _unwrap("Items\n- one\n- two") == "Items\n- one\n- two"


def test_nul_bytes_are_removed():
    assert parse("a.txt", b"a\x00b").sections[0].text == "ab"


@pytest.mark.parametrize("name, data", [
    ("a.exe", b"MZ"), ("noextension", b"x"), ("a.pdf", b"%PDF-1.4 junk"), ("a.docx", b"not a zip"),
    ("empty.txt", b"  \n "), ("empty.html", b""),
])
def test_unusable_files_get_a_readable_error(name, data):
    with pytest.raises(ParseError):
        parse(name, data)


def test_page_limit():
    data = (SAMPLES / "travel-and-expense-policy.pdf").read_bytes()
    with pytest.raises(ParseError, match="limit is 2"):
        parse("a.pdf", data, max_pages=2)
