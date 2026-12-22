"""Turns an uploaded file into sections of plain text that remember where they came from.

    PDF    one section per page, so a citation can say "page 3"
    Word   one section per heading (a .docx has no fixed pages), tables become "a | b | c" rows
    HTML   one section per heading, without navigation, scripts and footers
    text   Markdown headings split .md files, plain text is one section

Unstructured was the first choice here. With its Word support alone it takes the install from
about 217 MB to 580 MB, over the 500 MB a Vercel function may have, and these four formats do
not need its layout models. The price: scanned PDFs are rejected instead of read with OCR.
"""

import codecs
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePath

MAX_UNZIPPED = 60 * 1024 * 1024
SUPPORTED = (".pdf", ".docx", ".html", ".htm", ".md", ".txt")


class ParseError(ValueError):
    """The file cannot be used. The message is written for the person who uploaded it."""


@dataclass
class Section:
    text: str
    page: int | None = None
    heading: str | None = None


@dataclass
class Parsed:
    title: str
    sections: list[Section] = field(default_factory=list)
    pages: int | None = None


_SPACES = re.compile(r"[ \t\u00a0]+")


def _tidy(text: str) -> str:
    text = text.replace("\x00", "")  # Postgres refuses NUL bytes in text
    lines = [_SPACES.sub(" ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _unwrap(text: str) -> str:
    """PDF text breaks at the edge of the page, not at the end of a sentence. Join those lines
    again and keep real breaks: after closing punctuation, or before a bullet or number."""
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)  # hyphen-\nation
    return re.sub(r"(?<![.!?:;\n])\n(?!\n|[-*•▪]|\d+[.)] )", " ", text)


def _by_heading(blocks: list[tuple[str | None, str]]) -> list[Section]:
    """Groups (heading or None, text) blocks: a heading starts a section, the rest joins it."""
    out: list[Section] = []
    heading, lines = None, []

    def close():
        body = _tidy("\n".join(lines))
        if body:
            out.append(Section(body, heading=heading))

    for new_heading, text in blocks:
        if new_heading is not None:
            close()
            heading, lines = _tidy(new_heading) or None, []
        else:
            lines.append(text)
    close()
    return out


def _pdf(data: bytes, max_pages: int) -> Parsed:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ParseError("This PDF is password protected. Remove the password and try again.")
        n = len(reader.pages)
        if n > max_pages:
            raise ParseError(f"This PDF has {n} pages. The limit is {max_pages}.")
        sections = []
        for number, page in enumerate(reader.pages, start=1):
            text = _tidy(_unwrap(_tidy(page.extract_text() or "")))
            if text:
                sections.append(Section(text, page=number))
        title = str((reader.metadata.title if reader.metadata else None) or "")
    except ParseError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
        # broken PDFs fail in many different places inside the reader
        raise ParseError("This PDF could not be read. It may be damaged.") from e
    if not sections:
        raise ParseError("No text found in this PDF. It looks like a scan, and scans are not supported.")
    return Parsed(_tidy(title), sections, pages=n)


def _docx(data: bytes) -> Parsed:
    from docx import Document
    from docx.table import Table

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
                raise ParseError("This Word file is too large once unpacked.")
        doc = Document(io.BytesIO(data))
    except ParseError:
        raise
    except Exception as e:  # python-docx lets zip, XML and key errors through as they are
        raise ParseError("This Word file could not be read. Save it as .docx and try again.") from e

    title, blocks = "", []
    for item in doc.iter_inner_content():
        if isinstance(item, Table):
            for row in item.rows:
                # a merged cell is returned once per column it spans, as the same XML element
                cells = {id(c._tc): _tidy(c.text) for c in row.cells}
                blocks.append((None, " | ".join(t for t in cells.values() if t)))
            continue
        style = item.style.name if item.style is not None else ""
        if style == "Title" and item.text.strip():
            title = title or item.text.strip()
        elif style.startswith("Heading") and item.text.strip():
            blocks.append((item.text, ""))
        else:
            blocks.append((None, item.text))
    return Parsed(_tidy(title or doc.core_properties.title or ""), _by_heading(blocks))


_SKIP = {"script", "style", "noscript", "template", "nav", "header", "footer", "aside", "form",
         "svg", "iframe"}
_HEADINGS = {"h1", "h2", "h3"}
_BLOCKS = {"p", "li", "tr", "pre", "blockquote", "dt", "dd", "figcaption", "h4", "h5", "h6"}


def _html(data: bytes) -> Parsed:
    from lxml import etree, html

    try:
        root = html.document_fromstring(data, parser=html.HTMLParser(encoding=_charset(data)))
    except (etree.LxmlError, ValueError) as e:
        raise ParseError("This web page has no readable content.") from e
    title = root.findtext(".//title") or ""
    body = root.find("body")
    body = root if body is None else body
    for node in list(body.iter()):
        if (not isinstance(node.tag, str) or node.tag in _SKIP) and node.getparent() is not None:
            node.drop_tree()
    main = body.find(".//main")
    if main is None:
        main = body.find(".//article")
    scope = main if main is not None and len(main.text_content()) > 200 else body

    blocks = []
    for node in scope.iter():
        if node.tag in _HEADINGS:
            blocks.append((node.text_content(), ""))
        elif node.tag in _BLOCKS and not any(a.tag in _BLOCKS for a in node.iterancestors()):
            if node.tag == "tr":
                blocks.append((None, " | ".join(_tidy(c.text_content()) for c in node)))
            elif node.tag == "pre":
                blocks.append((None, node.text_content()))
            else:  # line breaks in the source mean nothing in HTML
                blocks.append((None, " ".join(node.text_content().split())))
    sections = _by_heading(blocks)
    if not sections:  # pages built from bare <div>s
        text = _tidy(scope.text_content())
        sections = [Section(text)] if text else []
    return Parsed(_tidy(title), sections)


def _charset(data: bytes) -> str:
    found = re.search(rb"charset=[\"']?([\w-]+)", data[:2048], re.I)
    if found:
        try:
            return codecs.lookup(found[1].decode("ascii")).name
        except (LookupError, UnicodeDecodeError):
            pass
    return "utf-8"


def _text(data: bytes, markdown: bool) -> Parsed:
    text = data.decode("utf-8-sig", errors="replace")
    if not markdown:
        body = _tidy(text)
        return Parsed("", [Section(body)] if body else [])
    title, blocks, in_code = "", [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        found = None if in_code else re.match(r"(#{1,3})\s+(.+)", line)
        if found and len(found[1]) == 1 and not title:
            title = found[2].strip()
        elif found:
            blocks.append((found[2], ""))
        else:
            blocks.append((None, line))
    return Parsed(_tidy(title), _by_heading(blocks))


def parse(filename: str, data: bytes, max_pages: int = 60) -> Parsed:
    name = PurePath(filename.replace("\\", "/")).name
    ext = PurePath(name).suffix.lower()
    if ext not in SUPPORTED:
        raise ParseError("Use a PDF, Word (.docx), HTML, Markdown or text file.")
    if ext == ".pdf":
        parsed = _pdf(data, max_pages)
    elif ext == ".docx":
        parsed = _docx(data)
    elif ext in (".html", ".htm"):
        parsed = _html(data)
    else:
        parsed = _text(data, markdown=ext == ".md")
    if not parsed.sections:
        raise ParseError("No text found in this file.")
    parsed.title = (parsed.title or PurePath(name).stem.replace("_", " ").replace("-", " "))[:200]
    return parsed
