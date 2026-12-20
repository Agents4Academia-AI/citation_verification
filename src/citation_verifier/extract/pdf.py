"""
extract/pdf.py — the PDF fallback ingestion path.

Used when no LaTeX e-print is available (``source.tex_available`` is ``False``).
PDFs are noisier than LaTeX (no exact ``\\cite`` anchors, OCR/column artifacts),
so this extractor is best-effort: it splits the document into a *body* and a
*reference list*, parses numbered/keyed reference entries from the list, scans
the body for in-text citation markers, and pairs each marker with its
surrounding sentence. It emits the SAME ``CitationRecord`` stub shape as the
LaTeX extractor (key + ``claim`` + ``cited_as``; judged axes at defaults).

Text extraction:
  * Preferred: ``pypdf`` (lazy import; in the ``sources`` story it ships, but it
    is optional — absence degrades, never crashes).
  * Documented minimal path when ``pypdf`` is missing: a sidecar ``<pdf>.txt``
    (e.g. produced by ``pdftotext`` or the Claude Code ``Read`` tool dumping the
    PDF to text) is used if present. With neither, ``extract`` returns ``[]``.

No network and no heavy imports at module import time.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from ..bibnotes import author_note, without_author_note
from ..interfaces import PaperSource
from ..schema import CitationRecord, CitedAs, Claim, Paper
from ..venues import is_preprint, venue_ids
from .latex import TABLE_NOTE, _split_authors, make_claim_id, publication_year
from .pdf_links import extract_link_citations, extract_text_citations
from .pdf_refs import extract_reference_sections
from .sentences import heading_title, is_heading_line, section_at, sentence_span

__all__ = [
    "PdfExtractor", "extract_pdf_text", "load_pdf_references", "load_pdf_reference_sections",
]


# ───────────────────────────────────────────────────────────────
# Text extraction (pypdf, else sidecar .txt)
# ───────────────────────────────────────────────────────────────
def extract_pdf_text(pdf_path: str | Path) -> str:
    """Return the full text of a PDF, or ``""`` if it cannot be read.

    Tries ``pypdf`` first (lazy import). If unavailable or it fails, falls back
    to a sidecar ``<pdf>.txt`` file. Always fails soft.
    """
    path = Path(pdf_path)
    if not path.is_file():
        return _read_sidecar(path)
    # Try every available extractor and keep the text that parses the reference
    # list best. PyMuPDF often has better two-column reading order, while pypdf
    # sometimes preserves intra-reference spaces better; either can be the right
    # answer for a given PDF.
    candidates = [
        _normalize_pdf_text(text)
        for text in (_text_via_pymupdf(path), _text_via_pypdf(path))
        if text.strip()
    ]
    if candidates:
        return max(candidates, key=_reference_parse_score)
    return _read_sidecar(path)


def _reference_parse_score(text: str) -> tuple[int, int, int, int, int]:
    """Score extracted text by how well its reference list parses.

    This is deliberately source-agnostic: it rewards complete structured fields
    and penalizes glued-token artifacts, so the extractor choice generalizes
    beyond a single paper.
    """
    _, ref_block = split_body_and_references(text)
    refs = parse_reference_block(ref_block)
    complete = sum(bool(c.authors and c.title and c.year) for c in refs.values())
    has_id = sum(bool(c.doi or c.arxiv_id or c.url) for c in refs.values())
    title_chars = sum(len(c.title or "") for c in refs.values())
    glued_penalty = sum(_glued_reference_penalty(c.raw or "") for c in refs.values())
    return (complete, len(refs), has_id, -glued_penalty, title_chars)


def _glued_reference_penalty(raw: str) -> int:
    """Count no-space author/title artifacts common in PDF extraction."""
    return len(
        re.findall(
            r"(?:[A-Za-zÀ-ÖØ-öø-ÿ]{3,}[A-Z]{1,4}[,.](?=[A-ZÀ-ÖØ-Þ])|"
            r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Z]\.[A-ZÀ-ÖØ-Þ])",
            raw or "",
        )
    )


def _text_via_pymupdf(path: Path) -> str:
    """Extract text with PyMuPDF in **reading order**. ``""`` if unavailable.

    Naive ``sort=True`` interleaves two-column layouts (reference 1 from the left
    column lands on the same line as reference 23 from the right), which destroys
    the numbered reference list. :func:`_reading_order` instead separates full-width
    spans (title, abstract, single-column section headers, wide tables) from the two
    body columns and emits ``top spans → left column → right column → bottom spans``
    — correct order for the common scholarly layout, so claim sentences and the
    reference list are not scrambled.
    """
    try:
        import fitz  # PyMuPDF — optional; far better than pypdf when present
    except Exception:
        return ""
    try:
        from .pdf_margin import content_clip

        pages: list[str] = []
        with fitz.open(str(path)) as doc:
            for page in doc:
                # Without a review template's line numbers (see pdf_margin).
                blocks = [b for b in page.get_text("blocks", clip=content_clip(page)) if b[4].strip()]
                pages.append("\n".join(_reading_order(blocks, page.rect.width)))
        return "\n".join(pages).strip()
    except Exception:
        return ""


def _reading_order(blocks: list, page_width: float) -> list[str]:
    """Order PyMuPDF text blocks for a 1-or-2-column scholarly page.

    Blocks at least 72% of the page wide are treated as full-width spans (title,
    abstract, single-column section headers, wide tables) and kept around the two
    columns: those in the top fifth of the page come first, the rest last. The
    remaining blocks are split into left/right columns by their horizontal centre
    and read top-to-bottom. Returns the block texts in reading order.
    """
    if not blocks:
        return []
    mid = page_width / 2
    full = [b for b in blocks if (b[2] - b[0]) >= 0.72 * page_width]
    cols = [b for b in blocks if (b[2] - b[0]) < 0.72 * page_width]
    left = sorted([b for b in cols if (b[0] + b[2]) / 2 < mid], key=lambda b: (round(b[1]), b[0]))
    right = sorted([b for b in cols if (b[0] + b[2]) / 2 >= mid], key=lambda b: (round(b[1]), b[0]))
    max_y = max(b[3] for b in blocks)
    top_full = sorted([b for b in full if b[3] < 0.22 * max_y], key=lambda b: (round(b[1]), b[0]))
    bottom_full = sorted([b for b in full if b[3] >= 0.22 * max_y], key=lambda b: (round(b[1]), b[0]))
    return [b[4] for b in (top_full + left + right + bottom_full)]


def _text_via_pypdf(path: Path) -> str:
    """Extract text with pypdf (the always-available floor). ``""`` on failure."""
    try:
        from pypdf import PdfReader  # lazy: optional dependency
    except Exception:
        return ""
    try:
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    except Exception:
        return ""


# Line-break hyphenation: "knowl- edge" / "Lan-\nguage" -> "knowledge" / "Language".
# Only join when a lowercase letter follows (real compounds like "state-of-the-art"
# or "GPT-3" have no following lowercase-after-whitespace and are preserved).
_DEHYPHEN_RE = re.compile(r"(?<=[A-Za-z])-\s+(?=[a-z])")
# A combining diacritic stranded after whitespace ("Yeti ̧stiren" for the surname
# "Yetiştiren") — a despacing/encoding artifact that splits a name and blocks the
# author parser. Drop the stray space+mark so the two halves of the name rejoin.
_ORPHAN_COMBINING_RE = re.compile(r"\s+[\u0300-\u036f]+")
# Restore a space after a separator inside a de-spaced run ("11.YangZ" -> "11. YangZ").
_SEP_RESPACE_RE = re.compile(r"([.,;])(?=[A-Za-z0-9])")
_GLUED_AUTHOR_INITIAL_RE = re.compile(
    r"\b([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ]{1,})([A-Z]{1,3})(?=\b|[,.;])"
)


def _normalize_pdf_text(text: str) -> str:
    """Repair four common PDF text artifacts that wreck downstream grounding.

    1. **Ligatures / compatibility glyphs** — NFKC folds ``ﬁ``/``ﬂ`` etc. back to
       ``fi``/``fl`` so a cited title ("Efﬁcient") matches its canonical form.
    2. **Orphaned combining marks** — a diacritic stranded after a space
       ("Yeti ̧stiren") is dropped so the split surname rejoins ("Yetistiren").
    3. **De-hyphenation** — pypdf keeps the hyphen of a word split across a line
       break ("Lan- guage"), so cited titles never match their canonical form.
    4. **Character-spacing** — some lines come out with a space between every
       glyph ("1 1 .Y a n gZ ,G a nZ"), which hides the reference number from the
       entry parser and garbles the authors. Collapsed per line (only on lines
       that are clearly char-spaced), so normal prose is untouched.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _ORPHAN_COMBINING_RE.sub("", text)
    text = _DEHYPHEN_RE.sub("", text)
    return "\n".join(_despace_line(line) for line in text.split("\n"))


def _despace_line(line: str) -> str:
    """Collapse pypdf character-spacing on a single line; leave normal lines as-is.

    A line is treated as char-spaced only when it has many tokens and at least
    half are single characters — a signature normal academic prose never has.
    """
    toks = [t for t in line.split(" ") if t]
    singles = sum(len(t) == 1 for t in toks)
    # Char-spaced lines have many single-char tokens; the comma/period merges
    # (",G", ".Y") keep the ratio below 0.5, so gate on an absolute floor too.
    if len(toks) < 6 or singles < 5 or singles / len(toks) < 0.4:
        return line
    joined = _SEP_RESPACE_RE.sub(r"\1 ", "".join(line.split(" "))).strip()
    return _split_glued_author_initials(joined)


def _split_glued_author_initials(line: str) -> str:
    """Repair char-spaced author tokens like ``YangZ`` -> ``Yang Z``."""
    m = re.match(r"^(\s*(?:\d+\.\s*|\[\d+\]\s*)?)([^.]{1,260})(\.\s*)(.*)$", line)
    if not m:
        return line
    prefix, authors, sep, rest = m.groups()
    if "," not in authors and len(authors.split()) > 3:
        return line
    authors = _GLUED_AUTHOR_INITIAL_RE.sub(r"\1 \2", authors)
    return f"{prefix}{authors}{sep}{rest}"


def _read_sidecar(pdf_path: Path) -> str:
    """Read a ``<pdf>.txt`` sidecar (the documented pypdf-free path)."""
    sidecar = pdf_path.with_suffix(".txt")
    if sidecar.is_file():
        try:
            return sidecar.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return ""
    return ""


# ───────────────────────────────────────────────────────────────
# Reference-list parsing
# ───────────────────────────────────────────────────────────────
_REF_HEADING_RE = re.compile(
    r"\n\s*(?:references|bibliography|works cited)\s*\n", re.IGNORECASE
)
# A numbered reference entry start: "[12] " or "12. " at line start.
_NUM_ENTRY_RE = re.compile(r"(?m)^\s*(?:\[(\d{1,3})\]|(\d{1,3})\.)\s+")
# Trailing journal boilerplate that follows the last reference and would otherwise
# be absorbed into it ("Publisher's Note …", "Springer Nature remains neutral …").
_REF_TAIL_RE = re.compile(
    r"\b(?:Publisher['’]?s\s+Note|Springer\s+Nature\s+remains|author\s+self-archiving)",
    re.IGNORECASE,
)
# arXiv id in either the "arXiv:2102.00182" form, a URL form
# "arxiv.org/abs/2102.00182" / "arxiv.org/pdf/2102.00182(.pdf)" (optional v-suffix,
# or old-style "math/0211159"), or the DBLP/Semantic-Scholar BibTeX form
# "ArXiv, abs/1706.04599" / "CoRR, abs/1412.6980". Many bibliographies cite only the URL.
# An old-style number is also taken without its archive ("arXiv:0507025", YYMMNNN from
# 9108 to 0703): the resolver looks it up in every archive.
_ARXIV_RE = re.compile(
    r"(?:arXiv:\s*|arxiv\.org/(?:abs|pdf)/|\b(?:arXiv|CoRR)\s*[,.]?\s*(?:preprint\s*)?abs/)"
    r"([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z\-]+/\d{7}"
    r"|(?:9[1-9]|0[0-7])(?:0[1-9]|1[0-2])\d{3}(?:v\d+)?(?![\d.]))",
    re.IGNORECASE,
)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", re.IGNORECASE)
# A URL, tolerating PDF spaces injected after a structural "." / "-" / "/" when the
# next fragment is a lowercase/digit continuation ("https://deepmind. google/genie- 2",
# "https://qwenlm. github. io/blog"). Prose after a URL opens with a capital ("… .
# In Proceedings"), so it is never swallowed. _despace_url removes the captured spaces.
_URL_RE = re.compile(r"https?://[^\s]+(?:(?<=[.\-/])\s+[a-z0-9][^\s]*)*")


def _despace_url(raw: str) -> str:
    """Drop the PDF-injected spaces _URL_RE tolerated inside a URL."""
    return re.sub(r"(?<=[.\-/])\s+(?=[a-z0-9])", "", raw)
_YEAR_RE = re.compile(r"\b(19|20)\d{2}[a-z]?\b")


def split_body_and_references(text: str) -> tuple[str, str]:
    """Split full text into ``(body, references_block)`` at the last heading.

    If no References heading is found, the whole text is treated as body and the
    references block is empty.
    """
    matches = list(_REF_HEADING_RE.finditer(text))
    if not matches:
        return text, ""
    split_at = matches[-1].end()
    return text[: matches[-1].start()], text[split_at:]


def _is_dense_numbering(starts: list[re.Match]) -> bool:
    """True when ``[N]`` / ``N.`` line-starts form a real numbered reference list.

    An unnumbered (author-year) bibliography can still contain a few stray ``N.``
    line-starts — a wrapped DOI (``…acl-long.\\n427. URL``) or an appendix list
    (``1. … 2. …``). A genuine numbered list is a DENSE sequence (most of ``1..N``
    present); a handful of strays across a wide span is not, so we fall back to the
    blank-line split instead of collapsing the whole bibliography into junk entries.
    """
    nums = sorted(int(m.group(1) or m.group(2)) for m in starts)
    if len(nums) < 3:
        return False
    span = nums[-1] - nums[0] + 1
    return len(nums) >= 0.6 * span


def parse_reference_block(ref_block: str) -> dict[str, CitedAs]:
    """Parse a PDF reference list into ``{cite_key: CitedAs}``.

    Numbered entries get keys ``ref-<n>`` matching the in-text ``[n]`` marker.
    If the list is not numbered, entries get sequential ``ref-1``, ``ref-2`` …
    keys (best-effort; in-text pairing will be weaker). Fails soft to ``{}``.
    """
    if not ref_block.strip():
        return {}
    # Drop trailing publisher/copyright boilerplate so it isn't glued onto the
    # last reference's body (e.g. ref-89 absorbing the "Publisher's Note …" trailer).
    tail = _REF_TAIL_RE.search(ref_block)
    if tail:
        ref_block = ref_block[: tail.start()]

    starts = list(_NUM_ENTRY_RE.finditer(ref_block))
    out: dict[str, CitedAs] = {}

    if _is_dense_numbering(starts):
        for i, m in enumerate(starts):
            num = m.group(1) or m.group(2)
            body_start = m.end()
            body_end = starts[i + 1].start() if i + 1 < len(starts) else len(ref_block)
            body = _clean_ref_body(ref_block[body_start:body_end])
            if body:
                out[f"ref-{num}"] = _parse_ref_entry(body)
    else:
        # Unnumbered: split on blank lines, sequential keys.
        chunks = [c.strip() for c in re.split(r"\n\s*\n", ref_block) if c.strip()]
        for i, chunk in enumerate(chunks, start=1):
            body = _clean_ref_body(chunk)
            out[f"ref-{i}"] = _parse_ref_entry(body)
    return out


def _references_from_layout(pdf_path: str | Path) -> dict[str, CitedAs]:
    """Primary bibliography parse via the layout-aware extractor (:mod:`pdf_refs`).

    Reads the PDF's geometry — column reading order, hanging-indent segmentation,
    font-gated section stops, baseline-merged lines — so numbered (journal) *and*
    author-year (conference) bibliographies are parsed by one path. Each entry's
    text is then read into structured fields by :func:`_parse_ref_entry`.

    Returns ``{}`` when PyMuPDF is unavailable or no reference section is found;
    :meth:`PdfExtractor.extract` then falls back to :func:`parse_reference_block`
    over the flat text (the always-available floor).
    """
    sections = _sections_from_layout(pdf_path)
    return sections[0] if sections else {}


def _sections_from_layout(pdf_path: str | Path) -> list[dict[str, CitedAs]]:
    """Every reference list of the PDF, parsed, each keyed by its own ``ref-<n>``."""
    out: list[dict[str, CitedAs]] = []
    for entries in extract_reference_sections(pdf_path):
        parsed: dict[str, CitedAs] = {}
        for cite_key, body in entries:
            body = _clean_ref_body(body)
            if body:
                parsed[cite_key] = _parse_ref_entry(body)
        if parsed:
            out.append(parsed)
    return out


def section_key(index: int, key: str) -> str:
    """The document-wide key of entry ``key`` in reference list number ``index`` (0-based).

    The paper's own list keeps the plain ``ref-<n>`` every consumer already knows. A
    later list — an appendix's or a supplement's, numbered from 1 again — is prefixed so
    its ``[3]`` and the main text's ``[3]`` stay two different references: ``s2-ref-3``.
    """
    return key if index == 0 else f"s{index + 1}-{key}"


def _alnum(text: str) -> tuple[str, list[int]]:
    """``text`` reduced to lowercase letters and digits, with each one's index in ``text``.

    The layout parser and the flat text extractor read the same PDF and disagree about
    everything else — spaces, hyphenation at line ends, ligatures, where a diacritic
    landed. Stripped to alphanumerics they agree, so a passage from one can be located
    in the other.
    """
    chars: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        for part in unicodedata.normalize("NFKD", ch):
            if part.isalnum() and not unicodedata.combining(part):
                chars.append(part.lower())
                index.append(i)
    return "".join(chars), index


_ANCHOR = 24      # alphanumerics of an entry used to find it in the flat text
_ANCHOR_REACH = 600  # how far past a heading its list's first entry may start


def _locate_sections(
    text: str, sections: list[dict[str, CitedAs]]
) -> list[tuple[int, int | None]] | None:
    """Where each reference list sits in the flat text: ``(heading_start, list_end)``.

    A list is found by its own first entry appearing right after a ``References``
    heading, and its end by its last entry. ``list_end`` is ``None`` when the last entry
    cannot be found; the whole result is ``None`` when any list's START cannot — the
    caller then keeps the single-list behaviour rather than guess at boundaries.
    """
    import bisect  # noqa: PLC0415 — only needed on this path

    heads = list(_REF_HEADING_RE.finditer(text))
    if not heads or not sections:
        return None
    norm, index = _alnum(text)
    spans: list[tuple[int, int | None]] = []
    floor = 0  # raw offset the next heading must come after
    for refs in sections:
        entries = list(refs.values())
        first = _alnum(entries[0].raw or "")[0][:_ANCHOR]
        last = _alnum(entries[-1].raw or "")[0][-_ANCHOR:]
        if len(first) < 12:
            return None
        found: tuple[int, int] | None = None
        for m in heads:
            if m.start() < floor:
                continue
            n0 = bisect.bisect_left(index, m.end())
            hit = norm.find(first, n0, n0 + _ANCHOR_REACH + len(first))
            if hit != -1:
                found = (m.start(), hit)
                break
        if found is None:
            return None
        start, n_first = found
        end: int | None = None
        if len(last) >= 12:
            n_last = norm.find(last, n_first)
            if n_last != -1:
                end = index[n_last + len(last) - 1] + 1
        spans.append((start, end))
        floor = end if end is not None else start + 1
    return spans


def load_pdf_reference_sections(
    pdf_path: str | Path, *, text: str | None = None
) -> tuple[list[dict[str, CitedAs]], list[str]]:
    """Every reference list of a PDF, and the stretch of text each one answers.

    Returns ``(sections, bodies)`` of equal length. ``sections[0]`` is the paper's own
    bibliography and ``bodies[0]`` the text before it; a further section is the list of an
    appendix or supplement and its body is the text BETWEEN the previous list and its
    own heading — the appendix that cites it. Keys are local to each section
    (``ref-<n>``); use :func:`section_key` for a document-wide key.

    A supplement's bibliography restarts at ``[1]``. Reading only the last list in the
    file (as this did) bound every ``[n]`` of the MAIN text to the supplement's n-th
    entry — each claim checked against a paper it never cited — and scanned the main
    reference list itself as if it were body text.

    Degrades to the single-list reading whenever the lists cannot be placed in the text:
    one section (the last one found, as before) and the text before the last heading.
    """
    if text is None:
        text = extract_pdf_text(pdf_path)
    text = text or ""
    sections = _sections_from_layout(pdf_path)
    if not sections:  # no PyMuPDF / no layout section: the flat-text floor
        body, block = split_body_and_references(text)
        flat = parse_reference_block(block)
        return ([flat], [body]) if flat else ([], [body])
    spans = _locate_sections(text, sections)
    if spans is None:
        return [sections[-1]], [split_body_and_references(text)[0]]
    bodies = [text[: spans[0][0]]]
    for prev, cur in zip(spans, spans[1:], strict=False):
        bodies.append(text[prev[1] : cur[0]] if prev[1] is not None else "")
    return sections, bodies


def load_pdf_references(pdf_path: str | Path, *, text: str | None = None) -> dict[str, CitedAs]:
    """The PDF's references as one map: ``ref-<n>`` for the paper's own list, and
    ``s2-ref-<n>`` … for the list of an appendix or supplement (see :func:`section_key`).

    Primary: the layout-aware parse straight from the PDF geometry. Falls back to the
    flat-text reference block only when PyMuPDF cannot run (a sidecar ``.txt``). ``text``
    is the already-extracted document text, when the caller has it.
    """
    sections, _bodies = load_pdf_reference_sections(pdf_path, text=text)
    return {section_key(i, k): v for i, refs in enumerate(sections) for k, v in refs.items()}


def _clean_ref_body(text: str) -> str:
    """Normalize whitespace inside one reference entry without changing content."""
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    # Rejoin a surname the glyph-spacer split across a transliteration apostrophe
    # ("Murakhovs’ ka" -> "Murakhovs’ka"): the stray space made the lowercase tail
    # look like a title word, so the author/title boundary landed inside the name.
    text = re.sub(r"(?<=[A-Za-z])(['’])\s+(?=[a-z])", r"\1", text)
    # Heal a hyphenated name/compound the line-break split with a *capitalized* tail
    # ("Ming- Hsuan" -> "Ming-Hsuan", "Transformer- XL"). _DEHYPHEN_RE removes the
    # hyphen only for a lowercase tail (word-wrap "Lan- guage"); a capital tail is a
    # real hyphen it keeps — but the leftover space breaks the author tokenizer, so a
    # 30-author "…, and X." list silently fails and the venue leaks in as the title.
    text = re.sub(r"(?<=[A-Za-z])-\s+(?=[A-Z])", "-", text)
    # Drop a trailing "cited on pages" back-reference some templates print after the
    # year ("…, 2017.2,17" / "…, 2025.6") — anchored to the end so it never touches
    # a mid-string arXiv id (e.g. "2503.18892").
    return re.sub(r"(?<=\d)\.\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*$", "", text).strip()


# Connectors that join names in an author list — a name followed by one of these
# is still inside the authors, not the start of the title.
_NAME_CONNECTORS = {"and", "&", "et"}

# One surname-initial author, e.g. "Ferrucci DA", "Chu-Carroll J", "Hakkani-Tur D"
# (a single, optionally hyphenated, surname followed by 1–4 capital initials).
_VANCOUVER_AUTHOR = r"[A-Z][A-Za-z'’-]+\s+(?:[A-Z]\.?-?){1,4}"
# A full surname-initial author run: authors joined by commas/"and", optionally
# closed by "et al", then the period that opens the title. "et al" is captured here
# (and stripped below) so it never leaks into a name, and the title-opening period
# is left for the boundary — so a title may legitimately start with a capital
# ("Building Watson:") or acronym ("GPT-3.5-turbo:") without leaking into authors.
_AUTHOR_RUN_RE = re.compile(
    rf"^\s*(?P<authors>{_VANCOUVER_AUTHOR}"
    rf"(?:\s*(?:,|\band\b)\s*{_VANCOUVER_AUTHOR})*(?:\s*,?\s+et\s+al)?)"
    r"\.\s+(?=[A-Z0-9])(?P<rest>.+)",
    re.DOTALL,
)
_ETAL_TAIL_RE = re.compile(r"\s*,?\s+et\s+al\.?$", re.IGNORECASE)

# Author-year style ("Surname, I., Surname, I., … [and Surname, I.] [et al]. Title"),
# the dominant conference bibliography form (ICLR/ICML/NeurIPS). It differs from
# Vancouver in that a comma sits *between the surname and its initials* — so the
# whole-comma → " and " split Vancouver relies on would tear "Azerbayev, Z." into
# two names. Each initial must carry its period: a *bare* capital begins the title
# ("Huet, G. P. The calculus …"), so requiring the period keeps the author run from
# swallowing the first title word.
# Initials like "Z.", "G. P.", "M.-A.", and "K.- F." (a despacing artifact puts a
# space after the hyphen) — tolerate optional whitespace around the hyphen.
# An initials group after the surname: "J.", "P. J.", "S.-T.", and the lowercase
# Korean romanization "J.-w." / "j.-h." — each initial keeps its period (so a title
# word can't pose as one). The surname still starts uppercase, so a title fragment
# ("Method, e.g. …") can't open an author run.
_AY_INITS = r"(?:[A-Za-z]\.(?:\s*-\s*[A-Za-z]\.?)*\s*){1,4}"
# A surname may span several words — a compound family name or a nobiliary particle
# ("Van Der Maaten", "Gontijo Lopes", "Karagol Ayan", "de la Cruz") — all kept before
# the comma that introduces the initials. The trailing ",<initials>" anchors the run,
# so a multi-word surname can't overshoot into a following name or a title.
_AY_SURNAME = (
    r"[A-Z][\w'’`-]+"
    r"(?:\s+(?:[A-Z][\w'’`-]+|van|von|der|den|del|della|de|di|da|du|dos|la|le))*"
)
_AY_NAME = rf"{_AY_SURNAME},\s*{_AY_INITS}"
# Names are comma- OR semicolon-separated ("Cai, H.; Zhang, P.; and Yuan, T." —
# the AAAI/IEEE style); the comma-after-surname in _AY_NAME keeps this from firing
# on Vancouver ("Surname I"), so allowing ";" only widens it to semicolon lists.
_AY_RUN_RE = re.compile(
    rf"^\s*(?P<authors>{_AY_NAME}(?:\s*[,;]?\s*(?:and\s+)?{_AY_NAME})*"
    rf"(?:\s*[,;]?\s+et\s+al\.?)?)\s*(?P<rest>[A-Z0-9].+)$",
    re.DOTALL,
)


# What follows a "Surname, I." run when the run was a misreading: a given-name-first list
# with abbreviated co-authors — "Anastasios Nikolas Angelopoulos, E. Candes, and R.
# Tibshirani." — matches "<multi-word surname>, <initial>" at its start, and the rest of
# the author list ("Candes, and R. Tibshirani") was then taken for the title's opening.
# The first author became "Anastasios Nikolas Angelopoulos, E.", bound to nothing, and
# would have been reported as a first-author mismatch. The surname may open with a
# particle: "Michel Caffarel, P. Del Moral, and Luc de Montella." read "Michel Caffarel,
# P." as one author and "Del Moral, and Luc de Montella" as the title.
_AUTHOR_LIST_GOES_ON_RE = re.compile(
    r"(?:(?:[Vv]an|[Vv]on|[Dd]er|[Dd]en|[Dd]el|[Dd]ella|[Dd]e|[Dd]i|[Dd]a|[Dd]u|[Dd]os|[Ll]a|[Ll]e)\s+)*"
    r"[A-Z][\w'’`-]+(?:\s*,\s*and\s+[A-Z]|\s+and\s+[A-Z]\.|\s*,\s*[A-Z]\.\s*[A-Z][a-z])"
)


def _split_ay_authors(author_str: str) -> list[str]:
    """Split an author-year run into ``["Surname, I.", …]`` (surname+initials kept whole)."""
    author_str = _ETAL_TAIL_RE.sub("", author_str)
    units = re.findall(rf"{_AY_SURNAME},\s*{_AY_INITS}", author_str)
    return [re.sub(r"\s+", " ", u).strip().strip(",").strip() for u in units]


# Given-name-first authors ("Serina Chang, Ashton Anderson, and Jake M Hofman.
# Title" — the NeurIPS/arXiv style with full first names). A token is a capitalized
# word — accent-tolerant ("Jörg", "Loáiciga"), hyphen-joined even when the second
# part is lowercase ("Wen-tau"), apostrophe-joined ("O’Neil"), or a bare initial
# ("M.", "D."). A name is 2–4 tokens, allowing a lowercase nobiliary particle
# ("Niels van Berkel"). `_NAME_LETTER` is any Unicode letter (not just A–Z).
_NAME_LETTER = r"[^\W\d_]"
_GNF_TOKEN = rf"[A-ZÀ-Þ]{_NAME_LETTER}*(?:[-’']{_NAME_LETTER}+)*\.?"
_GNF_PARTICLE = r"(?:van|von|der|den|del|della|de|di|da|du|dos|la|le|bin|al)"
_GNF_NAME = rf"{_GNF_TOKEN}(?:\s+(?:{_GNF_PARTICLE}\s+)*{_GNF_TOKEN}){{1,3}}"
# The last author after "and"/"&" may be a mononym/handle ("… and Vinci. Title").
_GNF_MONONYM = rf"[A-ZÀ-Þ]{_NAME_LETTER}+(?:[-’']{_NAME_LETTER}+)*"
_GNF_LAST = rf"(?:{_GNF_NAME}|{_GNF_MONONYM})"
_TITLE_START = r"[A-Z0-9“”\"‘’'(]"  # a title may open with a capital, digit, quote, or paren
# Author lists end at an unambiguous boundary before the title — "et al." or
# ", and <Name>." — so the title may start with any capital/digit without leaking.
# Comma separators keep each name from greedily eating the next, so neither the
# leading list nor the title overshoots.
# After the first name, a name may carry words printed in lower case — "Yun chen Chen",
# "Oded teht sun", "C. J. H. un", or "yelong shen" whole — as an index or an author's own
# spelling has it. The first name and the last (after "and") stay capitalised: those are
# what tell a list of people from an entry that opens with its title ("Proper scoring
# rules and Bregman divergences. Bernoulli") — a lower-case word is never allowed there.
_GNF_LOWER = r"(?!(?:and|et|al|in|of|on|the|for|with|to|from|by|via|a|an)\b)[a-zß-ÿ]{2,}(?:[-’'][a-zß-ÿ]+)*"
_GNF_LOOSE_NAME = (
    rf"(?:{_GNF_TOKEN}|{_GNF_LOWER})(?:\s+(?:{_GNF_PARTICLE}\s+)*(?:{_GNF_TOKEN}|{_GNF_LOWER})){{1,3}}"
)
_GNF_ETAL_RE = re.compile(
    rf"^\s*(?P<authors>{_GNF_NAME}(?:\s*,\s*{_GNF_LOOSE_NAME})*)\s*,?\s+et\s+al\.\s+(?P<rest>{_TITLE_START}.+)$",
    re.DOTALL,
)
_GNF_AND_RE = re.compile(
    rf"^\s*(?P<authors>{_GNF_NAME}(?:\s*,\s*{_GNF_LOOSE_NAME})*\s*,?\s+(?:and|&)\s+{_GNF_LAST})"
    rf"\.\s+(?P<rest>{_TITLE_START}.+)$",
    re.DOTALL,
)
# A lone given-name-first author ("Harrison Chase. Langchain …"): 2–3 full-word
# Title-case tokens (optional middle initial) then ". " + title. Full words (each
# [A-Z][a-z]+) distinguish it from a Vancouver "Surname I." (whose last token is a
# bare initial), so this never fires on the numbered/Vancouver style. The first token
# may be hyphenated ("Chin-Yew Lin", "Wen-tau Yih") — else a single hyphenated-given-
# name author stays unsplit and the whole reference lands in authors[0].
_GNF_SOLO_RE = re.compile(
    r"^\s*(?P<authors>[A-Z][a-z]+(?:[-'’][A-Za-z][a-z]*)*"
    r"(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z][A-Za-z'’-]*){1,2})"
    r"\.\s+(?P<rest>[A-Z0-9].+)$",
    re.DOTALL,
)


# Initials-first Vancouver ("Y. You, W. Liu, and C. Lu. Title. In Venue…") — the house
# style of IEEE/CVPR/ICRA and most robotics venues. Each name is one or more initials
# (hyphenated compounds included: "Y.-L. Li") followed by a surname, and the run closes
# with a period. Without a tier of its own the given-name-first tier splits it on commas,
# cannot see where the run ends, and cuts mid-name: "and J" became an author and "Scholz"
# became the title. Measured: two of eight cited rows in one table resolved to a venue
# name and to an author's surname instead of the paper.
_INITIALS_NAME = r"(?:[A-ZÀ-Þ]\.(?:-?[A-ZÀ-Þ]\.)*\s*)+[A-ZÀ-Þ][\w'’-]+"
_INITIALS_RUN_RE = re.compile(
    rf"^\s*(?P<authors>{_INITIALS_NAME}"
    rf"(?:\s*,\s*{_INITIALS_NAME})*"
    rf"(?:\s*,?\s+(?:and|&)\s+{_INITIALS_NAME})?"
    rf"(?:\s*,?\s+et\s+al)?)"
    # The title may open lowercase — system names routinely do ("kpam:", "arXiv", "de
    # novo") — and this tier can afford it: a lowercase word cannot continue the author
    # run, which only admits an initial-plus-surname, so the boundary stays unambiguous.
    rf"\.\s+(?P<rest>[^\s].+)$",
    re.DOTALL,
)


def _split_initials_authors(author_str: str) -> list[str]:
    """Split an initials-first run into names, dropping ``and``/``et al``."""
    cleaned = re.sub(r"\s*,?\s+et\s+al\.?\s*$", "", author_str)
    cleaned = re.sub(r"\s*,?\s+(?:and|&)\s+", ", ", cleaned)
    return [p.strip(" .,") for p in cleaned.split(",") if p.strip(" .,")]


def _split_gnf_authors(author_str: str) -> list[str]:
    """Split a given-name-first run into individual names, dropping ``and``/``et al``."""
    author_str = _ETAL_TAIL_RE.sub("", author_str)
    author_str = re.sub(r"\s*,?\s+(?:and|&)\s+", ", ", author_str)  # ", and X" / " & X" -> ", X"
    parts = [p.strip(" .,") for p in author_str.split(",")]
    return [p for p in parts if p and not re.fullmatch(r"(?i)et\s+al\.?", p)]


def _split_given_name_first(head: str) -> tuple[list[str], str | None] | None:
    """Authors as ``First [M.] Last, …, and First Last. Title`` (or ``…, et al. Title``).

    Recognized by the ``et al.`` / ``, and <Name>.`` terminator, which Vancouver and
    author-year tiers miss (no surname-comma-initials, no ``Surname I.`` run). ``None``
    when the head isn't this shape, so the caller falls through to the next tier.
    """
    for rx in (_GNF_ETAL_RE, _GNF_AND_RE):
        m = rx.match(head)
        if m:
            authors = _split_gnf_authors(m.group("authors"))
            # A real list; or one name closed by "et al." ("Chien-Yi Wu et al. Title"), an
            # unambiguous end — a lone "Firstname Lastname. Title" is not GNF-safe.
            if len(authors) >= 2 or (authors and rx is _GNF_ETAL_RE):
                return authors, _title_from(m.group("rest"))
    # Single author ("Harrison Chase. Langchain …") — needs the stricter full-word rule.
    m = _GNF_SOLO_RE.match(head)
    if m:
        authors = _split_gnf_authors(m.group("authors"))
        if len(authors) == 1:
            return authors, _title_from(m.group("rest"))
    return None


def _title_from(title_raw: str) -> str | None:
    """Trim a reference title at the next sentence boundary or ``In:`` venue marker.

    Also drop a trailing ``, 2024`` year suffix — author-year references write
    ``Title, YEAR.`` so the year leaks into the title otherwise, which then
    pollutes the resolver's title query (e.g. "… applications, 2025" never matched).
    """
    # Author-year references put the year *between* authors and title ("… Ginis.
    # 2025. The relationship …"); strip a leading year token so the title isn't
    # read as "2025" (the ACL/EMNLP and AAAI "Authors. YEAR. Title." structure).
    title_raw = re.sub(r"^\s*(?:19|20)\d{2}[a-z]?\.\s+(?=\S)", "", title_raw)
    # Cut at a sentence boundary before the title, or a venue marker. A "?"/"!" title
    # ("How attentive are graph attention networks?") is followed by " In <Venue>"
    # with no period — the lookbehind keeps the "?" but drops the leaked venue.
    # A lowercase page or volume marker ends it too: "From external to internal regret.
    # pp. 621–636, 2005." kept "… regret. pp" as its title.
    title = re.split(
        r"\.\s+(?=[A-Z0-9])|(?<=[?!])\s+(?=In\s+[A-Z])|\s+In:\s"
        r"|\.\s+(?=(?:pp?|pages?|vol|volume)\b\.?\s*\d)",
        title_raw,
        maxsplit=1,
    )[0].strip(" .,")
    # Cut a journal trailer that started lowercase so the split above missed it
    # ("… knowledge. nature, 550(7676):354–359, 2017") — keyed on a volume(issue):page.
    title = re.split(r"\.\s+\S.*?\b\d{1,4}\s*\(\d{1,4}\)\s*:\s*\d", title, maxsplit=1)[0].strip(" .,")
    title = re.sub(r",\s*(?:19|20)\d{2}[a-z]?$", "", title).strip(" .,")
    return _without_venue_after_question(title) or None


# What opens a venue name: "Advances in …", "Proceedings of …", "Journal of …", "IEEE …".
_VENUE_LEAD_RE = re.compile(
    r"(?i)(?:in\b|advances\s+in\b|proceedings\b|proc\.|journal\b|transactions\b|trans\.|"
    r"international\b|conference\b|annual\b|annals\b|arxiv\b|ieee\b|acm\b|siam\b|"
    r"workshop\b|symposium\b)"
)


def _without_venue_after_question(title: str) -> str:
    """A title that ends in "?" or "!" with the venue after it taken off.

    No full stop follows such a title, so the venue ran on into it: "When does label
    smoothing help? Advances in Neural Information Processing Systems (NeurIPS)" was
    searched for as one title and found nowhere. The rest counts as a venue only when it
    opens as one ("Advances in", "Proceedings", "Journal", …) and the venue table knows
    it, so a subtitle after a question ("… random? Evidence from NeurIPS 2014") stays.
    """
    m = re.search(r"[?!]\s+(?=\S)", title)
    if not m:
        return title
    rest = title[m.end():]
    if _VENUE_LEAD_RE.match(rest) and (venue_ids(rest) or is_preprint(rest)):
        return title[: m.end()].strip()
    return title


# Springer/LNCS colon style ("Surname, I., …, Surname, I.: Title. In: Venue (Year)").
# The author list — the same surname-comma-initials run as author-year — terminates
# at a COLON, not a period+year, so the period tiers eat the last author into the
# title. Anchored on a real author run immediately before ":", so a title's own
# colon ("Llemma: An open …", whose prefix is not "Surname, I.") never triggers it.
_LNCS_COLON_RE = re.compile(
    rf"^\s*(?P<authors>{_AY_NAME}(?:\s*,\s*(?:and\s+)?{_AY_NAME})*"
    rf"(?:\s*,\s*et\s+al\.?)?)\s*:\s+(?P<rest>{_TITLE_START}.+)$",
    re.DOTALL,
)
# Author-year period anchor ("OpenAI. 2024. Title", "xAI. 2025. Title", "X et al. 2024.
# Title"): the ACL/EMNLP style puts the year BETWEEN authors and title. A single-token
# org author (OpenAI/xAI) or an "et al." run the name tiers miss is recovered by
# anchoring on the first ". YEAR. " — else the lossy capital-boundary fallback glues the
# year (and the venue) into a field. ``auth`` is short and period-free so it can't span a
# real title; the tier runs only after the surname/GNF tiers fail.
_AY_PERIOD_RE = re.compile(
    r"^\s*(?P<auth>[A-Za-z][^.]{0,58}?)\.\s+(?:19|20)\d{2}[a-z]?\.\s+(?P<rest>[A-Za-z0-9“”\"'(].+)$",
    re.DOTALL,
)


# "Authors. 2024. Title" — the author part may hold initials ("Diederik P. Kingma") but no
# other full stop.
_AUTHORS_YEAR_TITLE_RE = re.compile(
    r"^\s*(?P<auth>(?:[^.]|(?<=\b[A-Z])\.){3,800}?)\.\s+(?:19|20)\d{2}[a-z]?\.\s+(?P<rest>\S.+)$",
    re.DOTALL,
)


# What stands for the authors a list leaves out: "and 1 others", "et al.".
_NOT_A_NAME_RE = re.compile(r"^(?:\d+\s+)?others$|^et\s+al\.?$", re.IGNORECASE)


def _reads_as_author_list(text: str) -> bool:
    """Names separated by commas or "and", each a few words long — not a title."""
    chunks = [c.strip() for c in re.split(r",|\band\b|&", text) if c.strip()]
    return len(chunks) >= 2 and all(len(c.split()) <= 4 for c in chunks)


def _split_author_title(body: str) -> tuple[list[str], str | None]:
    """Split a reference's leading ``Authors. Title`` into ``(authors, title)``.

    Three tiers, most-reliable first:

    1. **Surname-initial author run** — the dominant numbered/Vancouver style
       (``Surname I, Surname I … [et al]. Title``). Cutting at the period that
       closes the run keeps "et al" out of the names and lets a title open with a
       capital or acronym (``Building Watson:``, ``GPT-3.5-turbo:``) without the
       title leaking into the author list.
    2. **Capital→lowercase boundary** for given-name-first / lowercase-opening
       titles (``M. Jadeja and N. Varia, Perspectives …``): the title is the first
       capitalized word immediately followed by a lowercase content word (not a
       name connector like "and").
    3. **Vancouver period fallback** ([[_vancouver_split]]) for the remainder.

    Returns ``([], None)`` when no boundary is found (e.g. a reference whose words
    got merged with no spaces).
    """
    head = re.split(r"(?i)\b(?:arxiv|doi|https?://)", body)[0]
    # An edited book names its editors as its authors, marked "(eds.)" or ", editors": the
    # mark stood between the last name and its full stop, so no tier saw the list end and
    # "Nando de Freitas, and Neil Gordon (eds.)" became the title.
    head = _EDITORS_RE.sub("", head)

    # Tier 0a: Springer/LNCS colon style — the author run ends at ":", not a period,
    # so the period tiers below would steal the last author into the title. Tried
    # first because the colon is an unambiguous boundary when a real author run
    # precedes it.
    m = _LNCS_COLON_RE.match(head)
    if m:
        ay_authors = _split_ay_authors(m.group("authors"))
        if ay_authors:
            return ay_authors, _title_from(m.group("rest"))

    # Tier 0: author-year ("Surname, I., …. Title"). Tried first because its names
    # carry an internal comma that the Vancouver tiers below would mis-split. The
    # regex requires a comma right after a surname, which Vancouver ("Surname I")
    # never has — so numbered/Vancouver references fall straight through.
    m = _AY_RUN_RE.match(head)
    if m and not _AUTHOR_LIST_GOES_ON_RE.match(m.group("rest")):
        ay_authors = _split_ay_authors(m.group("authors"))
        if ay_authors:
            return ay_authors, _title_from(m.group("rest"))

    # Tier 0b: initials-first run ("Y. You, W. Liu, and C. Lu. Title"). Tried before the
    # given-name-first tier, which has no way to see where such a run ends and cuts
    # mid-name. Unambiguous when it matches: a leading initial-plus-surname sequence
    # closed by a period is not any of the other styles.
    m = _INITIALS_RUN_RE.match(head)
    if m:
        initials_authors = _split_initials_authors(m.group("authors"))
        if initials_authors:
            return initials_authors, _title_from(m.group("rest"))

    # Tier 0c: the year as a sentence of its own between authors and title — the ACL /
    # natbib layout ("First Last, …, and First Last. 2024. Title. Venue."). The year is the
    # boundary whatever the names look like: the given-name-first tier below stopped at a
    # name printed in lower case ("…, Yeyun Gong, yelong shen, Yujiu Yang, …") and returned
    # the rest of the author list as the title.
    m = _AUTHORS_YEAR_TITLE_RE.match(head)
    if m and _reads_as_author_list(m.group("auth")):
        names = re.sub(r",?\s+and\s+|\s*&\s*", ", ", m.group("auth"))
        authors = [
            a.strip(" .") for a in names.split(",")
            if a.strip(" .") and not _NOT_A_NAME_RE.match(a.strip(" ."))
        ]
        if authors:
            return authors, _title_from(m.group("rest"))

    # Tier 1: given-name-first run ("First Last, …, and First Last. Title"). Tried
    # before Vancouver because Vancouver would mis-read a given-name + middle-initial
    # ("Justin D. Weisz") as a single "Surname Initial" author and steal the surname
    # into the title.
    gnf = _split_given_name_first(head)
    if gnf:
        return gnf

    m = _AUTHOR_RUN_RE.match(head)
    if m:
        author_str = _ETAL_TAIL_RE.sub("", m.group("authors")).strip(" .,")
        if " " in author_str:  # a genuine list, not a stray leading initial
            return _split_authors(author_str.replace(",", " and ")), _title_from(m.group("rest"))

    # Tier 2b: author-year period anchor — recover a single-token org author ("OpenAI.
    # 2024. …") or an "et al." run the tiers above missed, by anchoring on the year
    # between authors and title, before the lossy capital-boundary fallback below.
    m = _AY_PERIOD_RE.match(head)
    if m:
        author_str = _ETAL_TAIL_RE.sub("", m.group("auth")).strip(" .,")
        if author_str:
            authors = _split_authors(author_str.replace(",", " and ")) or [author_str]
            return authors, _title_from(m.group("rest"))

    org = _organisation_author(head)
    if org:
        return org

    toks = head.split()
    cut = None
    for i in range(1, len(toks) - 1):
        w = toks[i].strip(".,;:")
        nxt = toks[i + 1].strip(".,;:()")
        if (
            w and w[:1].isupper() and len(w) >= 2
            and nxt and nxt[:1].islower() and len(nxt) >= 2
            and nxt.lower() not in _NAME_CONNECTORS
        ):
            cut = i
            break
    if cut is None:
        authors, title = _vancouver_split(head)
        first = re.split(r"\.\s+", head.strip(), maxsplit=1)[0]
        if not authors and not title and len(first.split()) >= 3 and not _could_be_names(first):
            # No boundary at all: an entry that opens with a sentence-case title and names
            # nobody ("Likelihood-ratio calibration using prior-weighted proper scoring
            # rules. arXiv …") — the title is its first sentence.
            return [], _title_from(head)
        return authors, title
    cut = _rewind_colon_title_prefix(toks, cut)
    lead = " ".join(toks[:cut])
    if not _could_be_names(lead) or (toks[cut].endswith(":") and not re.search(r"[.,;]$", lead)):
        # The entry opens with its title and names nobody ("Proper scoring rules and
        # Bregman divergences. arXiv …"): what stands before the boundary is the title's
        # opening ("Proper scoring rules and", "Beyond" of "Beyond Tsybakov: …"), not a
        # list of people, and was reported as the first author.
        return [], _title_from(head)
    author_str = lead.strip(" .,")
    authors = _split_authors(author_str.replace(",", " and ")) if author_str else []
    return authors, _title_from(" ".join(toks[cut:]))


# An organisation named as the author: one sentence of capitalised words before the title
# ("MIT Climate Group. A cautionary tale …", "Anthropic. The Claude 3 model family: …",
# "BigScience Workshop. BLOOM: …"). Told from a title in title case by what an
# organisation's name is: a single word, or a name with an acronym in it ("MIT", "AI") or
# ending in a word organisations are called by ("Group", "Team", "Workshop").
_ORG_LEAD_RE = re.compile(r"^\s*(?P<org>[^\W\d_][\w&’'-]*(?:\s+[^\W\d_][\w&’'-]*){0,4})\.\s+(?P<rest>\S.*)$", re.DOTALL)
_ORG_WORDS = frozenset(
    "group team lab labs laboratory inc corp corporation company foundation institute consortium "
    "collaboration council committee association society agency organization organisation workshop "
    "project initiative center centre office ministry commission alliance research".split()
)


def _organisation_author(head: str) -> tuple[list[str], str | None] | None:
    """``([organisation], title)`` when the entry opens with an organisation's name as its
    author (see ``_ORG_LEAD_RE``); ``None`` otherwise. The title must follow, two words at
    least: a lone capitalised word before a venue ("Adam. In ICLR") is a title."""
    m = _ORG_LEAD_RE.match(head)
    if not m:
        return None
    words = m.group("org").split()
    if not all(w[:1].isupper() for w in words):
        return None
    acronym = any(len(w) >= 2 and w.isupper() and w.isalpha() for w in words)
    if not (len(words) == 1 or acronym or words[-1].lower() in _ORG_WORDS):
        return None
    if any(re.fullmatch(r"[^\W\d_]\.?", w) for w in words):
        return None  # an initial: "Smith J.", "M. Jadeja and N. Varia" are people
    title = _title_from(m.group("rest"))
    if not title or len(title.split()) < 2 or re.match(r"(?i)(?:in|proceedings|advances)\b", title):
        return None
    return [m.group("org").strip()], title


# An editors mark after the names: "(eds.)", "(Ed.)", "(editors)", ", editors", ", eds.".
_EDITORS_RE = re.compile(
    r"\s*\((?:eds?|editors?)\.?\)|,\s*(?:eds?\.|editors?)(?=\s*[.:])", re.IGNORECASE
)

# Lower-case words a list of names may hold: particles of surnames and the joining words.
_NAME_SMALL_WORDS = frozenset(
    "van von der den del della de di da du dos das do la le bin ibn al el y e ter ten zu af av "
    "and et al others".split()
)


def _could_be_names(text: str) -> bool:
    """False when ``text`` reads as the opening of a sentence-case title, not as names.

    Names are capitalised word by word, save particles ("Luc de Montella") and joining
    words; a title in sentence case has lower-case words of its own ("Proper scoring
    rules and"), and a title's lead ends at its colon ("Evaluating posterior
    probabilities:"). A list printed all in lower case ("yelong shen") cannot be told from
    a lower-case title, and is left as it was read.
    """
    words = [w.strip(".,;()") for w in text.split()]
    words = [w for w in words if w]
    if not words:
        return False
    if text.rstrip().endswith(":"):
        return False
    if not words[0][:1].isupper():
        return True
    return not any(
        w[:1].islower()
        and w.lower() not in _NAME_SMALL_WORDS
        and not re.match(r"(?i)(?:al|el|ibn|bin|d|de|da|di|van|von)['’-]", w)
        for w in words[1:]
    )


def _rewind_colon_title_prefix(toks: list[str], cut: int) -> int:
    """Move a fallback title boundary back over ``Acronym:`` title prefixes."""
    if cut >= 2 and toks[cut - 1].strip(".,;").endswith(":"):
        prev = toks[cut - 2].strip(".,;:")
        if prev and prev[:1].isupper() and not re.fullmatch(r"[A-Z]\.?", prev):
            return cut - 2
    return cut


def _vancouver_split(head: str) -> tuple[list[str], str | None]:
    """Vancouver fallback: split ``Surname I, Surname I. Title`` on the author period.

    In numbered/Vancouver styles the author list ends at the first initials group
    followed by ``. `` and a capitalized title — a reliable boundary even when the
    title opens with proper nouns/acronyms. Guards against a leading single initial
    (given-name-first styles, which the primary heuristic already handles) by
    requiring the author block to span multiple words. ``([], None)`` if no match.
    """
    m = re.match(r"\s*(.+?\b[A-Z]{1,4})\.\s+(?=[A-Z0-9])(.+)", head, re.DOTALL)
    if not m:
        return [], None
    author_str = m.group(1).strip(" .,")
    if " " not in author_str or len(author_str) < 4:
        return [], None  # too short to be an author list (e.g. a leading "X.")
    title = re.split(r"\.\s+(?=[A-Z0-9])|\s+In:\s", m.group(2), maxsplit=1)[0].strip(" .,")
    authors = _split_authors(author_str.replace(",", " and ")) if author_str else []
    return authors, (title or None)


# What follows a DOI that ends at an underscore drawn as a rule: the rest of the DOI — a
# short run of digits — and then the end of the entry or its URL.
_DOI_UNDERSCORE_TAIL_RE = re.compile(r"\s(\d{1,4})(?=\.?\s*(?:$|URL\b|https?://))")


def _doi_of(body: str, m: re.Match[str] | None) -> str | None:
    """The DOI ``m`` found in ``body``, with an underscore the PDF lost put back.

    LaTeX's default (OT1) fonts draw ``\\_`` as a rule, not a glyph, so the text reads a
    space where the DOI has its underscore: a Springer chapter, ``10.1007/0-387-24555-3_5``,
    came out as the whole book, ``10.1007/0-387-24555-3``, and resolved to that.
    """
    if not m:
        return None
    doi = m.group(0).rstrip(".,;)")
    tail = _DOI_UNDERSCORE_TAIL_RE.match(body, m.start() + len(doi))
    return f"{doi}_{tail.group(1)}" if tail else doi


def _parse_ref_entry(body: str) -> CitedAs:
    """Best-effort structured fields from a single PDF reference line."""
    arxiv = _ARXIV_RE.search(body)
    doi = _DOI_RE.search(body)
    url = _URL_RE.search(body)
    if author_note(body):  # "[Anonymous]. Title. …": no authors, and the title comes next
        rest = re.split(r"(?i)\b(?:arxiv|doi|https?://)", without_author_note(body))[0]
        authors, title = [], _title_from(rest)
    else:
        authors, title = _split_author_title(body)
    return CitedAs(
        raw=body,
        authors=authors,
        title=title,
        # Not the first four digits in the entry: those are as often in the title
        # ("A ConvNet for the 2020s"), a page range or an arXiv id (see publication_year).
        year=publication_year(_DOI_RE.sub(" ", _ARXIV_RE.sub(" ", body)), title),
        venue=None,
        doi=_doi_of(body, doi),
        arxiv_id=arxiv.group(1) if arxiv else None,
        url=_despace_url(url.group(0)).rstrip(".,;)") if url else None,
    )


# ───────────────────────────────────────────────────────────────
# In-text marker scanning
# ───────────────────────────────────────────────────────────────
# Numeric in-text markers: [12] or [3, 5, 9] or [3-5] -> expanded to ref keys.
# pypdf often emits a space just inside the brackets ("[ 2]", "[ 82–84]"), so we
# tolerate whitespace after "[" and before "]" — otherwise every spaced marker is
# silently dropped (it was missing ~half the citations on real two-column PDFs).
_INTEXT_NUM_RE = re.compile(r"\[\s*(\d{1,3}(?:\s*[-–,]\s*\d{1,3})*)\s*\]")
# A claim that opens with a table caption ("Table 3 Comparison of …") is a table
# cell/caption, not a prose claim — its relevance is not assessed (in_table).
_TABLE_CAPTION_RE = re.compile(r"^\s*(?:Table|TABLE|Tab\.)\s*\d+\b")
# A comparison-table *body* row dumped into one claim: several "[n]" markers each
# followed by a year or a capitalized cell (table columns), e.g.
# "ELIZA [19] 1966 Chatbot … SHRDLU [20] 1970 Task-Oriented …". In prose a marker
# is followed by lowercase/punctuation ("[19] showed", "[19], which"), so this
# does NOT fire on an ordinary multi-citation sentence ("works [1], [2], [3] …").
_TABLE_ROW_RE = re.compile(r"\[\s*\d+\s*\]\s+(?:(?:19|20)\d{2}\b|[A-Z])")
# Results/comparison-table row dumped inline — the author-year analogue, which has NO
# "[n]" markers ("VAE (Rombach et al., 2022) 55M 4096 0.27 – LDM-4 … 400M Diff. 3.60 –").
# The cells are model sizes ("55M"/"1.5B") and metric decimals ("0.27"/"3.60", with an
# optional table superscript). Prose carries at most a stray year or a single result, so
# a high cell count is the table signal that the marker heuristic above can't see.
_TABLE_CELL_RE = re.compile(r"\b\d+(?:\.\d+)?[MBK]\b|\b\d+\.\d+[‡†⋆*]?\b")


def _looks_like_table_dump(text: str) -> bool:
    """True when a claim reads as a comparison/results-table row dump (skip relevance).

    The cell test is a density, not a count: a whole sentence that lists models by size
    ("Llama3.1-8B-Instruct, Llama3.3-70B-Instruct, Gemini 2.5 …") carries as many cells as
    a short table row, and its citations were set aside as table cells.
    """
    t = text or ""
    cells = len(_TABLE_CELL_RE.findall(t))
    return len(_TABLE_ROW_RE.findall(t)) >= 3 or (cells >= 5 and cells >= 0.12 * len(t.split()))
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_AFFILIATION_START_RE = re.compile(
    r"^\s*\d+\s+(?:Department|School|Faculty|Institute|College|University|"
    r"APPCAIR|Mohamed\s+Bin\s+Zayed)\b",
    re.IGNORECASE,
)
_AFFILIATION_HINT_RE = re.compile(
    r"\b(?:Department|School|Faculty|Institute|College|University|Campus|"
    r"Singapore|Scotland|United Arab Emirates|BITS-Pilani|Nanyang|Napier|MBZUAI)\b",
    re.IGNORECASE,
)
_FOOTER_RE = re.compile(
    r"^(?:\d{1,4}|©.*|.*Springer.*|.*Cognitive Computation.*\d{4}.*|"
    r"The Author\(s\).*|under exclusive licence.*)$",
    re.IGNORECASE,
)
# A standalone numbered section heading ("1 Introduction", "2.1 Method", "3 Experiments
# and Results") — short, title-cased, no terminal punctuation. Dropped so it doesn't
# glue onto an adjacent sentence ("…unlock this potential. 1 Introduction The development
# …"); the sentence splitter can't break before a digit, so the heading would otherwise
# fuse two sentences into one claim.
_SECTION_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z][\w &,'/-]{0,48}$")
# A footnote / author-contribution line ("∗ Equal Contribution. † Project Lead.", or a
# "• Yang Yue led the project …" bullet): starts with a footnote/bullet glyph. Not prose.
_FOOTNOTE_RE = re.compile(r"^[*∗†‡§¶•●◦▪]+\s*\S")
# Repeating venue/proceedings header-footer boilerplate ("39th Conference on Neural
# Information Processing Systems (NeurIPS 2025).", "Proceedings of …", "Preprint. Under
# review.", "Published as a conference paper at ICLR") — never a claim.
_VENUE_HEADER_RE = re.compile(
    r"^(?:\d+(?:st|nd|rd|th)\s+(?:Conference|Workshop|Annual|International)\b"
    r"|(?:Proceedings|Advances)\s+(?:of|in)\b"
    r"|Published\s+as\s+a\s+(?:conference|workshop)\s+paper\b"
    r"|(?:Preprint|Under\s+review|Work\s+in\s+progress)\b"
    r"|To\s+appear\s+in\b)",
    re.IGNORECASE,
)
# CJK ideographs/kana. In an English-language paper a body line carrying CJK is an
# author-name gloss / affiliation / contribution note ("… Yang Yue (乐阳) …"), not a
# prose claim — drop it so it can't fuse into a page-1 claim.
_CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]")


_CJK_NAME_GLOSS_RE = re.compile(r"[A-Za-z]\)?\s*[（(]\s*[぀-ヿ㐀-䶿一-鿿]")


def _is_cjk_boilerplate(line: str) -> bool:
    """A CJK-bearing line that is author-block boilerplate, not a prose claim.

    Conservative on purpose: an English-paper author note glosses names in CJK
    ("… Yang Yue (乐阳) …") or is written predominantly in CJK (an affiliation), but a
    multilingual/NLP paper may carry a genuine claim quoting a Chinese example or
    dataset. So drop a CJK line ONLY when it has a parenthesized CJK name gloss after
    a Latin token, or is mostly CJK — never a Latin-majority sentence.
    """
    if not _CJK_RE.search(line):
        return False
    if _CJK_NAME_GLOSS_RE.search(line):
        return True
    cjk = len(_CJK_RE.findall(line))
    latin = sum(1 for c in line if c.isascii() and c.isalpha())
    return cjk >= max(1, latin)  # predominantly CJK → affiliation/note, not English prose


def _expand_num_marker(group: str) -> list[str]:
    """Expand "3, 5-7" -> ['ref-3','ref-5','ref-6','ref-7'].

    A group with a 0 in it is not a citation at all — bibliographies count from 1 — but
    an interval or a set: "[0, 1]", "[0, 100]". Dropping only the 0 kept the rest, and in
    a probability paper every "p ∈ [0, 1]" then read as a citation of reference 1: the
    style test saw dozens of "resolving" markers, declared the paper numbered, and its
    real author-year citations were never looked for. Such a group yields nothing.
    """
    if re.search(r"(?<!\d)0+(?!\d)", group):
        return []
    keys: list[str] = []
    for part in re.split(r"\s*,\s*", group):
        rng = re.match(r"(\d+)\s*[-–]\s*(\d+)", part)
        if rng:
            a, b = int(rng.group(1)), int(rng.group(2))
            if b - a < 50:  # guard against absurd ranges (likely not a citation)
                keys.extend(f"ref-{n}" for n in range(a, b + 1))
        elif part.strip().isdigit():
            keys.append(f"ref-{part.strip()}")
    return keys


def _valid_marker_key(key: str, references: dict[str, CitedAs]) -> bool:
    """A numeric ``[n]`` marker is a real citation only if it resolves to a ref entry.

    ``ref-0`` is never valid (bibliographies are 1-indexed). When a reference list
    was parsed, the key must be in it — this drops math/interval false positives
    like ``Si ∈ [0, 100]`` (→ ref-0/ref-100) that aren't real markers. With no
    parsed list we can't validate, so we keep the marker (best-effort floor).
    """
    if key == "ref-0":
        return False
    return key in references if references else True


def _has_numbered_citations(claim_body: str, references: dict[str, CitedAs]) -> bool:
    """True when the body's ``[n]`` markers densely resolve to the reference list.

    This is the citation-style discriminator: a numbered-citation paper has many
    ``[n]`` that map to real entries; an author-year paper only has stray ``[n]``
    (math intervals, footnotes) that don't. Gating the numeric path on this keeps a
    lone ``[0, 100]`` from short-circuiting a hyperlink/author-year paper (its 100+
    ``cite.*`` sites would otherwise be dropped). Needs ≥3 markers, ≥60% resolving.
    """
    if not references:
        return False
    total = hits = 0
    for mm in _INTEXT_NUM_RE.finditer(claim_body):
        keys = [k for k in _expand_num_marker(mm.group(1)) if k != "ref-0"]
        if not keys:
            continue
        total += 1
        if all(k in references for k in keys):
            hits += 1
    return total >= 3 and hits >= 0.6 * total


def _claim_scan_body(text: str) -> str:
    """Drop PDF header/footer/contact/affiliation lines before claim windowing.

    A section heading is dropped, and a sentence never runs across where it stood —
    read straight through, "…under gradual drift." and the next section's first sentence
    were cut as one claim. A figure or table caption is moved after the text: set where
    the PDF has it, between the two halves of a sentence it interrupts, it was read as
    part of that sentence ("…improve training Figure 2. The 2.9B GigaTok achieves …").
    """
    return _scan_body(text)[0]


def _scan_body(text: str) -> tuple[str, list[tuple[int, str]], list[int], list[tuple[int, int]]]:
    """:func:`_claim_scan_body`, plus what it took apart: the headings as
    ``[(offset, title)]``, the offsets no sentence may cross (where each heading stood,
    where each relocated block starts), and the ``(start, end)`` of each table or figure
    region it set after the text."""
    lines = text.splitlines()
    grid = _grid_lines(lines)
    keep: list[str] = []
    headings: list[tuple[int, str]] = []
    breaks: list[int] = []
    asides: list[tuple[str, list[str]]] = []  # ("caption" | "grid", lines)
    length = 0  # chars kept so far, joined by "\n"
    in_affiliation = False
    in_caption = False

    def emit(line: str) -> None:
        nonlocal length
        keep.append(line)
        length += len(line) + 1

    for i, line in enumerate(lines):
        stripped = line.strip()
        if i in grid:
            if not (asides and asides[-1][0] == "grid" and asides[-1][2] == i - 1):
                asides.append(("grid", [], i))
            asides[-1][1].append(line)
            asides[-1] = (asides[-1][0], asides[-1][1], i)
            continue
        if not stripped:
            in_affiliation = in_caption = False
            emit(line)
            continue
        if in_caption:
            asides[-1][1].append(line)
            continue
        block_start = i == 0 or not lines[i - 1].strip()
        if block_start and _CAPTION_BLOCK_RE.match(stripped):
            asides.append(("caption", [line], i))
            in_caption = True
            continue

        next_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if _EMAIL_RE.search(stripped) or _EMAIL_RE.search(next_line):
            continue
        if _FOOTER_RE.match(stripped) or _NUMERIC_LINE_RE.match(stripped):
            continue
        if _FOOTNOTE_RE.match(stripped):
            continue
        if _VENUE_HEADER_RE.match(stripped) or _is_cjk_boilerplate(stripped):
            continue
        if _AFFILIATION_START_RE.match(stripped):
            in_affiliation = True
            continue
        if in_affiliation:
            if _AFFILIATION_HINT_RE.search(stripped) or re.fullmatch(r"[A-Z][A-Za-z .,&()-]+", stripped):
                continue
            in_affiliation = False
        if _AFFILIATION_HINT_RE.search(stripped) and len(stripped) < 90:
            continue
        # After the affiliation rules: "1 Department of Computer Science" reads like a
        # numbered heading.
        if _SECTION_HEADING_RE.match(stripped) or is_heading_line(stripped):
            headings.append((length, heading_title(stripped)))
            breaks.append(length)
            continue
        emit(line)
    regions: list[tuple[int, int]] = []
    for kind, block, _last in asides:
        emit("")
        breaks.append(length)
        start = length
        for line in block:
            emit(line)
        if kind == "grid":
            regions.append((start, length))
    return "\n".join(keep), headings, breaks, regions


def _grid_lines(lines: list[str]) -> set[int]:
    """Indices of the lines that form a table or a figure's labels.

    PyMuPDF gives a table, or the text inside a figure, as a run of short lines — one cell,
    one label, one row of ticks each — where running text is lines the width of its column.
    Four or more such lines in a row (blank lines between them do not count) are a grid.
    Read as text, a grid's cells became a "sentence" of their own ("KL 70M LightningDiT
    [58] 675M Diff. -") and were judged as a claim.
    """
    grid: set[int] = set()
    run: list[int] = []

    def close() -> None:
        if len(run) >= 4:
            grid.update(run)
        run.clear()

    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if len(s) <= 30 or _NUMERIC_LINE_RE.match(s):
            run.append(i)
        else:
            close()
    close()
    return grid


def _in_regions(regions: list[tuple[int, int]], pos: int) -> bool:
    return any(a <= pos < b for a, b in regions)


# A caption opens its own block: "Figure 2." / "Fig. 1:" / "Table 3" / "TABLE II".
_CAPTION_BLOCK_RE = re.compile(r"^(?:Figure|Fig\.|FIGURE|Table|TABLE|Tab\.)\s*(?:[A-Z]?\d+|[IVX]+)\b(?:\s*[:.|]|\s+[A-Z])")
# A line of nothing but numbers: a page number, a figure's tick labels ("1 2 4 8 16 32"),
# a table's values. Read as prose, a figure's numbers ran into the sentence that continues
# after it, and the claim was then set aside as a table row. A number that ends with a full
# stop may close a sentence ("… set to\n0.5.") and is kept.
_NUMERIC_LINE_RE = re.compile(r"^(?:[-+−±]?\d+(?:[.,]\d+)*%?\s*)+$")


def _sentence_around(text: str, pos: int, breaks: list[int] | None = None) -> tuple[str, tuple[int, int]]:
    """Sentence containing offset ``pos`` plus its ``(start, end)`` span (see :mod:`.sentences`).

    Without ``breaks``, a blank line is a paragraph break; with them, only they are.
    """
    start, end = sentence_span(text, pos, breaks=breaks)
    return re.sub(r"\s+", " ", text[start:end]).strip(), (start, end)


# ───────────────────────────────────────────────────────────────
# Author-year citation binding (hyperlink / text → reference)
# ───────────────────────────────────────────────────────────────
# A BibTeX-style key: a leading surname, an optional separator, a 4-digit year,
# then an optional suffix/keyword. Tolerates CamelCase and separators:
# "yang2023leandojo", "Zhao_2024", "MartinLofTypeTheory1998", "kaplan2020scaling".
# surname / year / optional a-c disambiguator / keyword tail. The disambiguator is a
# SINGLE lowercase letter that is NOT the first letter of a longer keyword — the
# negative lookahead keeps "xiong2025autoregressive" from splitting into suffix "a" +
# keyword "utoregressive" (which then never matches the title word "autoregressive").
# A genuine suffix ("smith2020a") or a CamelCase keyword ("smith2020aBeyond") still parse.
_BIBKEY_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9]*?)(?:[-_ ]?et[-_ ]?al\d*)?[_:.\- ]?((?:19|20)\d{2})([a-z](?![a-z]))?(.*)$"
)


def _fold(s: str) -> str:
    """Lowercase + strip diacritics, for robust surname comparison."""
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _ay_surnames(author: str) -> list[str]:
    """Candidate first-author surnames (folded), across the author shapes a bibkey
    might key on — the binder matches against ANY candidate:

    * author-year comma — ``'Martin-Lof, P.'`` -> ``['martinlof']`` (before the comma);
    * Vancouver — ``'Yang Z'`` / ``'Devlin J'`` -> first token (last is initials);
    * given-name-first — ``'Philipp Brauner'`` -> last token, but an org name
      (``'Qwen Team'``) keys on the first — so both ends are returned for either.

    Vancouver is told apart by a last token that is an initials group (≤2 letters,
    all uppercase like ``Z``/``ZQ``); a real short surname (``He``/``Wu``) carries a
    lowercase letter and so is kept.
    """
    a = (author or "").strip()
    if "," in a:
        cands = [a.split(",")[0]]
    else:
        toks = a.split()
        if len(toks) <= 1:
            cands = toks or [a]
        else:
            last = re.sub(r"[^A-Za-z]", "", toks[-1])
            cands = [toks[0]] if (1 <= len(last) <= 2 and last.isupper()) else [toks[-1], toks[0]]
    out: list[str] = []
    for c in cands:
        # Fold (NFKD + drop diacritics) BEFORE removing non-letters, so "Konrád"
        # folds to "konrad" — stripping first would delete the accented "á" → "konrd".
        f = re.sub(r"[^A-Za-z]", "", _fold(c))
        if f and f not in out:
            out.append(f)
        # Hyphenated or apostrophe surname: also offer the left part, since bibkeys
        # often key on it ("Zamfirescu-Pereira" -> "zamfirescu" for key
        # "zamfirescu2023johnny"; "Murakhovs’ka" -> "murakhovs" for "murakhovs2023…").
        if split := re.split(r"[-'’]", c, maxsplit=1):
            left = re.sub(r"[^A-Za-z]", "", _fold(split[0]))
            if len(split) > 1 and len(left) >= 4 and left not in out:
                out.append(left)
    return out


def _surname_matches(key_surname: str, ref_surname: str) -> bool:
    """Surnames equal, or a CamelCase key prepends the surname to title words
    ('martinloftypetheory' starts with the ref surname 'martinlof')."""
    if not key_surname or not ref_surname:
        return False
    return key_surname == ref_surname or (
        len(ref_surname) >= 5 and key_surname.startswith(ref_surname)
    )


def _bind_author_year(
    cite_key: str, references: dict[str, CitedAs], *, exact_year: bool = False
) -> CitedAs | None:
    """Match a bibkey ('yang2023leandojo') to a parsed reference by surname + year.

    Returns the matching :class:`CitedAs`, or ``None`` when there is no confident
    match (no surname/year match, or an unresolved tie between same-author/year
    entries — we never guess). The cite_key's trailing keyword breaks ties.

    ``exact_year``: the surname and year were read off the page ("(Wang et al., 2024)"),
    printed from the same entry as the reference list, so the year must be the entry's.
    A bibkey is someone's label and may carry another version's year; a printed citation
    whose year no entry has is a citation the list lacks — bound to "Wang, 2021" it hid
    the missing entry and had another work judged.
    """
    m = _BIBKEY_RE.match(cite_key)
    if m:
        # strip any digits from the surname token ("qwen3" -> "qwen") for matching
        surname = _fold(re.sub(r"[^A-Za-z]", "", m.group(1)))
        # group(3) is the a/b/c disambiguator letter; group(4) the keyword tail —
        # keep them apart (the old code glued "b" onto the keyword).
        year, suffix, kw = int(m.group(2)), (m.group(3) or "").lower(), m.group(4).lower()
        by_surname = [
            c for c in references.values()
            if c.authors and any(_surname_matches(surname, rs) for rs in _ay_surnames(c.authors[0]))
        ]
        if len(by_surname) == 1:
            only = by_surname[0]
            # A unique surname binds even when the cited year drifts (arXiv vs
            # published), BUT a large gap means a different same-surname author who
            # simply isn't in this list — the common-surname trap ("Lin, 2004" = ROUGE
            # vs the bib's only Lin, "Zeming Lin, 2022"). Then stay unresolved, never
            # bind the wrong paper (an 18-year gap is not "slight").
            if only.year is None or (only.year == year if exact_year else abs(only.year - year) <= 3):
                return only
        if by_surname:
            # Author-year citations carry the EXACT year, so disambiguate among
            # same-surname refs by exact year FIRST. The ±1 tolerance (for arXiv-vs-
            # published drift) is a last resort below — applied up front it wrongly
            # ties "Cai 2024" with the neighbouring "Cai 2023"/"Cai 2025".
            exact = [c for c in by_surname if c.year == year]
            if len(exact) == 1:
                return exact[0]
            # Same surname AND same year: the cite-key's a/b/c suffix is an ordinal in
            # the reference list's document order ("2022a" -> 1st, "2022b" -> 2nd).
            # Only when there's no keyword tail, so a real keyword ("…best") isn't read
            # as the letter "b".
            if len(exact) > 1 and suffix and not kw:
                idx = ord(suffix) - ord("a")
                if 0 <= idx < len(exact):
                    return exact[idx]
            # The bibkey keyword as a WHOLE title word unique within the pool ("you" ->
            # "Are you sure?…"). Word-boundary + uniqueness avoids substring false hits.
            pool = exact or by_surname
            if len(kw) >= 3:
                hits = [c for c in pool if kw in re.findall(r"[a-z0-9]+", (c.title or "").lower())]
                if len(hits) == 1:
                    return hits[0]
                # The keyword is in several titles (e.g. two papers both mention
                # "autoregressive"). The bibkey keyword echoes the title's OPENING
                # word, so prefer the title that starts with it.
                if len(hits) > 1:
                    lead = [c for c in hits if re.findall(r"[a-z0-9]+", (c.title or "").lower())[:1] == [kw]]
                    if len(lead) == 1:
                        return lead[0]
            if len(kw) >= 4:  # a CamelCase keyword ("BeyondPL") as a unique title prefix
                hits = [c for c in pool if kw[:5] in re.sub(r"[^a-z0-9]", "", (c.title or "").lower())]
                if len(hits) == 1:
                    return hits[0]
            # Last resort: a UNIQUE ±1-year match (publication-year drift) — for a bibkey.
            near = [c for c in by_surname if c.year and abs(c.year - year) <= 1]
            if len(near) == 1 and not exact_year:
                return near[0]
            return None  # a genuine same-surname ambiguity — never guess
    # No surname match (incl. keyless keys like "2024bfcl" and title-name keys like
    # "brokenmath2025"): bind by a UNIQUE title acronym (key initials == the title's
    # leading initials) or a distinctive (>=4-char) title word. The candidate token is
    # the bibkey's keyword tail, then its leading slot (a title word, not an author, for
    # short-name keys). Only when exactly one reference matches — else stay unresolved.
    cand_tokens = [m.group(4), m.group(1)] if m else [cite_key]
    for raw_tok in cand_tokens:
        token = _fold(re.sub(r"[^A-Za-z]", "", raw_tok or ""))
        if len(token) < 3:
            continue
        hits = []
        for c in references.values():
            words = re.findall(r"[a-z0-9]+", (c.title or "").lower())
            initials = "".join(w[0] for w in words)
            if token == initials[: len(token)] or (len(token) >= 4 and token in words):
                hits.append(c)
        if len(hits) == 1:
            return hits[0]
    # Fallback for non-standard keys (e.g. DBLP ".../CoquandH88"): a long, distinctive
    # surname embedded in the key and unique in the reference list.
    folded = _fold(re.sub(r"[^A-Za-z]", "", cite_key))
    embedded = [
        c for c in references.values()
        if c.authors and any(len(rs) >= 6 and rs in folded for rs in _ay_surnames(c.authors[0]))
    ]
    return embedded[0] if len(embedded) == 1 else None


# First-author surname + year for each VISIBLE author-year citation in a sentence —
# "(Ge et al., 2024; Liang et al., 2024)", "Kingma & Welling, 2014", narrative
# "Kim et al. (2025)", multi-word surnames. Used to bind a hyperlink whose bibkey is
# NOT surname-year (it may key on a given name, e.g. "guotao2024lg" -> Liang, G.).
_VISIBLE_AY_RE = re.compile(
    r"([A-Z][A-Za-zÀ-ɏ'’\-]+)"
    r"(?:\s+(?:et\s+al\.?|and\s+[A-Z][\w'’\-]+|&\s+[A-Z][\w'’\-]+))?"
    r"\s*,?\s*\(?((?:19|20)\d{2})[a-z]?\)?"
)


def _visible_author_years(claim: str) -> list[tuple[str, str]]:
    """``[(folded_surname, year), …]`` for the author-year citations visible in a claim."""
    out: list[tuple[str, str]] = []
    for m in _VISIBLE_AY_RE.finditer(claim or ""):
        surname = _fold(re.sub(r"[^A-Za-z]", "", m.group(1)))
        if len(surname) >= 2 and (surname, m.group(2)) not in out:
            out.append((surname, m.group(2)))
    return out


def _bind_from_visible_text(
    cite_key: str, claim: str, references: dict[str, CitedAs]
) -> CitedAs | None:
    """Bind a hyperlink via the VISIBLE "Surname et al., YEAR" in its claim, for bibkeys
    that aren't surname-year (``_bind_author_year`` then fails on the key alone). Each
    visible citation is bound by its own surname+year; when several resolve, the bibkey's
    keyword as a title word breaks the tie ("guotao2024lg" -> the "LG-VQ" title)."""
    m = _BIBKEY_RE.match(cite_key)
    kw = (m.group(4) or "").lower() if m else ""
    bound: list[CitedAs] = []
    for surname, year in _visible_author_years(claim):
        c = _bind_author_year(f"{surname}{year}", references, exact_year=True)
        if c and c not in bound:
            bound.append(c)
    if len(bound) == 1:
        return bound[0]
    if kw:
        hits = [c for c in bound if kw in re.findall(r"[a-z0-9]+", (c.title or "").lower())]
        if len(hits) == 1:
            return hits[0]
    return None


_ENTRY_MARKER_RE = re.compile(r"^\s*(?:\[\d{1,3}\]|\d{1,3}\.)\s+")


def _entry_letters(text: str) -> str:
    """An entry's text as bare letters and digits, without a leading ``[n]``/``n.`` marker,
    so line breaks, spacing and accent forms do not decide a comparison."""
    return re.sub(r"[^a-z0-9]", "", _fold(_ENTRY_MARKER_RE.sub("", text or "")))


def _letter_offsets(text: str) -> list[int]:
    """For each character of :func:`_entry_letters` of ``text``, its index in ``text``."""
    m = _ENTRY_MARKER_RE.match(text or "")
    start = m.end() if m else 0
    out: list[int] = []
    for i, ch in enumerate((text or "")[start:], start=start):
        out += [i] * len(re.sub(r"[^a-z0-9]", "", _fold(ch)))
    return out


def _split_at_destinations(references: dict[str, CitedAs], targets: list[str]) -> dict[str, CitedAs]:
    """Split an entry where a hyperlink destination begins inside it.

    hyperref puts each ``cite.<key>`` destination on the first line of its entry, so a
    destination whose text opens no entry but stands within one marks two entries the
    layout read as one. An entry that prints no authors can begin a few points right of
    the margin, and was taken for the indented continuation of the one before it: two
    references then shared one text, and the second had none of its own.

    The split is made only where the text before the destination ends a sentence, and
    only when exactly one entry holds the destination text.
    """
    out = dict(references)
    for target in dict.fromkeys(t for t in targets if t):
        head = _entry_letters(target)
        if len(head) < 15:
            continue
        letters = {k: _entry_letters(c.raw) for k, c in out.items() if c.raw}
        if any(raw.startswith(head) or (len(raw) >= 15 and head.startswith(raw)) for raw in letters.values()):
            continue  # it opens an entry already
        inside = [(k, raw.find(head)) for k, raw in letters.items() if raw.find(head) > 0]
        if len(inside) != 1:
            continue
        key, at = inside[0]
        raw = out[key].raw
        offsets = _letter_offsets(raw)
        if at >= len(offsets):
            continue
        cut = offsets[at]
        first, second = raw[:cut].rstrip(), raw[cut:].strip()
        if not re.search(r"[.!?][\"'”’)]?$", first):
            continue  # not the end of an entry
        out[key] = _parse_ref_entry(first)
        n = 1
        while f"{key}+{n}" in out:
            n += 1
        out[f"{key}+{n}"] = _parse_ref_entry(second)
    return out


def _bind_from_destination(target: str, references: dict[str, CitedAs]) -> CitedAs | None:
    """Bind a hyperlink by where it points: the entry that begins with the text at its
    destination (see :func:`~citation_verifier.extract.pdf_links._destination_lines`).

    Exact whatever the bibkey spells, so it is tried first. Only a unique entry binds;
    a destination text too short to tell entries apart binds nothing.
    """
    head = _entry_letters(target)
    if len(head) < 15:
        return None
    entries = [(c, _entry_letters(c.raw)) for c in references.values() if c.raw]
    hits = [c for c, raw in entries if raw.startswith(head)]
    if not hits:  # a short entry ends inside the destination's two lines
        hits = [c for c, raw in entries if len(raw) >= 15 and head.startswith(raw)]
    return hits[0] if len(hits) == 1 else None


_LINK_NAME_RE = re.compile(r"[A-ZÀ-Þ][\w'’`´¨-]+")
_NOT_A_NAME = frozenset({"et", "al", "and", "see", "e.g", "i.e", "cf"})


def _bind_from_link_text(anchor: str, references: dict[str, CitedAs]) -> CitedAs | None:
    """Bind a hyperlink by the names it SHOWS when its key says nothing.

    A bibkey need not encode an author and year at all — one generated paper cites
    ``\\cite{none}``, rendered "(Bengio & Grandvalet)" because the entry has no year —
    and then neither the key nor a visible "Surname, YEAR" can bind it. The link text
    still names the authors: the reference whose first author (and second, when two are
    shown) carries those surnames is the one, if exactly one does; a year shown in the
    link must agree.
    """
    names = [
        _fold(re.sub(r"[^A-Za-z]", "", n)) for n in _LINK_NAME_RE.findall(anchor or "")
    ]
    names = [n for n in names if len(n) >= 2 and n not in _NOT_A_NAME]
    if not names:
        return None
    years = {int(y) for y in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", anchor)}

    def surnames(author: str) -> set[str]:
        return set(_ay_surnames(author)) | {_fold(re.sub(r"[^A-Za-z]", "", (author.split() or [""])[-1]))}

    hits = []
    for c in references.values():
        if not c.authors or not any(_surname_matches(names[0], s) for s in surnames(c.authors[0])):
            continue
        if len(names) > 1 and len(c.authors) > 1 and not any(
            _surname_matches(names[1], s) for s in surnames(c.authors[1])
        ):
            continue
        if years and c.year and c.year not in years:
            continue
        hits.append(c)
    return hits[0] if len(hits) == 1 else None


# ───────────────────────────────────────────────────────────────
# The extractor
# ───────────────────────────────────────────────────────────────
class PdfExtractor:
    """Fallback extractor for PDFs (satisfies the ``Extractor`` Protocol).

    Produces the same ``CitationRecord`` stub shape as :class:`LatexExtractor`,
    keyed by ``(paper_id, claim_id, cite_key)`` with ``cite_key`` of the form
    ``ref-<n>``. Anchoring is weaker than LaTeX (no exact ``\\cite`` sites), so
    callers should prefer LaTeX when available.
    """

    def extract(self, source: PaperSource) -> list[CitationRecord]:
        """Extract reference + claim-site stubs from a PDF. Fail soft to ``[]``."""
        if not source.pdf_path:
            return []
        text = extract_pdf_text(source.pdf_path)
        if not text:
            return []

        # Every reference list in the file, with the text whose citations it answers:
        # the paper and its bibliography, then — when a supplement carries its own —
        # the appendix and that one. A marker is read against ITS list.
        sections, bodies = load_pdf_reference_sections(source.pdf_path, text=text)
        main = sections[0] if sections else {}
        references = {section_key(i, k): v for i, refs in enumerate(sections) for k, v in refs.items()}
        claim_body, main_headings, main_breaks, main_grids = _scan_body(bodies[0]) if bodies else ("", [], [], [])
        paper = self._build_paper(source)
        records: list[CitationRecord] = []
        seen: set[tuple[str, str, str]] = set()

        for index, raw_body in enumerate(bodies):
            local = sections[index] if index < len(sections) else {}
            scan, headings, breaks, grids = (
                (claim_body, main_headings, main_breaks, main_grids) if index == 0 else _scan_body(raw_body)
            )
            # What a marker in THIS stretch of text can mean: its own list first, and —
            # for an appendix whose numbering continues the paper's — the main list.
            in_scope = {**main, **local}
            # Only mine [n] markers when this is actually a numbered-citation paper.
            # Otherwise a stray math interval (e.g. "Si ∈ [0, 100]") would be read as a
            # citation and suppress the author-year/hyperlink path entirely.
            if not _has_numbered_citations(scan, in_scope):
                continue
            for mm in _INTEXT_NUM_RE.finditer(scan):
                markers = [k for k in _expand_num_marker(mm.group(1)) if _valid_marker_key(k, in_scope)]
                if not markers:
                    continue
                sentence, span = _sentence_around(scan, mm.start(), breaks)
                section = section_at(headings, mm.start())
                in_table = (
                    bool(_TABLE_CAPTION_RE.match(sentence))
                    or _looks_like_table_dump(sentence)
                    or _in_regions(grids, mm.start())
                )
                for marker in markers:
                    cite_key = section_key(index, marker) if marker in local else marker
                    claim_id = make_claim_id(source.paper_id, None, span, cite_key)
                    dedup = (source.paper_id, claim_id, cite_key)
                    if dedup in seen:
                        continue
                    seen.add(dedup)
                    cited_as = in_scope.get(marker) or CitedAs(raw="")
                    notes = None if marker in in_scope else "no reference-list entry for marker"
                    if in_table:
                        notes = f"{notes}; {TABLE_NOTE}" if notes else TABLE_NOTE
                    records.append(
                        CitationRecord(
                            paper_id=source.paper_id,
                            claim_id=claim_id,
                            cite_key=cite_key,
                            paper=paper,
                            claim=Claim(claim_id=claim_id, text=sentence, section=section, char_span=span),
                            cited_as=cited_as,
                            in_table=in_table,
                            notes=notes,
                        )
                    )

        # Author-year citations (no [n] markers) — recover sites from cite.* link
        # anchors (hyperref PDFs), else from author-year text patterns, and pair
        # each with its surrounding sentence + the surname/year-matched reference.
        if not records:
            sites = extract_link_citations(source.pdf_path)
            if not sites:  # the author-year text tier reads the scan body; its spans index it
                sites = [
                    {**site, "in_grid": _in_regions(main_grids, site["span"][0])}
                    for site in extract_text_citations(claim_body, main_breaks, main_headings)
                ]
            references = _split_at_destinations(references, [s.get("target") or "" for s in sites])
            for site in sites:
                cite_key = site["cite_key"]
                span = tuple(site["span"])
                claim_id = make_claim_id(source.paper_id, None, span, cite_key)
                dedup = (source.paper_id, claim_id, cite_key)
                if dedup in seen:
                    continue
                seen.add(dedup)
                claim_text = site["claim"]
                cited_as = (
                    _bind_from_destination(site.get("target") or "", references)
                    or _bind_author_year(cite_key, references, exact_year=bool(site.get("from_text")))
                    or _bind_from_visible_text(cite_key, claim_text, references)
                    or _bind_from_link_text(site.get("anchor") or "", references)
                    or CitedAs(raw="")
                )
                matched = bool(cited_as.title or cited_as.authors)
                # The hyperlink path skipped table detection (only the [n] path ran it),
                # so table-row citations were judged as prose. Apply the same gate here.
                in_table = (
                    bool(_TABLE_CAPTION_RE.match(claim_text))
                    or _looks_like_table_dump(claim_text)
                    or bool(site.get("in_grid"))
                )
                notes = None if matched else "citation not matched to a bibliography entry"
                if in_table:
                    notes = f"{notes}; {TABLE_NOTE}" if notes else TABLE_NOTE
                records.append(
                    CitationRecord(
                        paper_id=source.paper_id,
                        claim_id=claim_id,
                        cite_key=cite_key,
                        paper=paper,
                        claim=Claim(
                            claim_id=claim_id, text=claim_text, section=site.get("section"), char_span=span
                        ),
                        cited_as=cited_as,
                        in_table=in_table,
                        notes=notes,
                    )
                )

        # If the PDF had no resolvable in-text markers but did have a reference
        # list, still emit one stub per reference (claim text empty) so the
        # citations are visible to downstream stages rather than lost.
        if not records and references:
            for cite_key, cited_as in references.items():
                claim_id = make_claim_id(source.paper_id, None, None, cite_key)
                records.append(
                    CitationRecord(
                        paper_id=source.paper_id,
                        claim_id=claim_id,
                        cite_key=cite_key,
                        paper=paper,
                        claim=Claim(claim_id=claim_id, text="", section=None, char_span=None),
                        cited_as=cited_as,
                        notes="reference parsed from PDF list; no in-text marker located",
                    )
                )
        return records

    @staticmethod
    def _build_paper(source: PaperSource) -> Paper:
        """Construct the ``Paper`` context block from the source."""
        return Paper(
            paper_id=source.paper_id,
            title=source.title,
            arxiv_id=source.arxiv_id,
            source_kind=source.kind or "pdf",
            tex_available=False,
        )
