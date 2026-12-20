"""
resolver — turn one cited reference into a canonical :class:`Resolved` record.

:class:`MultiSourceResolver` satisfies the :class:`citation_verifier.interfaces.Resolver`
Protocol. It fans out to the grounding sources in :mod:`paper_lookup`, gathers
:class:`Candidate` rows, and applies a deterministic **match cascade**:

    1. DOI         — an exact DOI in the reference that a candidate also carries.
    2. arXiv id    — an exact arXiv id in the reference that a candidate carries.
    3. title       — the cited title itself by the fixed title rules
                     (:mod:`grounding.title_match`), never a similarity score; the
                     first author (by the name rules, :mod:`grounding.names`) decides
                     among records with that title, and whether a part of the
                     cited title is enough (see :meth:`MultiSourceResolver._match`
                     and ``docs/matching-rules.md``).

The resolver does NOT decide ``exists`` / ``metadata_issues`` / relevance — that
is the job of :mod:`citation_verifier.stages`. It only returns the best canonical
match plus *provenance* (``match_method``, ``match_score``, ``url_valid``) so the
stages can adjudicate against retrieved fields rather than model memory.

Import-safe and network-free at import time; all network access is lazy and
fail-soft.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from typing import TYPE_CHECKING, Any

from .. import venues
from ..bibnotes import without_author_note
from ..diskcache import key_for, namespace_dir, read_json, write_json
from ..interfaces import Candidate
from ..schema import MatchMethod, Resolved
from . import paper_lookup, resolve_cache
from .names import is_initials, same_person
from .title_match import (
    carries_title,
    content_tokens,
    norm_title,
    numerals,
    same_title,
    same_title_as_parsed,
    split_title,
)

if TYPE_CHECKING:  # avoid importing config eagerly; it is an optional sibling
    from ..config import Settings

# Default source order for the cascade (stdlib floor first, optional last).
DEFAULT_SOURCES: tuple[str, ...] = (
    paper_lookup.SOURCE_CROSSREF,
    paper_lookup.SOURCE_ARXIV,
    paper_lookup.SOURCE_S2,
    paper_lookup.SOURCE_OPENALEX,
)

# Publication year is corroborative only; metadata often differs across arXiv,
# online-first, proceedings, and journal versions.
YEAR_CORROBORATION_WINDOW = 2

# Patterns to pull a DOI / arXiv id out of a free-text reference string.
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
# The last alternative is an old-style number printed without its archive ("arXiv:0507025"
# for cs/0507025): YYMMNNN from 9108 to 0703, the span of the old scheme.
_ARXIV_RE = re.compile(
    r"arxiv[:\s]*((?:\d{4}\.\d{4,5})(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?"
    r"|(?:9[1-9]|0[0-7])(?:0[1-9]|1[0-2])\d{3}(?:v\d+)?(?![\d.]))",
    re.IGNORECASE,
)
_ARXIV_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)


# ───────────────────────────────────────────────────────────────
# Small text-normalisation helpers
# ───────────────────────────────────────────────────────────────
def _norm_title(s: str | None) -> str:
    """Lowercase, strip punctuation/whitespace for title comparison.

    Maths markup is dropped rather than spaced ("$L_0$" -> "l0"), and a token whose
    subscript was glued to the next word by the PDF ("l0regularization") is split, so both
    spellings of "Learning sparse neural networks through L0 regularization" agree.
    """
    if not s:
        return ""
    s = re.sub(r"[_$\\{}]", "", s.lower())
    s = _GLUED_SUBSCRIPT_RE.sub(r"\1 \2", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# A letter run and a digit glued to a following word: "l0regularization", "gpt4turbo".
_GLUED_SUBSCRIPT_RE = re.compile(r"\b([A-Za-z]+\d+)([a-z]{4,})\b")


def _last_name(author: str) -> str:
    """Best-effort surname extraction ('First Last' or 'Last, First')."""
    author = author.strip()
    if not author:
        return ""
    if "," in author:
        return author.split(",", 1)[0].strip().lower()
    return author.split()[-1].lower()


def _author_surnames(authors: list[str]) -> set[str]:
    return {_last_name(a) for a in authors if a.strip()}


def _author_overlap(claimed: list[str], canonical: list[str]) -> float:
    """Fraction of claimed surnames that appear among canonical surnames."""
    a = _author_surnames(claimed)
    b = _author_surnames(canonical)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a)


def _surname_matches_token(surname: str, token: str) -> bool:
    """A reference word is this surname: the same word, or the surname with its initials
    glued on by the PDF ("yangz", "chenyc"). A longer name that merely starts with the
    surname ("Zhangwei" for "Zhang") is another word — no prefix similarity."""
    surname = surname.lower().strip()
    token = token.lower().strip()
    if not surname or not token:
        return False
    if surname == token:
        return True
    return len(surname) >= 3 and token.startswith(surname) and 1 <= len(token) - len(surname) <= 2


def _extract_doi(reference: str) -> str:
    m = _DOI_RE.search(reference or "")
    return m.group(1).rstrip(".").lower() if m else ""


# arXiv's own DOI names the paper's id: "doi: 10.48550/arXiv.2605.20515".
_ARXIV_DOI_RE = re.compile(r"(?i)\b10\.48550/arxiv\.(\d{4}\.\d{4,5}(?:v\d+)?)\b")


def _extract_arxiv_id(reference: str) -> str:
    """The arXiv id a reference prints — as an id, or inside arXiv's own DOI, which a
    citation copied from Semantic Scholar or OpenAlex often gives instead."""
    m = _ARXIV_RE.search(reference or "") or _ARXIV_DOI_RE.search(reference or "")
    return m.group(1).lower() if m else ""


def _is_bare_arxiv_number(arxiv_id: str) -> bool:
    """An old-style number without its archive: it names one paper per archive."""
    return bool(re.fullmatch(r"\d{7}", _ARXIV_VERSION_RE.sub("", arxiv_id or "")))


def _same_arxiv_id(cited: str, record: str) -> bool:
    """The record's id is the one cited — the archive aside when the citation omits it."""
    a = _ARXIV_VERSION_RE.sub("", (cited or "").strip().lower())
    b = _ARXIV_VERSION_RE.sub("", (record or "").strip().lower())
    if not (a and b):
        return False
    if _is_bare_arxiv_number(a):
        return b.rsplit("/", 1)[-1] == a
    return a == b


# A quoted segment in a reference is almost always the title (e.g.
# `Authors. "Title". Venue. Year`). Straight or curly quotes, >= 8 chars.
# A quoted title. Double-quoted form allows apostrophes inside (a curly ' / U+2019
# in "Let's verify step by step" must NOT be read as a closing quote — that left
# apostrophe-bearing titles unextractable → unresolved). Single-quoted form is the
# secondary alternative.
_QUOTED_TITLE_RE = re.compile(r"[\"“]([^\"“”]{8,})[\"”]|‘([^‘’]{8,})’")
_SITE_SUFFIX_RE = re.compile(r"\s+-{2,}\s*[\w.-]+\.[a-z]{2,}\s*$", re.IGNORECASE)
_VENUE_CLAUSE_RE = re.compile(
    r"^(?:"
    r"in:?\s+|"
    r"proceedings\s+of(?:\s+the)?\s+|"
    r"proc\.?\s+|"
    r"journal\s+of\s+|"
    r"advances\s+in\s+neural\s+information\s+processing\s+systems\b"
    r")",
    re.IGNORECASE,
)
_TITLE_TOKEN_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "toward",
    "towards",
    "via",
    "with",
    "without",
}
# Vancouver-style author token: a (possibly hyphenated/multi-word) surname
# followed by 1-4 given-name initials with no separating periods — "Colby KM",
# "Gebru T", "Wardrip-Fruin N", "Lee J-S". Used to spot 2-author lists that the
# comma / spaced-single-initial heuristics below miss.
_VANCOUVER_AUTHOR_RE = re.compile(
    r"[A-Z][A-Za-z'’.\-]+"               # surname (hyphen/apostrophe ok)
    r"(?:\s+[A-Z][A-Za-z'’.\-]+){0,2}"   # optional extra surname words (Van Der Berg)
    r"\s+[A-Z](?:[-.]?[A-Z]){0,3}\.?"    # 1-4 initials: KM, FD, T, J-S, J.S.
)


def _looks_like_author_clause(clause: str) -> bool:
    """Return True for the leading author-list segment of a reference."""
    c = clause.strip()
    if not c:
        return False
    if c.count(",") >= 2:
        return True
    # Surname-initial lists often have several one-letter initials before title.
    initials = re.findall(r"\b[A-Z]\b", c)
    if len(initials) >= 3 and len(c.split()) <= 14:
        return True
    # Vancouver lists with exactly 2 authors have only ONE comma and multi-letter
    # initial blocks ("Colby KM, Hilf FD"), so the checks above miss them and the
    # author string gets mistaken for the title. Flag the clause when EVERY
    # comma-separated segment is a short surname+initials group. Require >=2
    # segments so a lone Title-Case title ending in an acronym ("… VQA") is never
    # misread as an author list.
    segs = [s.strip() for s in c.split(",") if s.strip()]
    if len(segs) >= 2 and all(
        len(s.split()) <= 4 and _VANCOUVER_AUTHOR_RE.fullmatch(s) for s in segs
    ):
        return True
    # "Given Surname and Given Surname" — an ACL/ICLR two-author list has NO comma, no
    # single-letter initials and one segment, so every check above misses it and the
    # author names are taken for the title ("Shahriar Golchin and Mihai Surdeanu"), which
    # makes the reference unresolvable. Each name group must be 2-4 capitalised words so
    # a genuine short title joined by "and" ("Vision and Language") is not swallowed.
    groups = [g.strip() for g in re.split(r"\s*(?:,|\band\b|&)\s*", c) if g.strip()]
    if 2 <= len(groups) <= 6 and all(
        2 <= len(g.split()) <= 4 and all(w[:1].isupper() for w in g.split() if w[:1].isalpha())
        for g in groups
    ):
        return True
    return False


def _looks_like_venue_clause(clause: str) -> bool:
    """Return True for common venue/proceedings clauses, not paper titles."""
    c = clause.strip(" .,")
    return bool(_VENUE_CLAUSE_RE.search(c))


def _likely_title(reference: str) -> str:
    """Best-effort extraction of the cited work's TITLE for a ``ti:`` search.

    Prefers a quoted segment (the common ``Authors. "Title". Venue`` form); else
    falls back to the longest dotted clause that is not an author list, a venue,
    a year, or an id/url. Returns ``""`` when nothing title-like is found — the
    caller then simply skips the title search (no regression).
    """
    ref = without_author_note(reference).strip()  # "[Anonymous]. Title": the note is no title
    m = _QUOTED_TITLE_RE.search(ref)
    if m:
        return (m.group(1) or m.group(2)).strip()
    head = re.split(r"(?i)\b(?:arxiv|doi|https?://)", ref)[0]
    for clause in re.split(r"\.\s+", head):
        c = clause.strip(" .,")
        if len(c) < 12 or re.search(r"\b(19|20)\d{2}\b", c):
            continue  # too short, or a year/venue tail
        if _looks_like_author_clause(c):
            continue  # looks like an author list
        if _looks_like_venue_clause(c):
            continue
        return c
    return ""


def _clean_title_variant(title: str) -> str:
    """Normalize a title for fielded metadata queries without changing meaning.

    A volume or edition printed after a book's title ("Deep learning, volume 1",
    "…, 2nd edition") is not part of it; searched with it, the indexes returned
    proceedings volumes named "…, Volume 1".
    """
    title = re.sub(r"\s+", " ", (title or "")).strip(" .")
    title = _SITE_SUFFIX_RE.sub("", title).strip(" .")
    while True:
        cut = _TITLE_LOCATOR_RE.sub("", title).strip(" .,;")
        if cut == title or len(cut) < 6:
            return title
        title = cut


def clean_title(title: str | None) -> str:
    """A cited title without its volume / edition locator ("Deep learning, volume 1" ->
    "Deep learning"), as the indexes print it."""
    return _clean_title_variant(title or "")


# A volume / edition locator at the end of a title.
_TITLE_LOCATOR_RE = re.compile(
    r"[,;(]?\s*(?:vol(?:ume)?\.?\s*\d+|\d+(?:st|nd|rd|th)\s+ed(?:ition|\.)?|"
    r"(?:second|third|fourth|fifth|revised)\s+edition|ed\.\s*\d+)\)?\s*$",
    re.IGNORECASE,
)


def _repeated_title(title: str) -> str:
    """The phrase a garbled title repeats, or ``""``: a title copied from a broken record
    ("Série scientifique … no unbiased estimator of the variance of k-fold
    cross-validation no unbiased estimator of the variance of k-fold cross-validation")
    is searched as the work it names twice."""
    # Words compared without their punctuation: the two copies need not be spelt alike
    # ("cross-validation" in one, "crossvalidation" in the other).
    words = title.split()
    norm = [re.sub(r"[\W_]+", "", w.lower()) for w in words]
    for size in range(len(words) // 2, 3, -1):
        for i in range(len(words) - 2 * size + 1):
            phrase = norm[i : i + size]
            for j in range(i + size, len(words) - size + 1):
                if norm[j : j + size] == phrase:
                    return " ".join(words[i : i + size])
    return ""


def _repeated_title_reference(reference: str) -> str:
    """``reference`` with its title replaced by the phrase the title repeats, or ``""``
    when the title does not repeat one."""
    title = _likely_title(reference)
    phrase = _repeated_title(_clean_title_variant(title)) if title else ""
    if not phrase or title not in reference:
        return ""
    return reference.replace(title, phrase, 1)


def _likely_titles(reference: str) -> list[str]:
    """Return queryable title variants, best first, deduped by normalized text."""
    title = _likely_title(reference)
    if not title:
        return []
    cleaned = _clean_title_variant(title)
    variants = [cleaned, title, _GLUED_SUBSCRIPT_RE.sub(r"\1 \2", cleaned), _repeated_title(cleaned)]
    out: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        variant = variant.strip()
        # Deduped on the words as an index reads them: "l0regularization" and
        # "l0 regularization" compare equal once matched, but are different searches.
        key = " ".join(re.sub(r"[^\w\s]", " ", variant.lower()).split())
        if len(variant) >= 6 and key and key not in seen:
            seen.add(key)
            out.append(variant)
    return out


def _title_tokens(title: str) -> set[str]:
    """Discriminative-ish tokens for guarding fuzzy title subset matches."""
    return {
        t
        for t in _norm_title(_clean_title_variant(title)).split()
        if len(t) > 1 and t not in _TITLE_TOKEN_STOPWORDS
    }


def _tokens(text: str) -> set[str]:
    return set(_norm_title(text).split())


def _looks_like_book(reference: str) -> bool:
    """A reference to a book: a publisher, an ISBN, an edition, a volume of a press."""
    return bool(_BOOK_RE.search(reference or ""))


_BOOK_RE = re.compile(
    r"\b(?:[A-Z][\w&.-]*\s+)?(?:Press|Publishers?|Publishing)\b|\bISBN\b|\b\d+(?:st|nd|rd|th)\s+ed(?:ition|\.)|"
    r"\bedition\b|\b(?:Springer|Wiley|Elsevier|O'Reilly|Addison[- ]Wesley|Prentice[- ]Hall|McGraw[- ]Hill|"
    r"Pearson|Morgan\s+Kaufmann|CRC|Chapman\s+(?:and|&)\s+Hall)\b",
    re.IGNORECASE,
)


def _should_search_openreview(reference: str) -> bool:
    """A reference to a venue whose papers live on OpenReview (workshops above all)."""
    return bool(_OPENREVIEW_RE.search(reference or ""))


_OPENREVIEW_RE = re.compile(
    r"\b(?:openreview|workshop|ICLR|TMLR|Transactions\s+on\s+Machine\s+Learning\s+Research|"
    r"International\s+Conference\s+on\s+Learning\s+Representations|NeurIPS|COLM|CoRL)\b",
    re.IGNORECASE,
)


def _has_digit(token: str) -> bool:
    return any(ch.isdigit() for ch in token)


def _title_tokens_contradict(reference: str, candidate_title: str) -> bool:
    """True when the candidate is missing too much of the cited title.

    ``token_set_ratio`` is intentionally recall-heavy, but it can over-score a
    generic subset ("OpenAI system card") while missing version-bearing tokens
    ("o3", "o4-mini"). This gate uses the extracted title only, not the whole
    reference, and rejects those subset false positives before author/year gates.
    """
    ref_titles = _likely_titles(reference)
    if not ref_titles:
        return False
    ref_tokens = _title_tokens(ref_titles[0])
    cand_tokens = _title_tokens(candidate_title)
    if not ref_tokens or not cand_tokens:
        return False

    # Numbers name the work: "GPT-3" is not "GPT-4", "Qwen2" is not "Qwen2.5", "Llama" is
    # not "Llama 2". The digit-bearing tokens of the two titles must be the same, the
    # one-character ones included — except a year the parser glued onto the end of the
    # cited title ("Attention is all you need 2017"), which is the reference's year.
    cand_nums = _title_numerals(candidate_title)
    if cand_nums not in _title_numerals_read(ref_titles[0]):
        return True

    overlap = len(ref_tokens & cand_tokens) / len(ref_tokens)
    if len(ref_tokens) <= 2:
        return overlap < 1.0
    if len(ref_tokens) <= 4:
        return overlap < (2 / 3)
    return overlap < 0.60


# An edition ("2nd", "3rd") is a version of the work, not part of its title.
_ORDINAL_RE = re.compile(r"^\d+(?:st|nd|rd|th)$")
_GLUED_YEAR_RE = re.compile(r"^(?:19|20)\d{2}[a-z]?$")


def _title_numerals(title: str) -> list[str]:
    """The digit-bearing tokens of a title, sorted, editions left out (see
    :func:`grounding.title_match.numerals`)."""
    return sorted(t for t in numerals(_clean_title_variant(title)) if not _ORDINAL_RE.match(t))


def _title_numerals_read(title: str) -> list[list[str]]:
    """:func:`_title_numerals` of a title parsed from a reference, and — when its last
    token is a year — of the title without it: the parser may have glued the reference's
    year onto the title."""
    out = [_title_numerals(title)]
    toks = norm_title(_clean_title_variant(title)).split()
    if len(toks) > 1 and _GLUED_YEAR_RE.match(toks[-1]):
        out.append(_title_numerals(" ".join(toks[:-1])))
    return out


def _main_title_query(reference: str) -> str:
    """The cited title's main title, to ask the indexes for when the whole title found
    nothing: the part before a colon, a spaced dash, an em dash or a question mark that
    more words follow (:func:`~.title_match.split_title`), of three words at least —
    or ``""``."""
    titles = _likely_titles(reference)
    if not titles:
        return ""
    main, _sub = split_title(titles[0])
    return main if len(main.split()) >= 3 else ""


def _query_title(title: str) -> str:
    """The words an index is asked for: the part after the first colon, when that part
    is at least three words and no shorter than the part before it; else the title.

    A citation can carry a prefix its record lacks ("I Speak, You Verify: Toward …"),
    and an index that searches by phrase (arXiv) then finds nothing; a record that has
    the prefix is found by its subtitle as well. A short subtitle names many works ("…:
    Fifteen years later"), so the whole title is asked for then. Matching is unchanged:
    the candidates are held against the whole cited title.
    """
    if ":" not in title:
        return title
    main, sub = (part.strip() for part in title.split(":", 1))
    n = len(sub.split())
    return sub if n >= 3 and n >= len(main.split()) else title


def _fold(text: str) -> str:
    """Lowercase with diacritics removed — "Müller" and "Muller" are one surname."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _author_part(reference: str) -> str:
    """The part of a reference that names its authors: everything before the title.

    A surname is looked for there and not in the title, where its words are not names
    ("Kalman filtering", "Bayes").
    """
    title = _likely_title(reference)
    if title:
        cut = (reference or "").find(title)
        if cut > 0:
            return reference[:cut]
    return reference or ""


def _ref_lead_author(reference: str) -> str:
    """The reference's first author as it prints them, or ``""`` when it names nobody.

    The reference the correctness stage builds separates its people with ";", so the
    first is what precedes the first ";". A printed reference separates them with commas
    or "and", and a surname-first entry ("Vaswani, A., Shazeer, N.") spends a comma inside
    a name: a lone word followed by bare initials is one name.
    """
    part = without_author_note(_author_part(reference))
    if not _likely_title(reference):
        part = _AUTHORS_END_RE.split(part, 1)[0]  # no title to stop at: the list's own end
    part = _ET_AL_RE.sub(" ", part.split('"')[0]).strip(" .,;")
    if not part:
        return ""
    if ";" in part:
        return part.split(";", 1)[0].strip(" .,")
    chunks = [c.strip(" .") for c in re.split(r",|\band\b|&", part) if c.strip(" .")]
    if not chunks:
        return ""
    first = chunks[0]
    if len(first.split()) == 1 and len(chunks) > 1 and all(is_initials(t) for t in chunks[1].split()):
        return f"{first}, {chunks[1]}"
    return first


_ET_AL_RE = re.compile(r"(?i)\bet\.?\s*al\b\.?")
# The end of a printed author list: a full stop after a word, not after an initial
# ("A. Author. A title." ends after "Author").
_AUTHORS_END_RE = re.compile(r"(?<=[^\W\d_]{2})\.\s")


def _printed_sentences(reference: str) -> list[str]:
    """The sentences of a printed reference before its identifiers, each with at least two
    content words and without the year that closes it ("…, 2025") — the candidates for
    its title when none could be told apart."""
    head = re.split(r"(?i)\b(?:arxiv|doi|https?://)", without_author_note(reference or ""))[0]
    out = []
    for c in re.split(r"\.\s+", head):
        c = _TRAILING_YEAR_RE.sub("", c.strip(" .,"))
        if len(content_tokens(c)) >= 2:
            out.append(c)
    return out


_TRAILING_YEAR_RE = re.compile(r"[,\s]+\(?(?:19|20)\d{2}[a-z]?\)?$")


def _first_author_agrees(reference: str, c) -> bool | None:
    """Is the candidate's first author the reference's first author — one person by the
    name rules (:func:`grounding.names.same_person`: every reading of each name, the
    given names compared in order, initials for names)? ``None`` when either names
    nobody. Position counts: the candidate's first author named third in the reference
    is not its first author."""
    lead = _ref_lead_author(reference)
    first = next((a for a in getattr(c, "authors", None) or [] if (a or "").strip()), "")
    if not lead or not first:
        return None
    return same_person(lead, first)


_HOST_NAMES = {
    "api.crossref.org": "Crossref",
    "export.arxiv.org": "arXiv",
    "arxiv.org": "arXiv (paper pages)",
    "api.semanticscholar.org": "Semantic Scholar",
    "api.openalex.org": "OpenAlex",
    "openlibrary.org": "Open Library",
    "api2.openreview.net": "OpenReview",
}

# Which source a lookup function asks, for the record of what a resolution searched.
_FN_SOURCE = (
    ("openalex", "OpenAlex"),
    ("openlibrary", "Open Library"),
    ("openreview", "OpenReview"),
    ("semantic_scholar", "Semantic Scholar"),
    ("crossref", "Crossref"),
    ("arxiv", "arXiv"),
)


# ───────────────────────────────────────────────────────────────
# The resolver
# ───────────────────────────────────────────────────────────────
def _arxiv_from_siblings(winner: Candidate, siblings: list[Candidate] | None) -> str:
    """The winner's arXiv id, recovered from another source that returned the same paper.

    A conference paper resolves to its publisher record — Crossref's ``10.1109/…`` — which
    carries a DOI and no arXiv id, while Semantic Scholar returns the same paper WITH its
    arXiv id in the very same fetch. Dropping it costs the full text: the DOI link is a
    landing page, so the paper is reduced to its abstract even though a preprint is one
    request away. Measured: nine cells of one table, whose citations are almost all
    IEEE-published, came back "we only saw the abstract".

    Gated on an exact normalised-title match, never a fuzzy one — a near-namesake's arXiv
    id would send the reader, and the judge, to the wrong paper.
    """
    if winner.arxiv_id or not siblings:
        return ""
    want = _norm_title(winner.title)
    if not want:
        return ""
    for other in siblings:
        if other is winner or not other.arxiv_id:
            continue
        if _norm_title(other.title) == want:
            return other.arxiv_id
    return ""


def _abstract_from_siblings(winner: Candidate, siblings: list[Candidate] | None) -> str:
    """The abstract of a same-title record returned beside ``winner``, when it has none.

    Same gate as :func:`_arxiv_from_siblings`: the normalised titles are equal.
    """
    if _readable(winner.abstract, winner.title) or not siblings:
        return ""
    want = _norm_title(winner.title)
    if not want:
        return ""
    for other in siblings:
        if other is not winner and _readable(other.abstract, other.title) and _norm_title(other.title) == want:
            return other.abstract
    return ""


def _is_thin(m: Resolved) -> bool:
    """A record with nothing to read: no abstract (a placeholder line is none), and no arXiv
    id to fetch the text by."""
    return not (_readable(m.abstract, m.title) or m.arxiv_id)


def _readable(abstract: str | None, title: str | None = None) -> bool:
    """An abstract of the work, not a placeholder (see
    :func:`paper_lookup.substantive_abstract`)."""
    return paper_lookup.substantive_abstract(abstract, title)


class MultiSourceResolver:
    """Resolve a cited reference to a canonical record via a match cascade.

    Satisfies the :class:`citation_verifier.interfaces.Resolver` Protocol::

        resolve(cite_key, reference) -> Resolved | None
        candidates(reference, max_results=4) -> list[Candidate]

    Args:
        settings: optional :class:`Settings`; used to read source enable-flags,
            ``CROSSREF_MAILTO``, and S2/OpenAlex keys. ``None`` => keyless floor.
        sources: explicit source order to query; ``None`` => :data:`DEFAULT_SOURCES`.
        validate_urls: whether ``resolve`` should HEAD/GET-check the matched URL
            (network, fail-soft). Defaults to True.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        sources: list[str] | None = None,
        validate_urls: bool = True,
    ) -> None:
        self.settings = settings
        self.sources: tuple[str, ...] = tuple(sources) if sources else DEFAULT_SOURCES
        self.validate_urls = validate_urls
        self._fetch_cache: dict[tuple[str, tuple[Any, ...]], list[Candidate]] = {}
        self._fetch_cache_lock = threading.RLock()
        self._failed = threading.local()  # per-thread: resolve() runs on worker threads

    # ── source fan-out ────────────────────────────────────────
    def candidates(self, reference: str, /, max_results: int = 4) -> list[Candidate]:
        """Union of every tier's candidates (the Protocol's gather method).

        :meth:`resolve` drives the tiers directly with short-circuit-on-match; this
        returns their union for external callers (e.g. ``lookup_paper``). Fail-soft.
        """
        return self._id_candidates(reference) + self._title_candidates(reference, max_results)

    def _fetch(self, fn: Any, *args: Any) -> list[Candidate]:
        """Fetch candidates once per resolver instance for identical source args.

        Only an answer is kept. A call that failed — it raised, or its source did not
        answer — returns ``[]`` like a source with nothing to say; kept, a repeat of it
        returned ``[]`` again without the failure being recorded, and a reference looked
        up twice in a run then read "searched, not found" after a search that never ran.
        """
        name = getattr(fn, "__name__", repr(fn))
        source = next((src for tag, src in _FN_SOURCE if tag in name), "")
        self._asked(source)
        key = (name, args)
        with self._fetch_cache_lock:
            cached = self._fetch_cache.get(key)
        if cached is not None:
            return list(cached)

        mark = paper_lookup.failure_count()
        try:
            rows = [_dict_to_candidate(d) for d in fn(*args)]
            answered = paper_lookup.failure_count() == mark
        except Exception:  # noqa: BLE001 — every source fails soft
            rows, answered = [], False
            if paper_lookup.failure_count() == mark:
                paper_lookup._record_failure(source or name)  # an error is no answer either
        if answered:
            with self._fetch_cache_lock:
                self._fetch_cache[key] = rows
        return list(rows)

    def arxiv_records(self, reference: str) -> tuple[str, list[Candidate]]:
        """The arXiv id ``reference`` prints and the arXiv records it names.

        For an old-style number without its archive that is every archive's paper with
        the number. ``("", [])`` when the reference prints no id; an empty list when the
        lookup failed. The fetch is the one :meth:`resolve` made, so asking costs nothing
        after a resolution in the same run.
        """
        ref_arxiv = _extract_arxiv_id(reference)
        if not ref_arxiv:
            return "", []
        fn = paper_lookup.fetch_arxiv_by_number if _is_bare_arxiv_number(ref_arxiv) else paper_lookup.fetch_arxiv_by_id
        return ref_arxiv, [c for c in self._fetch(fn, ref_arxiv) if c.arxiv_id and _same_arxiv_id(ref_arxiv, c.arxiv_id)]

    def _id_candidates(self, reference: str) -> list[Candidate]:
        """Tier 1: direct lookup by the reference's own DOI / arXiv id (no search)."""
        rows: list[Candidate] = []
        for fn, args in self._id_query_steps(reference):
            rows += self._fetch(fn, *args)
        return rows

    def _id_query_steps(self, reference: str) -> list[tuple[Any, tuple[Any, ...]]]:
        """Exact identifier lookups: the identifier's own registry first (arXiv for an arXiv
        id, Crossref for a DOI), then Semantic Scholar.

        S2 used to be asked first, for its abstracts. It is the index most often rate-limited,
        and the registries hold the record outright; a registry record without an abstract
        has one filled in afterwards (:meth:`_abstract_top_up`), S2 among the sources.
        """
        rows: list[tuple[Any, tuple[Any, ...]]] = []
        s2_key = getattr(self.settings, "s2_api_key", None)
        ref_arxiv = _extract_arxiv_id(reference)
        if ref_arxiv and _is_bare_arxiv_number(ref_arxiv):
            # Every archive's paper with that number; the title then picks among them.
            rows.append((paper_lookup.fetch_arxiv_by_number, (ref_arxiv,)))
        elif ref_arxiv:
            rows.append((paper_lookup.fetch_arxiv_by_id, (ref_arxiv,)))
            rows.append((paper_lookup.fetch_semantic_scholar_by_arxiv, (ref_arxiv, s2_key)))
        ref_doi = _extract_doi(reference)
        if ref_doi:
            rows.append((paper_lookup.fetch_crossref_by_doi, (ref_doi,)))
            rows.append((paper_lookup.fetch_semantic_scholar_by_doi, (ref_doi, s2_key)))
        return rows

    def _title_candidates(self, reference: str, max_results: int = 4) -> list[Candidate]:
        """Tier 2: one title query per index (:meth:`_title_query_steps`)."""
        rows: list[Candidate] = []
        for fn, args in self._title_query_steps(reference, max_results):
            rows += self._fetch(fn, *args)
        return _dedupe_candidates(rows)

    def _title_query_steps(
        self, reference: str, max_results: int = 4, *, query: str | None = None
    ) -> list[tuple[Any, tuple[Any, ...]]]:
        """One query per index, by the cited title alone, in a fixed order: Semantic
        Scholar, Crossref, arXiv, OpenAlex, Open Library (books only), OpenReview.

        The title alone — no author, no year, never the whole reference. Measured on 157
        references, the whole reference found nothing the title missed and lost most of
        what it found on arXiv and OpenAlex; an author or year added to the query is a
        second form of the same search. Every index is asked for every reference: routing
        by the reference's words ("ICML", "preprint") skipped arXiv for papers it holds.

        A title with a colon is asked for by the part after the colon
        (:func:`_query_title`), so a prefix the record lacks ("I Speak, You Verify: …")
        costs nothing — except at Semantic Scholar, whose ``/match`` compares whole titles
        and does not find a record that has the main title when asked without it.

        ``query``: ask every index for these words instead (the cited main title, on the
        second round of :meth:`resolve`).
        """
        titles = _likely_titles(reference)
        if not titles:
            return []
        title = query or titles[0]
        query = query or _query_title(title)
        oa_key = getattr(self.settings, "openalex_api_key", None)
        steps: list[tuple[Any, tuple[Any, ...]]] = [
            (paper_lookup.search_semantic_scholar_match, (title,)),
            (paper_lookup.search_crossref_by_fields, (query, None, max_results)),
            (paper_lookup.search_arxiv_by_title, (query, max_results, None)),
            (paper_lookup.search_openalex_by_title, (query, None, None, max_results, oa_key)),
        ]
        if _looks_like_book(reference):
            steps.append((paper_lookup.search_openlibrary, (query, None, None, max_results)))
        steps.append((paper_lookup.search_openreview, (query, max_results)))
        return steps

    def _asked(self, source: str) -> None:
        asked = getattr(self._failed, "asked", None)
        if asked is not None and source and source not in asked:
            asked.append(source)

    def searched_sources(self) -> list[str]:
        """Sources this thread's most recent :meth:`resolve` asked (cache hits ask none)."""
        return list(getattr(self._failed, "asked", []))

    # ── the cascade ───────────────────────────────────────────
    def resolve(self, cite_key: str, reference: str, /) -> Resolved | None:
        """Resolve ``reference`` to its best canonical match, or ``None``.

        Two tiers, each short-circuiting on the first answer that actually MATCHES (not
        merely returns rows):

          1. DOI / arXiv id -> direct lookup, matched by exact id.
          2. title -> one title-only query per index (:meth:`_title_query_steps`),
             each matched as it returns.

        ``cite_key`` is accepted for Protocol symmetry; matching is driven by
        ``reference`` content.

        Successful resolutions are cached on disk (see
        :mod:`citation_verifier.grounding.resolve_cache`) — the cascade costs seconds per
        reference and bibliographic records do not change. Set
        ``CITATION_VERIFIER_CACHE=""`` to disable.
        """
        self._failed.hosts = []
        self._failed.asked = []
        variant = self._cache_variant()
        cached = resolve_cache.read(reference, Resolved, variant)
        if cached is not None:
            return cached
        paper_lookup.reset_failures()
        found = self._resolve_uncached(reference)
        self._failed.hosts = paper_lookup.failures()
        if found is not None and not (self._failed.hosts and self._second_best(reference, found)):
            resolve_cache.write(reference, found, variant)
        return found

    def _cache_variant(self) -> str:
        """The settings a cached resolution depends on: whether Semantic Scholar is keyed
        (with a key it answers, and its record can win)."""
        return "s2key" if getattr(self.settings, "s2_api_key", None) else ""

    @staticmethod
    def _second_best(reference: str, found: Resolved) -> bool:
        """A hit that the index which failed might well have bettered: nothing to read,
        dated away from the citation, or by another first author. Cached, it would outlive
        the outage that caused it — every later run would be handed the same abstract-less
        record, the same repost, or the same namesake (a book's title found as another
        group's paper while the index holding the book was down). A miss is not cached for
        that reason; neither is this. Nor is a record without the identifier the reference
        prints — its arXiv id or its DOI: the record the failed source would have returned
        by that identifier is the cited work (with the arXiv full text), and a record found
        by title instead may be another paper of the same authors with a similar title."""
        ref_doi = _extract_doi(reference)
        return (
            _is_thin(found)
            or _year_rank(_extract_year(reference), found.year) == 0
            or _first_author_agrees(reference, found) is False
            or (bool(_extract_arxiv_id(reference)) and not found.arxiv_id)
            or (bool(ref_doi) and not ref_doi.startswith("10.48550/") and (found.doi or "").lower() != ref_doi)
        )

    def failed_sources(self) -> list[str]:
        """Sources that did not answer during this thread's most recent :meth:`resolve`.

        Empty means every source that was asked replied, or that the sources which did
        reply hold what the silent one holds (:meth:`covered_sources`) — so an unresolved
        reference was looked for and not found. Non-empty means the lookup was incomplete,
        and "not found" would be a claim about the sources that the run cannot back.
        """
        covered = set(self.covered_sources())
        return [s for s in self._silent_sources() if s not in covered]

    def covered_sources(self) -> list[str]:
        """Sources that did not answer during the most recent :meth:`resolve`, though the
        sources that did answer hold what they hold.

        Semantic Scholar builds its index from the publishers' records and arXiv, which
        Crossref and OpenAlex hold too (OpenAlex also the books, theses and working papers
        Crossref lacks). Without a key it is rate-limited most of the time, and a reference
        it did not answer for read "lookup incomplete" however many other indexes had
        looked — so the not-found verdict, and the severity that rests on it, changed with
        the rate limit from run to run. When Crossref and OpenAlex both answered, its
        silence leaves nothing unsearched. Every other source must answer itself.
        """
        silent = self._silent_sources()
        if "Semantic Scholar" not in silent:
            return []
        answered = set(self.searched_sources()) - set(silent)
        return ["Semantic Scholar"] if {"Crossref", "OpenAlex"} <= answered else []

    def _silent_sources(self) -> list[str]:
        """Every source that did not answer during the most recent :meth:`resolve`."""
        return list(dict.fromkeys(_HOST_NAMES.get(h, h) for h in getattr(self._failed, "hosts", [])))

    # ── other versions of a resolved work ─────────────────────
    # A work has versions — arXiv revisions, the preprint and the journal article — and an
    # index serves one of them. The correctness stage asks for the others when a citation
    # disagrees with the one served, so a citation of another version is not reported as
    # wrong. Asked only on a disagreement; successes are cached on disk.
    def arxiv_versions(self, resolved: Resolved) -> list[dict]:
        """Every arXiv version of the work ``resolved`` records, oldest first, as read off
        arXiv's own pages (``{"version", "title", "authors", "year", …}``); ``[]`` when the
        record carries no arXiv id or arXiv does not answer."""
        return self.arxiv_versions_by_id(_record_arxiv_stem(resolved))

    def arxiv_versions_by_id(self, arxiv_id: str) -> list[dict]:
        """:meth:`arxiv_versions` for an arXiv id: every version of that paper, oldest
        first, each with the title and authors it had then."""
        stem = _ARXIV_VERSION_TAIL_RE.sub("", (arxiv_id or "").strip())
        if not stem:
            return []
        root = namespace_dir("arxiv_versions", resolve_cache.versioned("v2"))  # v2: each version's own year
        hit = read_json(root, key_for(stem))
        if isinstance(hit, list) and hit:
            return hit
        versions = paper_lookup.fetch_arxiv_versions(stem)
        if versions:
            write_json(root, key_for(stem), versions)
        return versions

    def other_records(self, resolved: Resolved, title: str | None = None) -> list[dict]:
        """Records of the same work in other indexes — the proceedings or journal version
        of an arXiv record, the preprint of a published one: the same whole title
        (:func:`same_title` without the subtitle rule) and the same first author, or two
        people in common. Each is ``{"source", "title", "authors", "year", "venue", "doi"}``.

        A version can name other people than the record served: the NeurIPS version of a
        preprint adds two authors, and a citation of it lists them. Asked only when a
        citation disagrees with the record; found records are cached on disk.

        ``title``: look for records under this title instead of the record's — the title
        a citation gives, when it disagrees with the record's. A version can carry another
        title than the record served: the journal printed "Normalising Constants for
        Sequential Monte Carlo Samplers" where the arXiv preprint, which the citation
        copied, has "Normalizing Constants for Sequential Monte Carlo". The people rule is
        the same: the record's own people.

        arXiv is asked for the preprint unless the record is arXiv's own (then only under
        the cited title): a citation copies the preprint's people as often as the
        published version's.
        """
        title = title or resolved.title or ""
        by_cited = title != (resolved.title or "")
        first = next((a for a in resolved.authors or [] if (a or "").strip()), "")
        if not title or not first:
            return []
        root = namespace_dir("other_records", resolve_cache.versioned("v2"))
        key = key_for(title, first, resolved.source or "", resolved.doi or "")
        hit = read_json(root, key)
        if isinstance(hit, list) and hit:
            return hit
        # By the title alone, as the cascade asks (:meth:`_title_query_steps`); the people
        # rule below picks the work's own records out of what comes back.
        oa_key = getattr(self.settings, "openalex_api_key", None)
        rows: list[Candidate] = []
        rows += self._fetch(paper_lookup.search_crossref_by_fields, title, None, 4)
        rows += self._fetch(paper_lookup.search_openalex_by_title, title, None, None, 4, oa_key)
        if resolved.source != paper_lookup.SOURCE_ARXIV or by_cited:
            # The preprint: a citation copies its people as often as the published
            # version's ("Haiquan Wang" in an index for arXiv's "Huan Wang").
            rows += self._fetch(paper_lookup.search_arxiv_by_title, title, 4, None)
        if _should_search_openreview(f"{title} {resolved.venue or ''}") or (resolved.year or 0) >= 2017:
            rows += self._fetch(paper_lookup.search_openreview, title, 4)
        people = [a for a in resolved.authors if (a or "").strip()]
        out: list[dict] = []
        for c in _dedupe_candidates(rows):
            names = [a for a in c.authors if (a or "").strip()]
            if not names or not same_title(title, c.title, parts=False):
                continue
            shared = sum(1 for a in names if any(same_person(a, b) for b in people))
            if not (same_person(first, names[0]) or shared >= 2):
                continue
            if (c.source, c.year, tuple(names)) == (resolved.source, resolved.year, tuple(people)):
                continue  # the record itself
            out.append({"source": c.source, "title": c.title, "authors": names, "year": c.year,
                        "venue": c.venue, "doi": c.doi})
        if out:
            write_json(root, key, out)
        return out

    def doi_record(self, doi: str) -> tuple[str, dict | None]:
        """What ``doi`` is registered as (:func:`paper_lookup.lookup_doi`): ``("found",
        record)``, ``("missing", None)`` or ``("failed", None)``. Answers are cached on
        disk; a failure is not."""
        doi = (doi or "").strip().lower()
        root = namespace_dir("doi_records", "v1")
        hit = read_json(root, key_for(doi))
        if isinstance(hit, dict) and hit.get("status") in ("found", "missing"):
            return hit["status"], hit.get("record")
        status, record = paper_lookup.lookup_doi(doi)
        if status in ("found", "missing"):
            write_json(root, key_for(doi), {"status": status, "record": record})
        return status, record

    def arxiv_id_exists(self, arxiv_id: str) -> bool | None:
        """Does arXiv have a paper with this id (:func:`paper_lookup.arxiv_id_exists`)?
        ``None`` when arXiv did not answer. Answers are cached on disk."""
        stem = _ARXIV_VERSION_TAIL_RE.sub("", (arxiv_id or "").strip())
        root = namespace_dir("arxiv_ids", "v1")
        hit = read_json(root, key_for(stem))
        if isinstance(hit, dict) and "exists" in hit:
            return bool(hit["exists"])
        found = paper_lookup.arxiv_id_exists(stem)
        if found is not None:
            write_json(root, key_for(stem), {"exists": found})
        return found

    def _resolve_uncached(self, reference: str) -> Resolved | None:
        """:meth:`resolve` without the disk cache — the network cascade itself."""
        # A title copied from a broken record says its subject twice, after a prefix
        # that is no part of it. Matched as printed, the clean record of the work reads
        # as a contradiction (it lacks the prefix's words); so the work the title names
        # twice is looked for first, and the title as printed only if that finds nothing.
        named = _repeated_title_reference(reference)
        if named:
            found = self._cascade(named)
            if found is not None:
                return found
        return self._cascade(reference)

    def _cascade(self, reference: str) -> Resolved | None:
        """The identifier and title tiers for one reference string."""
        # 1) identifier, abstract-bearing first; stop at the first exact match.
        for fn, args in self._id_query_steps(reference):
            match = self._match(reference, self._fetch(fn, *args))
            if match is not None:
                return match

        # 2) title-field, one index at a time. Short-circuit on a match that STANDS:
        #    its first author is the reference's first author (one person by the name
        #    rules; :func:`_first_author_agrees`), its year is near the cited one, and
        #    it has the cited title. Otherwise it is held while the rest of the tier is
        #    asked:
        #    - another first author: a same-title record by other people — S2 returning
        #      "Devanbu" for the Hindle paper — must not win over the right one, and a
        #      real title under invented people is only accepted when no index has the
        #      cited people's record;
        #    - a year well away from the cited one: a reprint, a repost or another
        #      edition (the first record to turn up for a 2017 paper was a 2025 repost);
        #    and the held match is the answer only if nothing better turns up.
        ref_year = _extract_year(reference)
        ref_titles = _likely_titles(reference)

        def standing(m: Resolved) -> tuple[bool, bool, bool]:
            return (
                _first_author_agrees(reference, m) is not False,
                _year_rank(ref_year, m.year) > 0,
                not ref_titles
                or carries_title(reference, m.title)
                or any(same_title(t, m.title) for t in ref_titles),
            )

        #    And for what the record CARRIES: a record with no abstract and no arXiv id
        #    is the right work with nothing to read. With the index that usually answers
        #    first rate-limited, twenty of one paper's sixty citations were resolved to
        #    such records and came back "no abstract or introduction to judge from" —
        #    while the same papers sat on arXiv, one step further down this list. Such a
        #    match is held while the REST of the tier is asked — every source, not arXiv
        #    alone: a 1960s journal article's abstract is in Crossref and OpenAlex, a
        #    working paper's in OpenAlex, never on arXiv. The first readable match that
        #    stands wins; else the answer is chosen among everything returned.
        fallback = None
        thin: Resolved | None = None
        pool: list[Candidate] = []
        #    An index can hold a work under its main title alone ("Regularization Matters
        #    in Policy Optimization" for the cited "… - An Empirical Study on Continuous
        #    Control"), and a search by the whole cited title then finds nothing. When no
        #    index returned the cited title, the indexes are asked once more by the main
        #    title. The title rules are unchanged: a record with only the main title is
        #    the cited work only by the cited first author.
        rounds = [None]
        main = _main_title_query(reference)
        if main:
            rounds.append(main)
        for query in rounds:
            if query is not None and (thin is not None or fallback is not None):
                break
            for fn, args in self._title_query_steps(reference, 4, query=query):
                cands = self._fetch(fn, *args)
                pool += cands
                match = self._match(reference, cands)
                if match is None:
                    continue
                if all(standing(match)):
                    if not _is_thin(match):
                        return match
                    thin = thin or match
                    continue
                if fallback is None or standing(match) > standing(fallback):
                    fallback = match
        if thin is not None:
            # Over the whole pool a record that can be read is preferred — one step's
            # winner can be the unreadable twin of a readable record that step ranked
            # second ("sum" as cited, "Sums" with the abstract). Else the ranking runs
            # over everything, and a record that still wins takes the arXiv id (and
            # abstract) of a same-title record beside it.
            pool = _dedupe_candidates(pool)
            readable = [c for c in pool if c.arxiv_id or _readable(c.abstract, c.title)]
            best = self._match(reference, readable) if readable else None
            if best is not None and all(standing(best)):
                return best
            best = self._match(reference, pool)
            return best if best is not None and all(standing(best)) else thin
        # Every index has been asked once: the best that does not stand fully is the answer.
        return fallback

    def _match(
        self, reference: str, cands: list[Candidate]
    ) -> Resolved | None:
        """Run the DOI -> arXiv-id -> title rules over ``cands``."""
        if not cands:
            return None
        ref_doi = _extract_doi(reference)
        ref_arxiv = _extract_arxiv_id(reference)
        ref_year = _extract_year(reference)

        # An exact DOI/arXiv id is accepted ONLY if the title doesn't strongly
        # contradict the cited one — a real-but-wrong id (typo, or a fabricated
        # citation borrowing a live id) points at a different paper, which must be
        # 'unresolved', not a confident 'yes'. A reference that prints the record's
        # whole title does not contradict it, whatever the parser glued onto the title
        # it read ("… particles. e-Archivo", "… Optimization. now Publishers Inc").
        cited_title = _likely_title(reference)

        def agrees(c: Candidate) -> bool:
            return (
                carries_title(reference, c.title)
                or (bool(cited_title) and same_title(cited_title, c.title))
                or not _title_tokens_contradict(reference, c.title)
            )

        # 1) DOI exact match.
        if ref_doi:
            for c in cands:
                if c.doi and c.doi.lower() == ref_doi and agrees(c):
                    return self._to_resolved(c, MatchMethod.DOI, 1.0, cands)

        # 2) arXiv-id exact match.
        if ref_arxiv:
            for c in cands:
                if c.arxiv_id and _same_arxiv_id(ref_arxiv, c.arxiv_id) and agrees(c):
                    return self._to_resolved(c, MatchMethod.ARXIV, 1.0, cands)

        # 3) Title: the cited title itself, by the fixed title rules — never a title that
        #    is merely similar. Which of the records with that title is the cited one is
        #    then decided by the people:
        #    - the record's first author is the reference's first author (one person by the
        #      name rules): it is the cited work, also when the record has only the cited
        #      title's main title or its subtitle ("SafeAgent: A Survey of LLMs" cites "A
        #      Survey of LLMs");
        #    - another person: only a record with the WHOLE cited title, its content words
        #      in the cited order, is the cited work — its people are then a finding about
        #      the citation (a real title credited to invented authors) — and not on a
        #      short title, which namesakes share
        #      ("Deep learning", "Genie 2"); a part of the cited title by other people is
        #      another work ("Fifteen years later" is not "A tutorial on particle
        #      filtering and smoothing: Fifteen years later");
        #    - the reference names nobody (or the record does): the whole cited title, in
        #      a year that does not contradict it — the year identifies, it is not checked.
        # Among records alike in that, the order is: the first author's, then the one
        # naming more of the reference's people (two arXiv submissions of one title, the
        # later adding an author the citation lists), the one dated nearest the cited
        # year, the one at the venue the reference names (JASA 2007, not the 2005
        # technical report of the same paper), the one of the very year, and the one with
        # an abstract to read.
        titles = _likely_titles(reference) or ([cited_title] if cited_title else [])
        # A printed reference whose title could not be told from its other sentences
        # ("Gneiting and Raftery. Strictly proper scoring rules, prediction, and
        # estimation. JASA …" reads like an author list): one of its sentences must then be
        # the record's whole title — never a part of one.
        sentences = [] if titles else _printed_sentences(reference)
        if not titles and not sentences:
            return None

        def whole(c: Candidate) -> bool:
            return any(same_title_as_parsed(t, c.title, parts=False) for t in titles) or any(
                same_title(t, c.title, parts=False) for t in sentences
            )

        def same(c: Candidate) -> bool:
            return whole(c) or any(same_title_as_parsed(t, c.title) for t in titles)

        def whole_in_order(c: Candidate) -> bool:
            return any(same_title_as_parsed(t, c.title, parts=False, ordered=True) for t in titles) or any(
                same_title(t, c.title, parts=False, ordered=True) for t in sentences
            )

        ref_venues = _venues_named(reference)
        ranked = sorted(
            (
                (
                    whole(c),
                    same(c),
                    _first_author_agrees(reference, c) is True,
                    _people_named(reference, c),
                    _year_rank(ref_year, c.year),
                    bool(ref_venues & _venues_named(c.venue or "")),
                    ref_year is not None and c.year == ref_year,
                    _readable(c.abstract, c.title),
                    c,
                )
                for c in cands
            ),
            key=lambda t: t[:8],
            reverse=True,
        )
        short = len(content_tokens(_clean_title_variant((titles or sentences)[0]))) <= 2
        for is_whole, is_same, *_rest, c in ranked:
            if not is_same:
                break  # ranked: no later candidate has the cited title
            first = _first_author_agrees(reference, c)
            if first is False and (not is_whole or short or not whole_in_order(c)):
                continue
            if first is None:
                near = ref_year is None or c.year is None or abs(c.year - ref_year) <= YEAR_CORROBORATION_WINDOW
                if not is_whole or not near:
                    continue
            return self._to_resolved(c, MatchMethod.FUZZY_TITLE, 1.0, cands)

        return None

    def _to_resolved(self, c: Candidate, method: MatchMethod, score: float, siblings: list[Candidate] | None = None) -> Resolved:
        # Prefer S2's curated open-access PDF as the resolved URL: it points at the
        # actual paper text (so Stage-2 relevance can fetch full text for off-arXiv
        # papers, see stages/relevance.py) and is a strictly more useful "source"
        # link than a landing page. Falls back to the candidate's own URL.
        url = (c.extra or {}).get("oa_pdf") or c.url or None
        url_valid: bool | None = None
        if self.validate_urls and url:
            url_valid = paper_lookup.validate_url(url)
        arxiv_id = c.arxiv_id or _arxiv_from_siblings(c, siblings)
        abstract = c.abstract if _readable(c.abstract, c.title) else ""
        abstract = abstract or _abstract_from_siblings(c, siblings) or self._abstract_top_up(c) or c.abstract
        return Resolved(
            source=c.source,
            match_method=method,
            match_score=score,
            title=c.title or None,
            authors=list(c.authors),
            year=c.year,
            venue=c.venue or None,
            doi=c.doi or None,
            arxiv_id=arxiv_id or None,
            url=url,
            url_valid=url_valid,
            abstract=abstract or None,
        )

    def _abstract_top_up(self, c: Candidate) -> str:
        """Fill a missing abstract for an already-resolved candidate.

        Only ever reached when ``c.abstract`` is empty (see :meth:`_to_resolved`),
        so it never re-fetches an abstract we already have. The cascade prefers the
        paper's real text over an AI summary, and locates the paper by **exact
        identifier only** — never a title search, which would surface a near-namesake
        (e.g. GPT-2's "… Unsupervised Multitask Learners" vs the 2024
        "Instruction Pre-Training: … Supervised Multitask Learners") and feed the
        wrong paper's evidence to the judge:

          1. arXiv id  -> the real arXiv abstract, by exact id.
          2. DOI       -> OpenAlex's reconstructed abstract, by exact DOI.
          3. S2 tldr   -> S2's one-line AI summary (carried in ``extra``), the only
                          API-accessible evidence for off-arXiv reports whose
                          licensed abstract S2 withholds (GPT-2 / GPT-1).
        """
        # 1) arXiv abstract by exact id (S2's ArXiv externalId or a cited arXiv id).
        if c.arxiv_id:
            for cand in self._fetch(paper_lookup.fetch_arxiv_by_id, c.arxiv_id):
                if cand.abstract:
                    return cand.abstract
        # 2) OpenAlex abstract by exact DOI.
        if c.doi:
            oa_key = getattr(self.settings, "openalex_api_key", None)
            for cand in self._fetch(paper_lookup.fetch_openalex_by_doi, c.doi, oa_key):
                if _readable(cand.abstract, cand.title) and cand.doi.lower() == c.doi.lower():
                    return cand.abstract
        # 3) S2 by exact DOI — its abstract, else its one-line summary (a registry record,
        #    now asked first, carries neither).
        if c.doi and c.source != paper_lookup.SOURCE_S2:
            s2_key = getattr(self.settings, "s2_api_key", None)
            for cand in self._fetch(paper_lookup.fetch_semantic_scholar_by_doi, c.doi, s2_key):
                if (cand.doi or "").lower() == c.doi.lower():
                    if _readable(cand.abstract, cand.title):
                        return cand.abstract
                    if (cand.extra or {}).get("tldr"):
                        return _as_tldr(cand.extra["tldr"])
        # 4) S2 tldr fallback — already fetched during resolution, so no extra call.
        return _as_tldr((c.extra or {}).get("tldr") or "")


# ───────────────────────────────────────────────────────────────
# Module-level reference parsers (shared with stages via the resolver)
# ───────────────────────────────────────────────────────────────
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")


_ARXIV_VERSION_TAIL_RE = re.compile(r"v\d+$", re.IGNORECASE)


def _record_arxiv_stem(resolved: Resolved) -> str:
    """The arXiv id a record carries, without its version — from its arXiv id, or from
    arXiv's own DOI (``10.48550/arXiv.2006.13092``). ``""`` when it has none."""
    aid = resolved.arxiv_id or ""
    if not aid:
        m = re.match(r"(?i)10\.48550/arxiv\.(.+)$", resolved.doi or "")
        aid = m.group(1) if m else ""
    return _ARXIV_VERSION_TAIL_RE.sub("", aid.strip())


def _people_named(reference: str, c: Candidate) -> int:
    """How many of the candidate's authors the reference's author part names, by surname —
    a tie-breaker among records with the cited title and first author, never a reason to
    accept one."""
    surnames = {s for s in _author_surnames(c.authors) if s}
    tokens = set(_norm_title(_author_part(reference)).split())
    if not surnames or not tokens:
        return 0
    return sum(1 for s in surnames if any(_surname_matches_token(s, t) for t in tokens))


def _venues_named(text: str) -> frozenset[str]:
    """The venues (venue-table keys) a text names, preprint servers left out."""
    return frozenset(v for v in venues.venue_ids(text or "") if venues.venue_kind(v) != "preprint")


def _year_rank(ref_year: int | None, year: int | None) -> int:
    """2 when a record's year agrees with the reference's (within the window), 1 when
    either is unknown, 0 when they disagree — for ranking, never for rejecting."""
    if ref_year is None or year is None:
        return 1
    return 2 if abs(int(year) - ref_year) <= YEAR_CORROBORATION_WINDOW else 0


def _extract_year(reference: str) -> int | None:
    """Pull the most plausible publication year from a reference string."""
    matches = _YEAR_RE.findall(reference or "")
    if not matches:
        return None
    return max(int(m) for m in matches)  # references often end with the pub year


def _dict_to_candidate(d: dict) -> Candidate:
    """Adapt a :mod:`paper_lookup` candidate dict to a :class:`Candidate`."""
    return Candidate(
        source=str(d.get("source", "")),
        title=str(d.get("title", "") or ""),
        authors=list(d.get("authors", []) or []),
        year=d.get("year"),
        venue=str(d.get("venue", "") or ""),
        doi=str(d.get("doi", "") or ""),
        arxiv_id=str(d.get("arxiv_id", "") or ""),
        url=str(d.get("url", "") or ""),
        abstract=str(d.get("abstract", "") or ""),
        extra={
            k: v
            for k, v in d.items()
            if k == "type" or (k in ("tldr", "oa_pdf") and v)
        },
    )


TLDR_LABEL = "[AI-generated one-line summary (Semantic Scholar TLDR), not the work's abstract]"


def _as_tldr(text: str) -> str:
    """An S2 TLDR, labelled as what it is wherever it is read as the work's text: a
    model's summary of the paper is not the paper's own words, and the judge and the
    report must not take it for them."""
    text = (text or "").strip()
    return f"{TLDR_LABEL} {text}" if text else ""


def _fetch(fn: Any, *args: Any) -> list[Candidate]:
    """Call a :mod:`paper_lookup` search/fetch fn, wrap its dicts as Candidates.

    Returns ``[]`` on any error so every source stays fail-soft.
    """
    try:
        return [_dict_to_candidate(d) for d in fn(*args)]
    except Exception:  # noqa: BLE001 — every source fails soft
        return []


def _dedupe_candidates(cands: list[Candidate]) -> list[Candidate]:
    """Keep source fan-out from returning the same canonical row several times."""
    out: list[Candidate] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for c in cands:
        key = (
            c.source,
            _norm_title(c.title),
            c.doi.lower(),
            _ARXIV_VERSION_RE.sub("", c.arxiv_id.lower()),
            c.url,
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out
