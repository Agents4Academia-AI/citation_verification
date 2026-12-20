"""
grounding/web_lookup.py — the web, as the last place a reference is looked for.

Every index has been asked and none returned the cited work. A finder (a model with web
search — see :mod:`citation_verifier.backends.web_search`) names the result URLs that are
the work's own pages, and this module reads them. It decides; the finder does not.

* **A record behind the URL.** An identifier in it — an arXiv id, a DOI (also inside a
  publisher URL), an ACL Anthology id, an OpenReview id, an ISBN — or in the page's
  citation tags is fetched from its index, and the record is matched to the reference by
  the resolver's own title / author / year gates. The record, not the web page, is the
  evidence: a web hit alone never makes a reference exist.
* **The page itself**, when no record stands behind it: a blog post, a repository, a model
  card, a leaderboard, a report. It is checked like a record: its title must match the
  cited title, and its authors and year are what the page itself states — its citation
  tags, or the byline and date printed beside the title (an organisation: the site it
  owns). A page naming none of the cited authors there is not the work; what it does name
  is compared with the citation, so a wrong year or co-author is reported.

* **A listing on the issuing institution's own site**: a department's technical-report
  list names the report, its number and its author, and is often all that is online of a
  report from before the web. A list runs over several pages, and the search returns
  whichever page it returns — so the list's other pages are read too.

Outcomes are cached on disk (``web/v2``), including a search that found nothing, so a
re-run does not pay for the same fabricated reference twice; an outcome reached while an
index failed is not cached. The number of lookups per run is capped.
"""

from __future__ import annotations

import html
import re
import threading
import unicodedata
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from ..diskcache import key_for, namespace_dir, read_json, write_json
from ..errors import ModelUnavailable
from ..schema import CitedAs, MatchMethod, Resolved
from . import paper_lookup
from .resolver import (
    _dict_to_candidate,
    _likely_title,
    _norm_title,
    _repeated_title,
    clean_title,
)
from .title_match import carries_title, content_tokens, norm_title, same_title, split_title

__all__ = ["WebLocator", "WebLookup", "locator_for", "read_cited_url"]

_VERSION = "v3"
_ON_HOST_URLS = 6  # pages of the cited institution's site read per lookup
_SIBLING_PAGES = 8  # other pages of a report list followed per lookup
_PAGE_BYTES = 800_000
_PDF_BYTES = 8_000_000

_ARXIV_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})", re.I)
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s?#&\"'<>]+)")
_DOI_TAIL_RE = re.compile(r"(?:\.pdf|/(?:full|abstract|pdf|epdf|html|meta|summary))+$", re.I)
_ACL_URL_RE = re.compile(r"aclanthology\.org/((?:\d{4}\.[\w-]+\.\d+)|(?:[A-Z]\d{2}-\d{4}))", re.I)
_OPENREVIEW_URL_RE = re.compile(r"openreview\.net/(?:forum|pdf)\?id=([\w-]+)")
_ISBN_RE = re.compile(r"(?:isbn[=/:]?|/isbn/)\s*(97[89][\d-]{10,14}|\d[\d-]{8,11}[\dX])", re.I)


@dataclass
class WebLookup:
    """What a web lookup came to.

    ``status``: ``record`` (an index record found through the web), ``page`` (the work's
    own web page), ``none`` (searched, not found), ``failed`` or ``skipped``; for the URL a
    citation prints (:func:`read_cited_url`), ``other`` (it shows something else) or
    ``blocked`` (it refused to be read). ``origin`` is ``web`` (a web search) or ``url``
    (the cited URL).
    """

    status: str
    resolved: Resolved | None = None
    urls: list[str] = field(default_factory=list)
    detail: str = ""
    origin: str = "web"


class WebLocator:
    """Find a reference on the web and read what is found.

    Args:
        search: ``reference -> (urls_chosen, urls_seen)`` — the finder.
        match: ``(reference, candidates) -> Resolved | None`` — the resolver's matcher.
        max_lookups: lookups allowed for this locator's lifetime (one run).
        fetch_page: ``url -> html`` (injectable for tests).
    """

    def __init__(
        self,
        search: Any,
        match: Any,
        *,
        max_lookups: int = 30,
        concurrency: int = 3,
        fetch_page: Any = None,
    ) -> None:
        self.search = search
        self.match = match
        self.max_lookups = max_lookups
        self.fetch_page = fetch_page or _fetch_page
        self.lookups = 0
        self.unavailable = ""
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(max(1, concurrency))

    def locate(self, reference: str, cited: CitedAs) -> WebLookup:
        """Look for the work ``reference`` cites. Never raises."""
        reference = (reference or "").strip()
        if not reference:
            return WebLookup("skipped", detail="no reference text")
        root = namespace_dir("web", _VERSION)
        key = key_for("web", reference)
        cached = read_json(root, key)
        if isinstance(cached, dict) and cached.get("status") in ("record", "page", "none"):
            try:
                resolved = Resolved(**cached["resolved"]) if cached.get("resolved") else None
            except Exception:  # noqa: BLE001 — a stale shape is a miss
                resolved = None
            if resolved is not None or cached["status"] == "none":
                return WebLookup(cached["status"], resolved, list(cached.get("urls") or []),
                                 cached.get("detail") or "cached")
        with self._lock:
            if self.unavailable:
                return WebLookup("failed", detail=f"the search model is unavailable ({self.unavailable})")
            if self.lookups >= self.max_lookups:
                return WebLookup("skipped", detail=f"the limit of {self.max_lookups} web lookups per paper was reached")
            self.lookups += 1
        # The finder is given the reference as printed: the string the indexes are asked
        # with is rebuilt from the parsed fields and drops what follows the title — "Technical
        # Report 348, Department of Statistics, University of Chicago" — which is what finds
        # a report, and what says whose site its listing is on.
        printed = (cited.raw or "").strip() or reference
        with self._slots:
            try:
                chosen, seen = self.search(printed)
            except ModelUnavailable as exc:
                with self._lock:
                    self.unavailable = str(exc)[:200]
                return WebLookup("failed", detail=f"the search model is unavailable ({exc})")
            except Exception as exc:  # noqa: BLE001 — a failed search is not a finding
                return WebLookup("failed", detail=f"web search failed ({type(exc).__name__})")
            paper_lookup.reset_failures()
            urls = list(chosen or [])
            # Pages of the institution or publisher the citation names, among what the
            # searches returned, are read too: a department's report list or a publisher's
            # catalogue is not the work, so the model may not pick it, yet it records it.
            # Pages whose address reads as a list of reports or publications go first.
            known = {_address(u) for u in urls}
            on_host = []
            for u in _on_cited_hosts(seen or [], reference, cited):
                if _address(u) not in known:
                    known.add(_address(u))
                    on_host.append(u)
            on_host.sort(key=lambda u: not _LISTING_PATH_RE.search(urllib.parse.urlsplit(u).path))
            urls += on_host[:_ON_HOST_URLS]
            outcome = self._read(reference, cited, urls)
            index_failed = bool(paper_lookup.failures())
        if not index_failed:
            write_json(root, key, {
                "status": outcome.status,
                "resolved": outcome.resolved.model_dump(mode="json") if outcome.resolved else None,
                "urls": outcome.urls,
                "detail": outcome.detail,
            })
        return outcome

    # ── reading what was found ─────────────────────────────────────
    def _read(self, reference: str, cited: CitedAs, urls: list[str]) -> WebLookup:
        rows: list[dict] = []
        for url in urls:
            rows += _records_behind(url, cited.year)
        found = self.match(reference, [_dict_to_candidate(r) for r in rows]) if rows else None
        if found is not None:
            return WebLookup("record", found, urls)
        listings: list[tuple[str, dict]] = []
        for url in urls:
            page = _read_page(self.fetch_page, url)
            if not page:
                continue
            ids = [page.get("doi"), page.get("arxiv_id")]
            extra = _records_for_ids(*ids, year=cited.year) if any(ids) else []
            if extra:
                found = self.match(reference, [_dict_to_candidate(r) for r in extra])
                if found is not None:
                    return WebLookup("record", found, urls)
            work = _page_as_work(reference, cited, page, url)
            if work is not None:
                return WebLookup("page", work[0], urls, work[1])
            if not page.get("pdf") and _hosted_by_cited(page["host"], reference, cited):
                listings.append((url, page))
        # The other pages of a list on the cited institution's site: the search returned
        # one page of a department's report list, the report is on another.
        visited = {_address(u) for u in urls}
        followed = 0
        for url, page in listings:
            for link in _sibling_pages(url, page.get("links") or []):
                if _address(link) in visited or followed >= _SIBLING_PAGES:
                    continue
                visited.add(_address(link))
                followed += 1
                sibling = _read_page(self.fetch_page, link)
                work = _page_as_work(reference, cited, sibling, link) if sibling else None
                if work is not None:
                    return WebLookup("page", work[0], [*urls, link], work[1])
        return WebLookup("none", urls=urls)


def locator_for(search: Any, resolver: Any, settings: Any = None) -> WebLocator | None:
    """A locator over ``resolver``'s own matcher, with the run's lookup cap
    (``web_search_max_lookups``); ``None`` without a finder or a matcher."""
    match = getattr(resolver, "_match", None)
    if search is None or not callable(match):
        return None
    raw = settings.get("web_search_max_lookups") if isinstance(settings, dict) else getattr(
        settings, "web_search_max_lookups", None
    )
    return WebLocator(search, match, max_lookups=int(raw or 50))


# ── the URL a citation prints ────────────────────────────────────────────────
# Sites whose address names a repository or a model: /<owner>/<name>.
_REPOSITORY_HOSTS = frozenset(("github.com", "gitlab.com", "bitbucket.org", "codeberg.org", "huggingface.co"))
# What sets a site's name apart from a page's title: "Title | Site", "Title — Site",
# "Site - Title", "Title · Site".
_SITE_SEP_RE = re.compile(r"\s+[|·—–-]\s+|\s*\|\s*")
# A page heading that labels the title ("Title: …", arXiv) or an id before it ("[2408.08998] …").
_TITLE_LABEL_RE = re.compile(r"^\s*(?:title\s*:\s*|\[[^\]]{1,40}\]\s*)", re.I)
# Where the name of a work ends in its title: "EasyR1: An efficient … framework",
# "LangChain, October 2022", "R1-V (2025)", "Tool — a library".
_NAME_END_RE = re.compile(r"\s*[:,(]\s*|\s+[-–—]\s+")
_PDF_HEAD = 3000  # characters of a PDF's first page in which its title is printed
_PDF_MIN_WORDS = 3  # a shorter title is printed on too many first pages to identify one


def read_cited_url(
    reference: str, cited: CitedAs, url: str, match: Any = None, *, fetch_page: Any = None
) -> WebLookup:
    """What the URL a citation prints shows, read by fixed rules. Never raises.

    The URL is the citation's own claim of where the work is, and it is checked like any
    other: an address that answers proves only that something is there.

    * **An identifier in it** — an arXiv id, a DOI, an ACL Anthology id, an OpenReview id, an
      ISBN — or in the page's citation tags: the index record behind it, held against the
      reference by the resolver's own rules (``match``), with the URL's DOI or arXiv id
      counted as printed — so the record carrying it is the cited work unless its title
      contradicts the cited one. A record that is not the cited work is reported: the URL
      leads to another work.
    * **The page**, when no record is the cited work. It is the cited work when it shows the
      cited title:

      - one of its titles (citation tags, ``og:title``, ``<title>``, ``<h1>``) is the cited
        title by the title rules, once a site name set off by "|", "·" or a spaced dash, a
        "Title:" label or a bracketed id is removed;
      - a PDF's first page prints the cited title in full (three content words or more);
      - a repository or model page is named as the cited title names the work ("EasyR1" for
        "EasyR1: An efficient … framework", "langchain" for "LangChain, 2022").

      Its authors, year and venue are what the page's citation tags state, and none when
      they state none: the citation's own are never copied in, so a page without tags
      leaves the cited authors unchecked, and says so.

    Statuses: ``record``, ``page``, or ``other`` with ``detail`` saying what the URL shows.
    """
    fetch = fetch_page or _fetch_page
    # The identifiers the URL carries are the citation's own, as if printed: a record
    # carrying one is accepted unless its title contradicts the cited title.
    doi, arxiv_id = _url_ids(url)
    reference = " ".join(p for p in (reference, f"doi:{doi}" if doi else "", f"arXiv:{arxiv_id}" if arxiv_id else "") if p)
    try:
        rows = _records_behind(url, cited.year) if callable(match) else []
        found = match(reference, [_dict_to_candidate(r) for r in rows]) if rows else None
        if found is not None:
            return WebLookup("record", found, [url], "read at the cited URL: the index record its identifier names", origin="url")
        page = _read_page(fetch, url)
        if page and callable(match) and not rows:
            ids = [page.get("doi"), page.get("arxiv_id")]
            rows = _records_for_ids(*ids, year=cited.year) if any(ids) else []
            found = match(reference, [_dict_to_candidate(r) for r in rows]) if rows else None
            if found is not None:
                return WebLookup("record", found, [url], "read at the cited URL: the index record its page names", origin="url")
        work = _cited_page_as_work(reference, cited, page, url)
    except Exception:  # noqa: BLE001 — a page that cannot be read is not a finding
        return WebLookup("other", urls=[url], detail="", origin="url")
    if work is not None:
        return WebLookup("page", work[0], [url], work[1], origin="url")
    if rows:
        other = next((r.get("title") for r in rows if r.get("title")), "")
        return WebLookup("other", urls=[url], detail=f"the cited URL leads to another work: '{_clip(other)}'", origin="url")
    shown = next(iter((page or {}).get("titles") or []), "")
    detail = (
        f"the cited URL answers, but its page does not show the cited title (the page reads '{_clip(shown)}')"
        if shown
        else "the cited URL answers, but no title could be read from its page"
    )
    return WebLookup("other", urls=[url], detail=detail, origin="url")


def _cited_page_as_work(reference: str, cited: CitedAs, page: dict | None, url: str) -> tuple[Resolved, str] | None:
    """The page at the cited URL as the cited work (see :func:`read_cited_url`), or ``None``."""
    wanted = clean_title(cited.title or _likely_title(reference))
    wanted = _repeated_title(wanted) or wanted
    if not norm_title(wanted):
        return None
    title = _title_shown(wanted, page, url)
    if not title:
        return None
    page = page or {}
    stated = [a for a in page.get("authors") or [] if (a or "").strip()]
    year = page.get("year")
    read = "its title" + (", authors" if stated else "") + (" and year" if year else "") + " read off it"
    if not stated:
        read += "; it states no authors, so the cited ones are not checked"
    resolved = Resolved(
        source="url",
        match_method=MatchMethod.DIRECT_URL,
        match_score=1.0,
        title=title,
        authors=stated,
        year=year,
        venue=page.get("venue") or None,
        url=url,
        url_valid=True,
        abstract=(page.get("description") or "")[:4000] or None,
    )
    return resolved, f"read at the cited URL: the work's own page — {read}"


def _title_shown(wanted: str, page: dict | None, url: str) -> str:
    """The title under which the page shows the cited work, or ``""``."""
    if page and page.get("pdf"):
        printed = norm_title(page["text"][:_PDF_HEAD])
        if len(content_tokens(wanted)) >= _PDF_MIN_WORDS and norm_title(wanted) in printed:
            return wanted
        return ""
    # A page that shows only the cited title's MAIN part — a name: "LangChain" — vouches for
    # no subtitle; an invented "LangChain: Verified long-horizon memory for autonomous
    # agents" is not the LangChain repository. The name stands for the cited title only
    # when the title is the name, or when the page shows the rest of the title too. (A page
    # showing the subtitle without the main title is the cited work, as a record is.)
    main, sub = split_title(wanted)
    for shown in [*((page or {}).get("titles") or []), *((page or {}).get("headings") or [])]:
        for part in _title_parts(shown):
            if not norm_title(part) or not same_title(wanted, part):
                continue
            if main and norm_title(part) == norm_title(main) and not _page_shows(page, sub):
                continue
            return part
    name = _repository_name(url)
    pieces = _NAME_END_RE.split(wanted, maxsplit=1)
    lead, rest = pieces[0], (pieces[1] if len(pieces) > 1 else "")
    if name and len(_key(name)) >= 2 and _key(name) == _key(lead):
        if not norm_title(_DATE_RE.sub("", rest).strip(" ),.")):
            return name  # the title is the name (and perhaps a date: "Langchain, October 2022")
        if _page_shows(page, rest):
            return wanted
    return ""


_DATE_RE = re.compile(
    r"(?i)\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\b|\b(?:19|20)\d{2}\b"
)


def _page_shows(page: dict | None, text: str) -> bool:
    """Does the page show ``text`` — as (a part of) its title, a heading, or in its
    description, word for word?"""
    page = page or {}
    shown = [*(page.get("titles") or []), *(page.get("headings") or []), page.get("description") or ""]
    return any(norm_title(part) and same_title(text, part) for s in shown for part in _title_parts(s)) or any(
        carries_title(s, text) for s in shown
    )


def _title_parts(shown: str) -> list[str]:
    """A page title as it is, and without the site name set off at its end, its start, or both."""
    shown = _TITLE_LABEL_RE.sub("", shown or "").strip()
    out = [shown]
    seps = list(_SITE_SEP_RE.finditer(shown))
    if seps:
        out += [shown[: seps[-1].start()], shown[seps[0].end() :]]
        if len(seps) > 1:
            out.append(shown[seps[0].end() : seps[-1].start()])
    return [p.strip() for p in out if p.strip()]


def _repository_name(url: str) -> str:
    """The repository (or model) a repository-host URL names: ``EasyR1`` for
    ``github.com/hiyouga/EasyR1``; ``""`` for any other URL."""
    parts = urllib.parse.urlsplit(url or "")
    host = parts.netloc.lower().removeprefix("www.")
    segments = [s for s in parts.path.split("/") if s]
    if host == "huggingface.co" and segments[:1] in (["datasets"], ["spaces"]):
        segments = segments[1:]
    if host not in _REPOSITORY_HOSTS or len(segments) < 2:
        return ""
    return segments[1].removesuffix(".git")


def _key(name: str) -> str:
    """A name's letters and digits, lowercased: "Code-R1" and "code-r1" are one name."""
    return re.sub(r"[^a-z0-9]", "", _fold(name))


def _clip(text: str, n: int = 80) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


# ── identifiers in URLs ──────────────────────────────────────────────────────
def _url_ids(url: str) -> tuple[str, str]:
    """``(doi, arxiv_id)`` a URL carries — an ACL Anthology address is its DOI."""
    arxiv = _ARXIV_URL_RE.search(url or "")
    doi = _doi_in(url)
    acl = _ACL_URL_RE.search(url or "")
    if acl and not doi:
        doi = f"10.18653/v1/{acl.group(1)}"
    return doi, arxiv.group(1) if arxiv else ""


def _records_behind(url: str, year: int | None) -> list[dict]:
    """Index records for the identifiers a URL carries."""
    doi, arxiv_id = _url_ids(url)
    rows = _records_for_ids(doi, arxiv_id, year=year)
    openreview = _OPENREVIEW_URL_RE.search(url or "")
    if openreview:
        rows += paper_lookup.fetch_openreview_by_id(openreview.group(1))
    isbn = _ISBN_RE.search(url or "")
    if isbn:
        rows += paper_lookup.fetch_openlibrary_by_isbn(isbn.group(1), year)
    return rows


def _records_for_ids(doi: str | None, arxiv_id: str | None, *, year: int | None = None) -> list[dict]:
    rows: list[dict] = []
    if arxiv_id:
        rows += paper_lookup.fetch_arxiv_by_id(arxiv_id)
    if doi:
        rows += paper_lookup.fetch_crossref_by_doi(doi)
    return rows


def _doi_in(text: str) -> str:
    m = _DOI_RE.search(urllib.parse.unquote(text or ""))
    return _DOI_TAIL_RE.sub("", m.group(1)).rstrip(".,;)") if m else ""


# ── the page itself ──────────────────────────────────────────────────────────
def _fetch_page(url: str) -> str:
    """A page's HTML (the first few hundred KB), or the text of a PDF's first two pages
    marked with a leading ``\x0c``, or ``""``. Never raises.

    Many works' own page IS a PDF — a journal's article file, a workshop paper, a technical
    report — so a search result that is one is read too. A scanned PDF has no text and
    cannot be checked.
    """
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": paper_lookup.USER_AGENT, "Accept": "text/html,application/pdf"}
        )
        with urllib.request.urlopen(req, timeout=25) as resp:  # noqa: S310 — a search result URL
            kind = (resp.headers.get("Content-Type") or "").lower()
            if "pdf" in kind or (not kind and url.lower().endswith(".pdf")):
                return "\x0c" + _pdf_head_text(resp.read(_PDF_BYTES))
            if "html" not in (kind or "html"):
                return ""
            return resp.read(_PAGE_BYTES).decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""


def _pdf_head_text(data: bytes) -> str:
    """The text of a PDF's first two pages (PyMuPDF, else pypdf), or ``""``."""
    try:
        import fitz  # noqa: PLC0415 — optional

        with fitz.open(stream=data, filetype="pdf") as doc:
            text = " ".join(doc[i].get_text() for i in range(min(2, len(doc))))
            if len(text.strip()) >= 40:
                return text
    except Exception:  # noqa: BLE001
        pass
    try:
        import io

        from pypdf import PdfReader  # noqa: PLC0415 — optional

        reader = PdfReader(io.BytesIO(data))
        text = " ".join((reader.pages[i].extract_text() or "") for i in range(min(2, len(reader.pages))))
        if len(text.strip()) >= 40:
            return text
    except Exception:  # noqa: BLE001
        pass
    from .local_ocr import read_scan

    return read_scan(data, max_pages=2)


_META_RE = re.compile(r"<meta\s+[^>]*?(?:name|property)\s*=\s*[\"']([^\"']+)[\"'][^>]*?content\s*=\s*[\"']([^\"']*)[\"']", re.I)
_META_REV_RE = re.compile(r"<meta\s+[^>]*?content\s*=\s*[\"']([^\"']*)[\"'][^>]*?(?:name|property)\s*=\s*[\"']([^\"']+)[\"']", re.I)
_TITLE_TAG_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.I | re.S)
_HREF_RE = re.compile(r"<a\s[^>]*?href\s*=\s*[\"']([^\"'#][^\"']*)[\"']", re.I)
_MAX_LINKS = 1000
_LISTING_PATH_RE = re.compile(r"(?i)report|paper|thes[ie]s|dissertation|publication|librar|series|archive")
_PAGE_PARAM_RE = re.compile(r"(?i)(?:^|&)(?:page|pg|p|start|offset)=\d+")


def _read_page(fetch: Any, url: str) -> dict | None:
    """Title, authors, year, identifiers and text of a page, from its HTML — or, for a
    PDF, its first pages' text (``titles`` empty: the title is looked for in the text)."""
    raw = fetch(url) or ""
    if not raw:
        return None
    if raw.startswith("\x0c"):
        text = " ".join(raw[1:].split())
        if len(text) < 40:
            return None  # a scan, or an empty file: nothing to check
        return {"titles": [], "headings": [], "authors": [], "year": None, "venue": "", "doi": _doi_in(text[:3000]),
                "arxiv_id": "", "description": "", "host": urllib.parse.urlsplit(url).netloc.lower(),
                "path": urllib.parse.urlsplit(url).path.lower(), "text": text[:20_000], "pdf": True}
    meta: dict[str, list[str]] = {}
    for name, content in _META_RE.findall(raw):
        meta.setdefault(name.lower(), []).append(html.unescape(content).strip())
    for content, name in _META_REV_RE.findall(raw):
        meta.setdefault(name.lower(), []).append(html.unescape(content).strip())
    links = list(dict.fromkeys(
        urllib.parse.urljoin(url, html.unescape(h)).split("#", 1)[0] for h in _HREF_RE.findall(raw)
    ))[:_MAX_LINKS]
    title_tag = _TITLE_TAG_RE.search(raw)
    titles = [t for t in (
        *(meta.get("citation_title") or []), *(meta.get("og:title") or []),
        html.unescape(title_tag.group(1)).strip() if title_tag else "",
    ) if t]
    date = next(iter(meta.get("citation_publication_date") or meta.get("citation_date") or meta.get("citation_year") or []), "")
    year = re.search(r"\b(19|20)\d{2}\b", date)
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    host = urllib.parse.urlsplit(url).netloc.lower()
    headings = [" ".join(html.unescape(re.sub(r"<[^>]+>", " ", h)).split()) for h in _H1_RE.findall(raw)[:5]]
    return {
        "titles": titles,
        "headings": [h for h in headings if h],
        "authors": meta.get("citation_author") or [],
        "year": int(year.group(0)) if year else None,
        "venue": next(iter(meta.get("citation_conference_title") or meta.get("citation_journal_title") or []), ""),
        "doi": _doi_in(" ".join(meta.get("citation_doi") or meta.get("dc.identifier") or [])),
        "arxiv_id": next(iter(meta.get("citation_arxiv_id") or []), ""),
        "description": next(iter(meta.get("citation_abstract") or meta.get("description") or meta.get("og:description") or []), ""),
        "host": host,
        "path": urllib.parse.urlsplit(url).path.lower(),
        "text": " ".join(text.split())[:200_000],
        "links": links,
    }


def _page_as_work(reference: str, cited: CitedAs, page: dict, url: str) -> tuple[Resolved, str] | None:
    """The page as the cited work, with what was read off it — or ``None``.

    Found on the web, a work is checked as one found in an index is: the title must be the
    cited title, and the authorship and the date are what the PAGE says, never what the
    citation says. The authors are the page's own (its citation tags), else the cited
    authors whose names stand next to the title — the byline of a paper's first page, the
    entry in a report list; a name somewhere else on the page (a reading list, a reference
    section) is no evidence of authorship. The year is the page's own, else one printed
    beside the title. A page that names none of the cited authors is not the work; what it
    does name is then compared with the citation like any record, so a wrong year or a
    wrong co-author is reported.
    """
    wanted = clean_title(cited.title or _likely_title(reference))
    # A title copied from a broken record says its subject twice; it is that subject.
    wanted = _repeated_title(wanted) or wanted
    if not wanted:
        return None
    best, score = "", 0.0
    if page.get("pdf") and _printed_at(_norm_title(wanted), _norm_title(page["text"][:2500])):
        best, score = wanted, 100.0
    for t in page["titles"]:
        own = "" if score else _page_title_is(t, wanted)
        if own:
            best, score = own, 100.0
    what = "the work's own page"
    authors: list[str] = []
    year: int | None = None
    if score:
        byline = _near_title(page["text"][:6000] if page.get("pdf") else page["text"], wanted,
                             _BYLINE_BEFORE, _BYLINE_AFTER)
        authors = _authors_on_page(cited, page, byline)
        year = page["year"] or _year_near_title(byline, cited.year)
    if not authors:
        entry = _catalogue_entry(reference, cited, page, wanted)
        if entry is None:
            return None
        score, window = entry
        best, what = wanted, f"an entry in the report list of {page['host']}"
        authors = _cited_names_in(cited, window)
        year = _year_near_title(window, cited.year)
    read = "title, author" + ("s" if len(authors) > 1 else "") + (" and year" if year else "")
    detail = f"found by web search: {what} — {read} read off it" + ("" if year else "; it gives no year")
    resolved = Resolved(
        source="web",
        match_method=MatchMethod.DIRECT_URL,
        match_score=round(score / 100.0, 3),
        title=best,
        authors=authors,
        year=year,
        venue=page["venue"] or None,
        url=url,
        url_valid=True,
        abstract=page["description"][:4000] or None,
    )
    return resolved, detail


def _printed_at(norm_wanted: str, norm_text: str) -> tuple[int, int] | None:
    """Where the title ``norm_wanted`` is printed in ``norm_text`` (both normalised), word
    for word — or ``None``. A fixed rule, not a similarity score: the words of the title,
    in order, from a word's start to a word's end. Extracted text splits a word at a line
    break ("trans- formers") or loses a space, so the words may also run together or
    apart; nothing else may differ. Titles under 12 characters are too short to look for.
    """
    if len(norm_wanted) < 12 or not norm_text:
        return None
    i = f" {norm_text} ".find(f" {norm_wanted} ")
    if i >= 0:
        return i, i + len(norm_wanted)
    keep = [k for k, ch in enumerate(norm_text) if ch != " "]
    squeezed = "".join(norm_text[k] for k in keep)
    want = norm_wanted.replace(" ", "")
    j = squeezed.find(want)
    while j >= 0:
        start, end = keep[j], keep[j + len(want) - 1] + 1
        if (start == 0 or norm_text[start - 1] == " ") and (end == len(norm_text) or norm_text[end] == " "):
            return start, end
        j = squeezed.find(want, j + 1)
    return None


# What a page's <title> adds around the work's title: the site's name after (or before) a
# bar, a spaced dash or a middle dot, and arXiv's "[2106.01345]".
_SITE_SEP_RE = re.compile(r"\s+[|·•]\s+|\s+[-–—]\s+|\s*\|\s*")
_ARXIV_TAG_RE = re.compile(r"^\s*\[[^\]]{4,30}\]\s*")


def _page_title_is(page_title: str, wanted: str) -> str:
    """The work's title as the page prints it, when the page's title is the cited title by
    the fixed title rules (:func:`same_title`, the whole title); ``""`` when it is not.
    The page's own additions are set aside first: arXiv's bracketed id, and the site's
    name on the far side of a separator — the cited title is then what precedes or
    follows one, whole ("Attention Is All You Need | Papers With Code"), and that part
    alone is returned, so the site's name is not compared with the citation as part of
    the title. A page titled with only a part of the cited title is not the cited work's
    page."""
    t = _ARXIV_TAG_RE.sub("", page_title or "").strip()
    if same_title(t, wanted, parts=False):
        return t
    for m in _SITE_SEP_RE.finditer(t):
        for part in (t[: m.start()].strip(), t[m.end():].strip()):
            if same_title(part, wanted, parts=False):
                return part
    return ""


# Where a work's page, or its first page, names its authors and date: just before the title
# (a journal's running head, a listing's author column) or after it (the byline).
_BYLINE_BEFORE, _BYLINE_AFTER = 300, 600
# One entry of a report list: number, author, date, then the title.
_ENTRY_BEFORE, _ENTRY_AFTER = 150, 100
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")


def _near_title(text: str, wanted: str, before: int, after: int) -> str:
    """The (normalised, accent-folded) text around where ``wanted`` is printed in ``text``,
    or ``""`` when it is not printed there."""
    norm = _norm_title(text)
    hit = _printed_at(_norm_title(wanted), norm)
    if hit is None:
        return ""
    return _fold(norm[max(0, hit[0] - before) : hit[1] + after])


def _authors_on_page(cited: CitedAs, page: dict, byline: str) -> list[str]:
    """The page's authors when it states them and a cited author is among them; else the
    cited authors named beside the title (or, for an organisation, owning the site)."""
    stated = [a for a in page["authors"] if (a or "").strip()]
    if stated:
        theirs = {_surname(a) for a in stated}
        return stated if any(_surname(a) in theirs for a in cited.authors or []) else []
    host_words = set(re.split(r"[.\-]", _fold(page["host"])))
    return [
        a for a in cited.authors or []
        if (n := _surname(a)) and len(n) >= 3
        and (re.search(rf"\b{re.escape(n)}\b", byline) or re.sub(r"\W", "", _fold(a)) in host_words)
    ]


def _cited_names_in(cited: CitedAs, window: str) -> list[str]:
    return [
        a for a in cited.authors or []
        if (n := _surname(a)) and len(n) >= 3 and re.search(rf"\b{re.escape(n)}\b", window)
    ]


def _year_near_title(window: str, cited_year: int | None) -> int | None:
    """A year printed beside the title: the cited one if it is among them, else the latest
    (a page's date line, a journal's volume year) — ``None`` when none is."""
    years = [int(y) for y in _YEAR_RE.findall(window or "")]
    if not years:
        return None
    return cited_year if cited_year in years else max(years)


def _catalogue_entry(reference: str, cited: CitedAs, page: dict, wanted: str) -> tuple[float, str] | None:
    """A listing of the work on the site of the institution or publisher the citation
    names — a department's technical-report list, a publisher's catalogue — as the score of
    the title found there and the entry around it; ``None`` when there is no such entry.

    Three things must hold: the page is on that institution's site (its host carries a
    distinctive word of the citation's publication details: "University of Chicago" ->
    ``stat.uchicago.edu``); the cited title is printed on it; and a cited author's surname
    stands right beside it, in the same entry. The host is the guard: a citing paper's
    reference list carries the same title and author, but not on the cited institution's
    own site.
    """
    if page.get("pdf") or not _hosted_by_cited(page["host"], reference, cited):
        return None
    text = _norm_title(page["text"])
    hit = _printed_at(_norm_title(wanted), text)
    if hit is None:
        return None
    window = _fold(text[max(0, hit[0] - _ENTRY_BEFORE) : hit[1] + _ENTRY_AFTER])
    if not _cited_names_in(cited, window):
        return None
    return 100.0, window


def _sibling_pages(url: str, links: list[str]) -> list[str]:
    """The links among ``links`` to other pages of the same list as ``url``.

    Another page of a list is on the same site, in the same directory, under the same name
    but for its numbering ("technical-reports", "technical-reports-2", "technical-report-4"),
    or is the same address with another page number ("?page=2").
    """
    here = urllib.parse.urlsplit(url)
    host = here.netloc.lower().removeprefix("www.")
    parent, stem = _path_stem(here.path)
    out: list[str] = []
    for link in links:
        there = urllib.parse.urlsplit(link)
        if there.scheme not in ("http", "https") or there.netloc.lower().removeprefix("www.") != host:
            continue
        if there.path.rstrip("/") == here.path.rstrip("/"):
            if there.query != here.query and _PAGE_PARAM_RE.search(there.query):
                out.append(link)
            continue
        if stem and _path_stem(there.path) == (parent, stem):
            out.append(link)
    return list(dict.fromkeys(out))


def _address(url: str) -> str:
    """A URL compared loosely: scheme, ``www.``, a trailing slash and the fragment dropped."""
    u = re.sub(r"^https?://(?:www\.)?", "", (url or "").strip().lower())
    return u.split("#", 1)[0].rstrip("/")


def _path_stem(path: str) -> tuple[str, str]:
    """``(directory, name without numbering)`` of a URL path: "/lib/technical-reports-2/"
    -> ("/lib", "technicalreport"). The name is empty when nothing but numbering is left."""
    parts = (path or "/").rstrip("/").rsplit("/", 1)
    parent, last = (parts[0], parts[1]) if len(parts) == 2 else ("", parts[0])
    last = re.sub(r"\.\w{2,5}$", "", last.lower())
    stem = re.sub(r"[\W\d_]+", "", last)
    stem = stem[:-1] if stem.endswith("s") else stem
    return parent, stem if len(stem) >= 4 else ""


def _publication_words(reference: str, cited: CitedAs) -> set[str]:
    """Distinctive words of the citation's publication details (what follows the title):
    "Technical Report 348, Department of Statistics, University of Chicago" -> {"chicago"}."""
    raw = cited.raw or reference or ""  # as printed: the parsed form drops the publication details
    title = cited.title or ""
    tail = raw[raw.lower().find(title.lower()) + len(title):] if title and title.lower() in raw.lower() else raw
    tail += " " + (cited.venue or "")
    words = {_fold(w) for w in re.findall(r"[A-Z][A-Za-z]{2,}", tail)}
    return {w for w in words if w not in _GENERIC_PUBLICATION_WORDS}


_GENERIC_PUBLICATION_WORDS = frozenset(
    "technical report reports department dept university univ statistics statistical institute "
    "school college faculty laboratory lab press proceedings journal conference workshop symposium "
    "volume vol pages series working paper papers thesis dissertation phd master arxiv preprint inc "
    "ltd eds editor editors edition international annual national transactions letters review "
    "science sciences computer engineering research center centre and the for".split()
)


def _hosted_by_cited(host: str, reference: str, cited: CitedAs) -> bool:
    host = _fold(host or "")
    return any(w in host for w in _publication_words(reference, cited))


def _on_cited_hosts(urls: list[str], reference: str, cited: CitedAs) -> list[str]:
    """The URLs among ``urls`` that are on a site the citation names."""
    words = _publication_words(reference, cited)
    if not words:
        return []
    return [u for u in urls if any(w in _fold(urllib.parse.urlsplit(u).netloc) for w in words)]


def _surname(author: str) -> str:
    """'Bengio, Yoshua' / 'Yoshua Bengio' / 'Colby KM' -> the surname; 'OpenAI' -> itself."""
    a = (author or "").strip()
    if "," in a:
        a = a.split(",", 1)[0]
    words = [w for w in re.findall(r"[^\W\d_][^\W\d_'’-]*", a) if w.lower() not in {"and", "et", "al", "others"}]
    names = [w for w in words if not (w.isupper() and len(w) <= 3)] or words  # "KM" is initials; "IBM" alone is a name
    return _fold(names[-1]) if names else ""


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()

