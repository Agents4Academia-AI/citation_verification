"""
correctness — STEP 1 (Reality & Accuracy).

:func:`fill_correctness` resolves a citation's reference against the grounding
layer and fills the *correctness* axes of a :class:`CitationRecord`:

    record.exists           : yes | no | unresolved
    record.resolved         : the canonical match (or None)
    record.metadata_issues  : [] of human-readable mismatches (authors/title/year/venue/url)
    record.evidence         : the retrieved metadata record backing the verdict

It satisfies :class:`citation_verifier.interfaces.StageFn` and follows two rules
from docs/decisions-phy.md:

  - **Abstain beats guessing.** If the resolver returns nothing, ``exists`` is
    ``unresolved`` (a red flag for the LLM to escalate via gated web search),
    NOT ``no``. Only a *strong* contradiction would justify ``no`` — and a
    bare absence is not strong, so this stage never sets ``no`` on its own. A
    fabrication verdict (``no``) is left to a downstream judge with web evidence.
  - **Degrade, never crash.** Any resolver/network error sets ``record.error``
    and leaves the axes at their ``unresolved`` default; the run continues.

This stage mutates ONLY the correctness fields (+ ``error``). LLM/network access
is entirely inside the injected ``resolver`` and is lazy + fail-soft there.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from types import SimpleNamespace
from typing import Any

from .. import venues
from ..bibnotes import author_note
from ..grounding.names import is_initials, same_person
from ..grounding.title_match import (
    carries_title,
    content_tokens,
    norm_title,
    printed_reference_carries,
    same_title,
    same_title_as_parsed,
    title_without_byline,
)
from ..interfaces import Resolver
from ..schema import CitationRecord, CitedAs, Evidence, Exists, MatchMethod, Resolved


def fill_correctness(record: CitationRecord, *, resolver: Resolver, web: Any = None) -> CitationRecord:
    """Fill ``exists`` / ``resolved`` / ``metadata_issues`` / ``evidence``.

    Defects of the citation itself — an author listed twice, no year, a title that
    repeats itself — are reported whatever the lookup found: they need no record to be
    seen, and a citation too broken to resolve is where they matter most.

    Args:
        record: a record stub (key + ``claim`` + ``cited_as`` populated).
        resolver: any object satisfying the :class:`Resolver` Protocol
            (typically :class:`MultiSourceResolver`).
        web: an optional :class:`~citation_verifier.grounding.web_lookup.WebLocator`, the
            last resort for a reference no index placed (and for one whose only candidate
            was rejected as a different work).

    Returns:
        The same record, mutated in place (and also returned for chaining).
        On resolver failure the record is returned with ``error`` set and
        ``exists`` left at ``unresolved``.
    """
    _resolve_and_compare(record, resolver, web)
    canonical = list(record.resolved.authors) if record.resolved else None
    defects = [
        d for d in _citation_defects(record.cited_as, canonical) if d not in record.metadata_issues
    ]
    if defects:
        record.metadata_issues = list(record.metadata_issues) + defects
    return record


def _resolve_and_compare(record: CitationRecord, resolver: Resolver, web: Any = None) -> CitationRecord:
    """:func:`fill_correctness` without the citation's own defects."""
    reference = _reference_string(record)
    if not reference.strip():
        record.exists = Exists.UNRESOLVED
        record.metadata_issues = ["no reference string available to resolve"]
        return record

    try:
        resolved = resolver.resolve(record.cite_key, reference)
    except Exception as exc:  # noqa: BLE001 — degrade-not-crash
        record.error = f"correctness: resolver failed: {exc!r}"
        record.exists = Exists.UNRESOLVED
        return record

    via_web = None
    url_note = ""
    if resolved is None or resolved.match_method is MatchMethod.NONE:
        # No structured match — but the work may be where the citation says it is: a
        # repository, a model card, a blog post, or a paper behind an identifier the URL
        # carries. The cited URL is read before the web is searched.
        via_url = _cited_url_lookup(record, resolver, reference)
        blocked = via_url is not None and via_url.status == "blocked"
        if via_url is not None and via_url.resolved is not None:
            via_web = via_url
        else:
            # A blocked address (401/403/429 — GitHub's hourly limit without a token) says
            # nothing about the work; the web search still runs.
            url_note = via_url.detail if via_url is not None else ""
            via_web = _web_lookup(web, reference, record)
        if via_web is None or via_web.resolved is None:
            # Absence is a red flag, not proof of fabrication: abstain.
            record.exists = Exists.UNRESOLVED
            record.resolved = resolved
            if blocked:
                record.resolved = None
                record.metadata_issues = [url_note]  # "url access blocked: …" — the lookup is incomplete
                url_note = ""
            else:
                record.metadata_issues = [_unresolved_note(resolver) + _web_note(via_web, resolver)]
            record.metadata_issues += _with_url_note(
                _arxiv_id_issues(record.cited_as, None, resolver, reference), url_note
            ) + _doi_issues(record.cited_as, None, resolver)
            return record
        resolved = via_web.resolved

    issues = _diff_metadata(record, resolved)

    # A FUZZY_TITLE match contradicted on BOTH author and year is most likely the
    # wrong paper (a generic/partial-title collision, e.g. "…A systematic review"
    # colliding with a paper titled "Systematic Review"). Abstain to `unresolved`
    # rather than claim a false `yes`, and drop the candidate so its abstract can't
    # feed the relevance judge. Identifier (DOI/arXiv) matches are NOT downgraded —
    # the id is authoritative and already title-gated by the resolver.
    # ``match_method`` is stored as its string value (use_enum_values), so compare
    # with ``==`` (str-enum equality), not ``is``.
    if resolved.match_method == MatchMethod.FUZZY_TITLE:
        reject = _reject_bad_fuzzy_match(record.cited_as, resolved)
        if reject:
            # The scholarly candidate was wrong, but the work may be where the citation
            # says it is (LangChain's GitHub repository) — read the cited URL, then search
            # the web, unless the candidate came from one of them already.
            if via_web is None:
                for look in (lambda: _cited_url_lookup(record, resolver, reference),
                             lambda: _web_lookup(web, reference, record)):
                    via_web = look()
                    if via_web is not None and via_web.status == "blocked":
                        url_note, via_web = via_web.detail, None
                        continue
                    alt = via_web.resolved if via_web is not None else None
                    if alt is not None and not (
                        alt.match_method == MatchMethod.FUZZY_TITLE and _reject_bad_fuzzy_match(record.cited_as, alt)
                    ):
                        resolved, reject = alt, None
                        issues = _diff_metadata(record, resolved)
                        break
                    if via_web is not None and via_web.origin == "url" and via_web.resolved is None:
                        url_note = via_web.detail  # what the URL shows instead
            if reject:
                record.exists = Exists.UNRESOLVED
                record.resolved = None
                record.metadata_issues = [
                    f"abstained from a weak fuzzy-title match — {reject}" + _web_note(via_web, None)
                ] + _with_url_note(_arxiv_id_issues(record.cited_as, None, resolver, reference), url_note) + (
                    _doi_issues(record.cited_as, None, resolver)
                )
                return record

    # A record with the cited title whose authors share no name with the citation is kept
    # as "a real paper credited to the wrong people" — but it is as likely a namesake whose
    # namesake was simply not among the records the indexes returned (a book's title found
    # as another group's paper, while the index holding the book was down). The cited URL,
    # then the web, get a second look; a record found there that the cited authors did
    # write replaces this one.
    if via_web is None and _authors_disjoint(record.cited_as, resolved):
        for look in (lambda: _cited_url_lookup(record, resolver, reference),
                     lambda: _web_lookup(web, reference, record)):
            second = look()
            alt = second.resolved if second is not None else None
            if alt is not None and _authors_agree(record.cited_as, alt) and not (
                alt.match_method == MatchMethod.FUZZY_TITLE and _reject_bad_fuzzy_match(record.cited_as, alt)
            ):
                resolved, via_web = alt, second
                issues = _diff_metadata(record, resolved)
                break

    record.resolved = resolved
    record.exists = Exists.YES
    issues, version_notes = _against_other_versions(record.cited_as, resolved, issues, resolver)
    issues += _page_only_issues(record.cited_as, resolved)
    record.metadata_issues = (
        issues
        + _arxiv_id_issues(record.cited_as, resolved, resolver, reference)
        + _doi_issues(record.cited_as, resolved, resolver)
        + _printed_url_issues(record.cited_as, resolved, via_web)
    )
    found = [_metadata_evidence(resolved), *version_notes]
    published = _published_version(record.cited_as.venue or "", resolved.venue or "")
    if published:
        found.append(Evidence(
            kind="metadata", source=str(resolved.source or "index"),
            quote=(f"cited as the preprint; the record gives where the work was published: "
                   f"{_short(published)}. Citing either version is right."),
        ))
    if via_web is not None and via_web.resolved is resolved and via_web.origin == "url":
        found.append(Evidence(kind="url", source="cited URL", quote=via_web.detail,
                              url=resolved.url or (via_web.urls[0] if via_web.urls else None)))
    elif via_web is not None and via_web.resolved is resolved:
        found.append(
            Evidence(
                kind="web",
                source="web search",
                quote=(
                    "found by web search; the record was then fetched from its index"
                    if via_web.status == "record"
                    else (via_web.detail if (via_web.detail or "").startswith("found by web search")
                          else "found by web search: the work's own page")
                ),
                url=resolved.url or (via_web.urls[0] if via_web.urls else None),
            )
        )
    record.evidence = _dedupe_evidence(record.evidence + found)
    return record


def _authors_disjoint(cited: CitedAs, resolved: Resolved) -> bool:
    """The record's first author is not the cited one and no cited author is on its list."""
    names = _clean_cited_authors(cited.authors or [])
    authors = [a for a in (resolved.authors or []) if (a or "").strip()]
    if not names or not authors:
        return False
    if _first_author_agrees(cited, authors[0]):
        return False
    return not any(_on_author_list(n, authors) for n in names)


def _authors_agree(cited: CitedAs, resolved: Resolved) -> bool:
    """The record's first author is the cited one — for a web page too: its authors are
    what the page states, not a copy of the citation."""
    authors = [a for a in (resolved.authors or []) if (a or "").strip()]
    return bool(authors) and _first_author_agrees(cited, authors[0])


def _web_lookup(web: Any, reference: str, record: CitationRecord) -> Any:
    """The web locator's outcome for this reference, or ``None`` when there is none."""
    if web is None:
        return None
    try:
        return web.locate(reference, record.cited_as)
    except Exception:  # noqa: BLE001 — degrade-not-crash
        return None


def _web_note(outcome: Any, resolver: Resolver | None) -> str:
    """What the web search added to a not-found note ("" when it did not run)."""
    if outcome is None:
        return ""
    if outcome.status == "none":
        failed_fn = getattr(resolver, "failed_sources", None)
        complete = not (callable(failed_fn) and list(failed_fn()))
        return (
            "; not found on the web either — likely fabricated, check by hand"
            if complete
            else "; not found on the web either"
        )
    if outcome.status in ("failed", "skipped"):
        return f"; web search not done — {outcome.detail}" if outcome.detail else ""
    return ""


def _this_year() -> int:
    import datetime  # noqa: PLC0415 — only here

    return datetime.date.today().year


def _record_lists(authors: list[str] | None) -> str:
    """``"; the record lists A, B and C"`` — the people a citation that names nobody should
    name, from the record found (by its identifier or title); ``""`` when it names nobody
    either."""
    names = [a for a in authors or [] if (a or "").strip()]
    if not names:
        return ""
    shown = names[:6]
    listed = ", ".join(shown[:-1]) + f" and {shown[-1]}" if len(shown) > 1 else shown[0]
    more = f" (and {len(names) - len(shown)} more)" if len(names) > len(shown) else ""
    return f"; the record lists {listed}{more}"


def _citation_defects(cited: CitedAs, canonical: list[str] | None = None) -> list[str]:
    """What is wrong with a citation on its face.

    Generated bibliographies carry these: one batch of ten machine-written papers listed
    "Ian Goodfellow, Yoshua Bengio, Aaron Courville, and Yoshua Bengio" in four of them,
    and cited a report by authors alone, with no year and a title that says its own
    second half twice.

    Two people can share a name: one paper is by two "Chen, D."s (Dong and Dongdong),
    another by two Kun Xus listed side by side. So a repeated name counts only when it
    is written in full, the two are not neighbours, and the record (``canonical``) does
    not repeat it too.
    """
    out: list[str] = []
    seen: dict[str, int] = {}
    canon = Counter(_letters(a) for a in (canonical or []))
    for pos, name in enumerate(_clean_cited_authors(cited.authors)):
        given = name.split(",")[1] if "," in name else " ".join(name.split()[:-1])
        if len(re.sub(r"[^A-Za-z]", "", given)) < 2 or re.fullmatch(r"(?:\s*[A-Z]\.?)+\s*", given):
            continue  # initials only: "Chen, D." twice may be Dong and Dongdong
        key = _letters(name)
        if key in seen and pos - seen[key] > 1 and canon[key] < 2:
            out.append(f"author listed twice: '{name}'")
        seen.setdefault(key, pos)
    raw = (cited.raw or "").strip()
    note = author_note(raw) or next((n for n in cited.authors or [] if author_note(n)), "")
    if note:
        out.append(f"the citation names no authors: it prints '{_short(note, 60)}' in their place"
                   f"{_record_lists(canonical)}")
    # A reference cut off mid-phrase ("… In Proceedings of the 62nd Annual Meeting of")
    # lost its year to extraction, not to its author.
    truncated = bool(re.search(r"(?i)\b(?:of|the|and|in|for|on|at|to|by|with)$|,$", raw))
    if (
        (cited.title or cited.authors) and not cited.year and not truncated
        and not re.search(r"(?<!\d)(?:1[89]|20)\d{2}(?!\d)", raw)
    ):
        out.append("the citation gives no year")
    words = _norm(cited.title or "").split()
    for n in range(min(12, len(words) // 2), 4, -1):  # a run of 5+ words said twice
        grams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
        repeated = next((g for i, g in enumerate(grams) if g in grams[i + n :]), None)
        if repeated:
            out.append(f"the title repeats itself ('{_short(repeated, 50)}')")
            break
    return out


_MONTHS = frozenset(
    "january february march april may june july august september october november december".split()
)


def _is_nontitle(title: str | None) -> bool:
    """True when a 'title' is really a date / number stub ('October 2022', '2022')."""
    toks = _norm(title or "").split()
    return not toks or all(
        t in _MONTHS or re.fullmatch(r"(?:19|20)?\d{1,4}", t) for t in toks
    )


def _same_title(a: str | None, b: str | None) -> bool:
    """True when two titles are one title (:func:`grounding.title_match.same_title`):
    the same words, or one the other without a subtitle that a separator sets apart.
    A title that merely ends or begins with the other is a different title."""
    return same_title(a, b)


def _first_author_agrees(cited: CitedAs, canonical_first: str) -> bool:
    """Is the canonical first author the one the citation names first?

    Besides the name-to-name comparison this accepts a hyphenated surname written with a
    space and, as a last resort, the canonical surname appearing in the reference AS
    PRINTED: the parsed author list is the least reliable field a PDF yields, and a
    mis-split name must not turn a correct match into a rejection. An organisation is NOT
    waved through here as it is for the mismatch warning — "OpenAI" matched to a paper by
    an unrelated individual is exactly the wrong-paper case this guards.
    """
    names = [a for a in cited.authors or [] if not author_note(a)]
    first = names[0] if names else ""
    if not first:
        return True  # the citation names nobody to disagree with
    if not (canonical_first or "").strip():
        return False  # a record with a blank author corroborates nothing
    if _same_author(first, canonical_first):
        return True
    if _same_author(first.replace("-", " "), canonical_first.replace("-", " ")):
        return True
    return _named_in_author_segment(canonical_first, cited)


def _named_in_author_segment(canonical: str, cited: CitedAs) -> bool:
    """Is ``canonical`` the FIRST name the reference prints before its title?

    The fallback for a parsed author list that came out wrong. It used to accept the
    canonical surname anywhere in the printed reference, and a common surname is almost
    always somewhere: a record by "Qian Zhang" was taken for a citation of "Hantao Zhang,
    Yuhan Zhang, … Qing Zhang". Now the printed author part (before the title) is cut into
    names again — "Surname, Initials" kept together — and its first name must be the
    canonical person by the fixed name rules.
    """
    raw = cited.raw or ""
    title = (cited.title or "").strip()
    cut = raw.lower().find(title[:30].lower()) if title else -1
    head = raw[:cut] if cut > 0 else raw[:200]
    first = _first_printed_name(head)
    return bool(first) and same_person(first, canonical)


def _first_printed_name(head: str) -> str:
    """The first person named in the author part of a printed reference."""
    parts = [p.strip(" .") for p in re.split(r"\s*(?:;|,|\band\b|&)\s*", head) if p.strip(" .")]
    if not parts:
        return ""
    # "Vaswani, A., Shazeer, N.": a surname followed by its initials is one name.
    if len(parts) > 1 and all(is_initials(t) for t in parts[1].split()):
        return f"{parts[0]}, {parts[1]}"
    return parts[0]


def _reject_bad_fuzzy_match(cited: CitedAs, candidate: Resolved) -> str | None:
    """Reason to REJECT a FUZZY_TITLE candidate as the wrong work, or ``None`` to accept.

    A wrong ``exists=yes`` is worse than ``unresolved``: it sends the relevance judge
    to the wrong paper. This is the single, high-precision veto over fuzzy (non-id)
    candidates — id/exact matches are authoritative and never reach here. Abstain
    beats guessing, so any of these "looks similar but is a different work" signals
    drops the match to ``unresolved``.
    """
    ctitle = candidate.title or ""
    # 1) The candidate "title" is a bare date / number ("October 2022") — not a title.
    if _is_nontitle(ctitle):
        return f"closest candidate is not a real title ('{_short(ctitle)}')"
    # 2) No author corroboration at all on a fuzzy match — the minimum bar isn't met.
    #    Blank entries are not authors: an index returned ["", "A Isakov", ""] for a
    #    report that shared three title words with the citation, the blank first author
    #    "agreed" with anyone, and the wrong work was accepted.
    authors = [a for a in (candidate.authors or []) if (a or "").strip()]
    if not authors:
        return f"closest candidate has no authors to corroborate ('{_short(ctitle)}')"
    # The people agree when the record's first author is the cited one, or when every
    # cited person is on the record (the same people in another order — a finding about
    # the citation's order, reported downstream, not a different work).
    names = [n for n in _clean_cited_authors(cited.authors or []) if not _is_org_author(n)]
    author_ok = bool(cited.authors) and (
        _first_author_agrees(cited, authors[0])
        or (len(names) >= 2 and all(_on_author_list(n, authors) for n in names))
    )
    year_gap = abs(cited.year - candidate.year) if (cited.year and candidate.year) else 0  # identifies; not reported

    # 2b) A citation that names nobody has only its title to identify the work by: the
    #     record must have the cited title itself, in a year that does not contradict it.
    #     A similar title in a near year identified an invented "Neural scaling laws for
    #     language model agents" (2023) as Kaplan et al.'s "Scaling laws for neural
    #     language models".
    searched = _as_searched(cited)
    if not _clean_cited_authors(cited.authors or []):
        if not _whole_title_agrees(searched, ctitle):
            return f"the citation names no authors and the closest candidate's title is another ('{_short(ctitle)}')"
        if year_gap > 2:
            return (f"the citation names no authors and the closest candidate with its title is "
                    f"from {candidate.year}, not {cited.year} ('{_short(ctitle)}')")

    # 3) A WRONG first author is the strongest single "different work" signal for a
    #    title-only match. Pair it with any corroborating signal and reject — a
    #    confident wrong match (which then mis-feeds the relevance judge) is worse
    #    than abstaining.
    #    A URL in the citation is no such signal: the cited URL is read for what it
    #    shows, and a record with the cited title stays the cited work whatever the
    #    citation links to ("Sparse autoencoders can interpret randomly initialized
    #    transformers" under invented authors, with the arXiv link, is that paper).
    if cited.authors and not author_ok:
        # (b) a SHORT cited title (≤2 distinctive tokens — "OpenAI o3-mini", "Genie 2")
        #     matches longer unrelated titles as a coincidental substring (o3-mini was
        #     matched to a pneumonia paper that merely mentions it), and a generic one
        #     has namesakes: a book's "Deep learning, volume 1" is two words once its
        #     volume is dropped, and four "Deep Learning" papers by other authors exist.
        from ..grounding import clean_title  # noqa: PLC0415 — keeps the stage's import light

        if len(_content_tokens(clean_title(cited.title))) <= 2:
            return f"different author on a short cited title (coincidental match) ('{_short(ctitle)}')"
        # (c) only the WHOLE cited title, by the fixed title rules, is the cited work
        #     under other people: a real, specific title credited to invented people in
        #     an invented year ("Kingma, Ba. DeepFM: …, 2015" for Guo et al. 2017) is that
        #     work, and its people are the finding — an author mismatch; the year is not
        #     compared. A record with only a part of the cited title ("Fifteen years
        #     later" for "A tutorial on particle filtering and smoothing: Fifteen years
        #     later"), or with a title that is merely close ("Deep Learning for Image
        #     Recognition" for "Deep Residual Learning for Image Recognition"), by other
        #     people is another work.
        if not _whole_title_agrees(searched, ctitle):
            return f"different first author and not the cited title ('{_short(ctitle)}')"

    # 4) Whoever the people are, the record's title must be the cited title by the fixed
    #    title rules — never one merely similar to it.
    if not _title_agrees(searched, ctitle):
        return f"closest candidate's title is another ('{_short(ctitle)}')"
    return None


# Tiny stopword set for title-coverage (the function words a generic match shares).
_TITLE_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "by", "as"}


def _content_tokens(title: str | None) -> set[str]:
    """Distinctive content tokens of a title (lowercased, >3 chars, stopwords out)."""
    return {t for t in _norm(title or "").split() if len(t) > 3 and t not in _TITLE_STOP}


# Human-readable names for the grounding sources, for the unresolved note.
_SOURCE_NAMES = {
    "crossref": "Crossref",
    "arxiv": "arXiv",
    "dblp": "DBLP",
    "s2": "Semantic Scholar",
    "openalex": "OpenAlex",
}


def _unresolved_note(resolver: Resolver) -> str:
    """Explain an unresolved citation: which sources were searched without a match.

    Says so when the search was INCOMPLETE. "Searched five sources, found nothing" is the
    strongest hint a reference was invented; the same wording over a run in which two of
    the five were rate-limiting is a hint the run cannot back, and it read identically.
    """
    # The sources actually asked — not the configured list: a source the routing skipped,
    # or one switched off for want of a key, was reported as searched.
    searched_fn = getattr(resolver, "searched_sources", None)
    searched = list(searched_fn()) if callable(searched_fn) else []
    if searched:
        where = ", ".join(searched)
    else:
        sources = getattr(resolver, "sources", ()) or ()
        where = ", ".join(_SOURCE_NAMES.get(str(s), str(s)) for s in sources)
    failed_fn = getattr(resolver, "failed_sources", None)
    failed = list(failed_fn()) if callable(failed_fn) else []
    if failed:
        return (
            f"lookup incomplete — {', '.join(failed)} did not respond (rate limit / "
            f"network), so this reference was NOT fully searched; re-run before reading "
            f"anything into it"
        )
    covered_fn = getattr(resolver, "covered_sources", None)
    covered = list(covered_fn()) if callable(covered_fn) else []
    if covered:
        # Said, not hidden: the search counts as complete because the sources that did
        # answer hold what the silent one holds (the resolver's covered_sources rule).
        where = (f"{where} ({', '.join(covered)} did not respond; Crossref and OpenAlex, "
                 f"which hold its records, did)") if where else where
    return (
        f"could not retrieve a confident match — searched {where}"
        if where
        else "could not retrieve a confident match in structured sources"
    )


def _cited_url_lookup(record: CitationRecord, resolver: Any, reference: str) -> Any:
    """What the URL the citation prints shows — a :class:`web_lookup.WebLookup` — or
    ``None`` when it prints none or the address is unreachable; ``dead`` when it no longer
    exists (404/410), with a note saying so.

    An address that answers is read, never taken on trust (:func:`web_lookup.read_cited_url`):
    the work is the index record behind an identifier in it, or the page when the page
    shows the cited title, and its authors and year are what the record or the page
    states. A live address that shows something else is ``other``, with what it shows. A
    BLOCKED (gated / bot-blocked) address is ``blocked``, with an actionable reason — a
    later run with GITHUB_TOKEN / S2_API_KEY / a search key can recover it. Network is
    lazy and fail-soft.
    """
    raw = (record.cited_as.url or "").strip()
    if not raw:
        return None
    from ..grounding import url_validate, web_lookup  # lazy: network helpers, keep import light

    chk = url_validate.validate_citation_url(raw, github_token=os.environ.get("GITHUB_TOKEN"))
    if chk is None:
        return None
    if chk.status == "blocked":
        return web_lookup.WebLookup(
            "blocked",
            urls=[chk.url],
            detail=(
                f"url access blocked: HTTP {chk.http} from direct fetch ({chk.url}); no configured "
                "API/search fallback validated — set GITHUB_TOKEN / S2_API_KEY or a search key and re-run"
            ),
            origin="url",
        )
    if chk.status == "dead":
        return web_lookup.WebLookup(
            "dead", urls=[chk.url], origin="url",
            detail=f"the cited URL does not resolve: {chk.url}" + (f" (HTTP {chk.http})" if chk.http else ""),
        )
    if chk.status != "live":
        return None  # a network error -> let the normal abstain proceed
    match = getattr(resolver, "_match", None)
    return web_lookup.read_cited_url(reference, record.cited_as, chk.url, match if callable(match) else None)


def _doi_issues(cited: CitedAs, resolved: Resolved | None, resolver: Any) -> list[str]:
    """What is wrong with the DOI the citation prints, when it is not the record's.

    A DOI names one work. One that is not the record's is looked up: registered as
    another version of the cited work (the journal article of a conference paper) it is
    no finding; registered as another work, or not registered at all, it is. An arXiv DOI
    is the arXiv id, checked as one; a registry that does not answer is no finding.
    """
    doi = (cited.doi or "").strip().lower()
    if not doi or doi.startswith("10.48550/"):
        return []
    if resolved is not None and (resolved.doi or "").lower() == doi:
        return []
    lookup = getattr(resolver, "doi_record", None)
    if not callable(lookup):
        return []
    try:
        status, record = lookup(doi)
    except Exception:  # noqa: BLE001 — fail soft
        return []
    if status == "missing":
        return [f"DOI {doi} is not registered: doi.org does not know it"]
    if status != "found" or not record:
        return []
    titles = [t for t in (cited.title, resolved.title if resolved else None) if t]
    if not titles or any(_same_title(record.get("title"), t) for t in titles) or printed_reference_carries(
        record.get("title"), cited.raw, cited.title
    ):
        return []
    who = next((a for a in record.get("authors") or [] if a), "") or "unknown authors"
    return [f"DOI {doi} names another work: '{_short(record.get('title') or '')}' ({who}, {record.get('year') or 'n.d.'})"]


def _printed_url_issues(cited: CitedAs, resolved: Resolved, via_web: Any) -> list[str]:
    """A URL the citation prints that is dead, when the work was found elsewhere.

    The record's own link is checked as the record's (:func:`_diff_metadata`); a DOI or
    arXiv address is checked as that identifier; a URL the work was found through
    answered. Any other — a repository, a project page, an OpenReview forum — is fetched
    once: one that no longer exists (404/410, or a host that does not answer) is reported.
    A blocked or rate-limited address is not: it may well exist.
    """
    raw = (cited.url or "").strip()
    if not raw or (via_web is not None and getattr(via_web, "origin", "") == "url"):
        return []
    low = raw.lower()
    if _printed_url(cited, resolved.url) and (resolved.url or "").lower().rstrip("/") == low.rstrip("/"):
        return []
    if re.search(r"(?i)\bdoi\.org/|\barxiv\.org/(?:abs|pdf)/", low):
        return []
    from ..grounding import url_validate  # lazy: network helper, keep import light

    try:
        chk = url_validate.validate_citation_url(raw, github_token=os.environ.get("GITHUB_TOKEN"))
    except Exception:  # noqa: BLE001 — fail soft
        return []
    if chk is None or chk.status != "dead":
        return []
    return [f"the cited URL does not resolve: {chk.url}" + (f" (HTTP {chk.http})" if chk.http else "")]


def _page_only_issues(cited: CitedAs, resolved: Resolved) -> list[str]:
    """What a citation found only as a web page leaves unchecked.

    A page that shows the cited title is the work, but it vouches for nothing else: a
    repository page names no authors and no year, so invented authors and an invented
    year on a real repository's citation went through clean. The citation's authors and
    year that the page does not state are reported as unchecked.
    """
    if resolved.match_method != MatchMethod.DIRECT_URL or resolved.source != "url":
        return []
    unchecked = []
    if _clean_cited_authors(cited.authors or []) and not [a for a in resolved.authors or [] if (a or "").strip()]:
        unchecked.append("authors")
    if cited.year and not resolved.year:
        unchecked.append("year")
    if not unchecked:
        return []
    what = " and ".join(unchecked)
    return [f"the cited {what} could not be checked: the work was found only as the cited page, which states none"]


def _with_url_note(arxiv_issues: list[str], url_note: str) -> list[str]:
    """The arXiv-id findings, then what the cited URL showed — unless an arXiv finding
    already says it (the URL is that id's abstract page)."""
    return arxiv_issues + ([url_note] if url_note and not arxiv_issues else [])


# ───────────────────────────────────────────────────────────────
# Metadata comparison
# ───────────────────────────────────────────────────────────────
def _arxiv_id_issues(cited: CitedAs, resolved: Resolved | None, resolver: Any, reference: str) -> list[str]:
    """What is wrong with the arXiv id the citation prints.

    The resolver accepts an id only when its record has the cited title, and otherwise
    goes on to find the work by its title — so an id that names another paper used to
    pass unremarked: the work was found, the id that points elsewhere was never shown.
    And an old-style number printed without its archive ("arXiv:0507025") names one
    paper per archive; it is reported with the archive of the cited work, or — when no
    paper with that number is the cited one — with the closest of them.

    The cited work is the record with the cited title (the resolved title too, or — when
    no title was parsed — the reference as printed). A record by the cited first author
    under another title is the cited work when the reference resolved by its title (a
    retitled preprint); when it did not, the id is reported as that author's paper under
    another title, since the record cannot tell a retitling from a wrong id.

    Needs the resolver's :meth:`arxiv_records`; ``[]`` when it has none, when the
    citation prints no id, or when the lookup did not answer.
    """
    lookup = getattr(resolver, "arxiv_records", None)
    if not callable(lookup):
        return []
    try:
        cited_id, records = lookup(reference)
    except Exception:  # noqa: BLE001 — fail soft: no record, no finding
        return []
    if not cited_id:
        return []
    bare = "/" not in cited_id and "." not in cited_id
    if not records:
        # Nothing came back for the id: arXiv was not reached, or it has no such paper.
        # Its own page tells the two apart; an id that names no paper is reported.
        exists = getattr(resolver, "arxiv_id_exists", None)
        if bare or not callable(exists):
            return []
        try:
            found = exists(cited_id)
        except Exception:  # noqa: BLE001 — fail soft
            found = None
        return [f"arXiv id {cited_id} does not exist: arXiv has no paper with that id"] if found is False else []
    raw = _norm(cited.raw or "")
    prefix = f"arXiv id {cited_id} lacks its archive prefix"

    def has_cited_title(c: Any) -> bool:
        titles = [t for t in (cited.title, resolved.title if resolved else None) if t]
        if titles:
            return any(_same_title(c.title, t) for t in titles) or printed_reference_carries(
                c.title, cited.raw, cited.title
            )
        # No title was parsed (an author field the parser could not read, say): the
        # reference as printed must carry the record's whole title, word for word.
        return not (c.title or "").strip() or not raw or carries_title(cited.raw, c.title)

    def has_cited_first_author(c: Any) -> bool:
        # The same person by the fixed name rules — not merely the same surname: "Wei Wang"
        # and "Xiaolong Wang" are two people, and an id naming the second's paper is wrong.
        # A first author with the cited surname under another given name is the cited one
        # only when a second cited person is on the record too (the same group's paper).
        if not (cited.authors and c.authors):
            return False
        if _first_author_agrees(cited, c.authors[0]):
            return True
        names = _clean_cited_authors(cited.authors)
        return (
            bool(names) and _name_key(names[0])[0] == _name_key(c.authors[0])[0]
            and any(_on_author_list(n, c.authors[1:]) for n in names[1:])
        )

    own = next((c for c in records if has_cited_title(c)), None)
    if own is not None:
        return [f"{prefix}: arXiv:{_ARXIV_VERSION_RE.sub('', own.arxiv_id)}"] if bare else []

    kin = next((c for c in records if has_cited_first_author(c)), None)
    own_id = _ARXIV_VERSION_RE.sub("", (resolved.arxiv_id if resolved else "") or "").lower()
    if kin is not None and own_id and own_id == _ARXIV_VERSION_RE.sub("", kin.arxiv_id).lower():
        # The work found by its title IS this arXiv paper, which was titled otherwise there.
        return [f"{prefix}: arXiv:{_ARXIV_VERSION_RE.sub('', kin.arxiv_id)}"] if bare else []
    if kin is not None and _an_earlier_version_has_the_title(resolver, kin.arxiv_id, has_cited_title):
        # Retitled after the citation copied it: an earlier version had the cited title.
        return [f"{prefix}: arXiv:{_ARXIV_VERSION_RE.sub('', kin.arxiv_id)}"] if bare else []
    if kin is not None:
        # Retitled, or another paper by the same author: the record cannot tell which.
        lead = f"{prefix}; arXiv:{_ARXIV_VERSION_RE.sub('', kin.arxiv_id)} is" if bare else f"arXiv id {cited_id} is"
        return [f"{lead} a paper by the cited first author under another title: {_arxiv_work(kin)}"]

    # Which record to name: the one sharing the most content words with the cited title
    # (a count, used for the message only — the finding is the same whichever is named).
    target = content_tokens(cited.title or (resolved.title if resolved else "") or cited.raw or "")
    other = max(records, key=lambda c: len(content_tokens(c.title or "") & target))
    if bare:
        return [f"{prefix}, and no paper with that number is the cited work; the closest is {_arxiv_work(other)}"]
    return [f"arXiv id {cited_id} names another paper: {_arxiv_work(other)}"]


def _an_earlier_version_has_the_title(resolver: Any, arxiv_id: str, has_cited_title: Any) -> bool:
    """Did some version of arXiv paper ``arxiv_id`` carry the cited title?

    arXiv's records give the latest version's title, and a preprint retitled after it
    was cited ("REINFORCE++: A Simple and Efficient Approach for Aligning Large Language
    Models", renamed in a later revision) then reads as the cited author's other paper.
    Its version history settles it. ``False`` when the history cannot be read.
    """
    lookup = getattr(resolver, "arxiv_versions_by_id", None)
    if not callable(lookup):
        return False
    try:
        versions = [v for v in lookup(arxiv_id) or [] if isinstance(v, dict)]
    except Exception:  # noqa: BLE001 — fail soft: no history, no exception made
        return False
    return any(v.get("title") and has_cited_title(SimpleNamespace(title=v["title"])) for v in versions)


_SURNAME_PARTICLES = frozenset(("da", "de", "del", "della", "der", "di", "du", "la", "le", "ten", "ter", "van", "von"))


def _arxiv_work(c: Any) -> str:
    """``arXiv:<id> '<title>' (<Surname> et al., <year>)`` for an arXiv record."""
    names = [a for a in c.authors if a]
    who = "unknown authors"
    if names:
        tokens = names[0].split()
        i = len(tokens) - 1
        while i > 0 and tokens[i - 1].lower() in _SURNAME_PARTICLES:
            i -= 1  # "Yvann Le Fay" -> "Le Fay"
        who = " ".join(tokens[i:]) + (" et al." if len(names) > 1 else "")
    return f"arXiv:{_ARXIV_VERSION_RE.sub('', c.arxiv_id)} '{_short(c.title or '')}' ({who}, {c.year or 'n.d.'})"


def _diff_metadata(record: CitationRecord, resolved: Resolved) -> list[str]:
    """List human-readable mismatches between ``cited_as`` and the canonical record."""
    issues: list[str] = []
    cited = record.cited_as
    # A reference that opens with the work's title names nobody: whatever was parsed as
    # its authors is the title's opening words, and its title is the record's.
    bare = _opens_with_title(cited, resolved)

    # Title
    if not bare and cited.title and resolved.title and not _title_agrees(cited, resolved.title):
        issues.append(f"title mismatch: cited '{_short(cited.title)}' vs '{_short(resolved.title)}'")

    # Year: not compared. A work's versions — the preprint, its revisions, the published
    # article, a reprint — carry different years, and a citation of any of them is right;
    # the year only picks, among a work's records, the one dated as cited (resolver).
    # One exception: a year after the current one is no version's year.
    if cited.year and cited.year > _this_year():
        issues.append(f"the cited year {cited.year} is in the future")

    # Venue
    venue_issue = _venue_issue(cited.venue or "", resolved.venue or "")
    if venue_issue:
        issues.append(venue_issue)

    # Authors (first-author + overlap heuristic).
    if bare:
        issues.append(f"the citation names no authors: it opens with the title{_record_lists(resolved.authors)}")
    else:
        issues.extend(_author_issues(cited.authors, resolved.authors, cited.raw))

    # URL liveness — of a URL the citation printed. The record's own link (an index's
    # placeholder DOI such as ACM's 10.5555/…) is no part of the citation, and a dead one
    # says nothing about it.
    if resolved.url_valid is False and _printed_url(cited, resolved.url):
        issues.append(f"the cited URL did not validate: {resolved.url}")

    return issues


def _whole_title_agrees(cited: CitedAs, title: str | None) -> bool:
    """:func:`_title_agrees` with the WHOLE cited title: a record with only its main title
    or only its subtitle does not count."""
    return same_title_as_parsed(cited.title, title, parts=False) or printed_reference_carries(
        title, cited.raw, cited.title
    )


def _as_searched(cited: CitedAs) -> CitedAs:
    """The citation with the title the resolver searched for: without a byline the
    bibliography ran on after it (:func:`title_without_byline`). The record found that
    way IS the cited work — the run-on byline is then a title finding, not another work."""
    title = title_without_byline(cited.title, cited.authors)
    return cited if title == (cited.title or "") else cited.model_copy(update={"title": title})


def _title_agrees(cited: CitedAs, title: str | None) -> bool:
    """Is ``title`` (a record's) the cited title, by the fixed title rules?

    :func:`same_title` decides — not a similarity score: "Applications of LLMs in legal
    document analysis" is not "Legal Document Analysis", though one ends with the other.
    Two things a parser does to a title are allowed for: text it glued on after the title
    ended, and a cut that left part of a title the reference prints whole
    (:func:`printed_reference_carries`). Glued text follows the title after a full stop —
    "… you need. In NeurIPS", "… decision theory. econ.EM", "… Optimization. now
    Publishers Inc" — or after a comma that opens the pages or the volume ("…
    Reliability, pp. 863–871"); the title is then what precedes one of those, word for
    word, never a part of it cut elsewhere.
    """
    return same_title_as_parsed(cited.title, title) or printed_reference_carries(title, cited.raw, cited.title)


def _printed_url(cited: CitedAs, url: str | None) -> bool:
    """True when ``url`` is one the citation printed: its URL, its DOI or its arXiv id."""
    u = (url or "").lower().rstrip("/")
    if not u:
        return False
    if cited.url and cited.url.lower().rstrip("/") == u:
        return True
    if cited.doi and cited.doi.lower() in u:
        return True
    stem = _ARXIV_VERSION_RE.sub("", cited.arxiv_id or "").lower()
    return bool(stem) and stem in u


_LIST_MARKER_RE = re.compile(r"^\s*(?:\[\d{1,3}\]|\d{1,3}\.)\s+")


def _opens_with_title(cited: CitedAs, resolved: Resolved) -> bool:
    """True when the reference as printed opens with the record's title — names nobody.

    Machine-written bibliographies print entries with no authors ("Proper scoring rules
    and Bregman divergences. arXiv preprint arXiv:1502.01178, 2015."). Read as an author
    list, the title's first words ("Proper scoring rules and", "Beyond") were compared
    with the record's first author and reported as a first-author mismatch. A reference
    whose parsed authors are on the record names them, wherever it prints them.
    """
    raw = (cited.raw or "").strip()
    title = resolved.title or ""
    if not raw or not title or author_note(raw):
        return False
    record_people = [a for a in resolved.authors or [] if (a or "").strip()]
    if any(_on_author_list(n, record_people) for n in _clean_cited_authors(cited.authors)):
        return False
    body = _LIST_MARKER_RE.sub("", raw)
    nt = norm_title(title)
    if len(nt.split()) < 3:
        return False  # a short title can coincide with a name
    nb = norm_title(body)
    if nb == nt or nb.startswith(nt + " "):
        return True
    first = re.split(r"\.\s+", body, maxsplit=1)[0]
    return len(content_tokens(first)) >= 2 and same_title(first, title)


def _against_other_versions(
    cited: CitedAs, resolved: Resolved, issues: list[str], resolver: Any
) -> tuple[list[str], list[Evidence]]:
    """Drop the findings that another version of the work answers, with a note of it.

    A record is one version of a work — the latest arXiv revision, the journal article —
    and the citation may be of another. Its findings are held against the others before
    they stand:

    * **authors and title** against every version arXiv lists, read off arXiv's own
      pages: an index's copy of an arXiv record can misspell a name ("Haiquan Wang" for
      "Huan Wang"), and a later revision can reorder the authors or change the title — and
      against the work's records in other indexes (:meth:`other_records`): the NeurIPS
      version of a preprint can add two authors. A title is also looked for as cited, by
      the record's people, in every index and on arXiv: the preprint a citation copied
      can carry another title than the journal article an index serves. A citation that
      matches some version exactly is right about it.

    The note says which version the citation follows; it is evidence, not a finding.
    Asked only when there is something to answer, of a resolver that can (fakes and
    other resolvers need not).
    """
    notes: list[Evidence] = []
    author_findings = set(_author_issues(cited.authors, resolved.authors, cited.raw))
    disputed = {
        "author list": [i for i in issues if i in author_findings],
        "title": [i for i in issues if i.startswith("title mismatch")],
    }
    if not (disputed["author list"] or disputed["title"]):
        return issues, notes

    def ask(name: str, *args: Any) -> list:
        fn = getattr(resolver, name, None)
        if not callable(fn):
            return []
        try:
            return list(fn(*args) or [])
        except Exception:  # noqa: BLE001 — degrade-not-crash
            return []

    fits = {
        "author list": lambda v: bool(v.get("authors")) and not _author_issues(cited.authors, v["authors"], cited.raw),
        "title": lambda v: bool(cited.title and v.get("title")) and _title_agrees(cited, v["title"]),
    }
    if disputed["author list"] or disputed["title"]:
        versions = [v for v in ask("arxiv_versions", resolved) if isinstance(v, dict)]
        for kind, found in disputed.items():
            match = next((v for v in reversed(versions) if found and fits[kind](v)), None)
            if match is None:
                continue
            issues = [i for i in issues if i not in found]
            disputed[kind] = []
            notes.append(_version_note(kind, match, versions[-1], resolved))
        if disputed["author list"] or disputed["title"]:
            others = [r for r in ask("other_records", resolved) if isinstance(r, dict)]
            for kind, found in disputed.items():
                match = next((r for r in others if found and fits[kind](r)), None)
                if match is None:
                    continue
                issues = [i for i in issues if i not in found]
                disputed[kind] = []
                notes.append(_record_note(kind, match, resolved))
        if disputed["title"] and cited.title:
            # A version under another title is not found under the record's title: it is
            # looked for under the cited one, by the record's people.
            found = [r for r in ask("other_records", resolved, cited.title) if isinstance(r, dict)]
            match = next((r for r in found if fits["title"](r)), None)
            if match is not None:
                issues = [i for i in issues if i not in disputed["title"]]
                disputed["title"] = []
                notes.append(_record_note("title", match, resolved))

    return issues, notes




def _record_note(kind: str, record: dict, resolved: Resolved) -> Evidence:
    """The note that the citation follows the work's record in another index."""
    where = " ".join(filter(None, (record.get("venue") or "", str(record.get("year") or "")))) or "another index"
    quote = (f"the {kind} is as cited in the {record.get('source') or 'index'} record of the work "
             f"({where}); the {resolved.source or 'index'} record differs")
    doi = record.get("doi") or ""
    return Evidence(kind="metadata", source=str(record.get("source") or "index"), quote=quote,
                    url=f"https://doi.org/{doi}" if doi else None)


def _version_note(kind: str, version: dict, latest: dict, resolved: Resolved) -> Evidence:
    """The note that the citation follows an arXiv version other than the record."""
    stem = _ARXIV_VERSION_RE.sub("", str(version.get("arxiv_id") or resolved.arxiv_id or ""))
    k, n = version.get("version"), latest.get("version")
    if version is latest:
        quote = (f"the {kind} is as cited on arXiv's own page (v{n}); "
                 f"the {resolved.source or 'index'} record differs")
    else:
        quote = f"the {kind} is as cited in arXiv v{k}; v{n}, the current version, changed it"
    return Evidence(kind="metadata", source=f"arXiv v{k}", quote=quote,
                    url=f"https://arxiv.org/abs/{stem}v{k}" if stem else None)




# Words that do not count towards a venue's initials ("Conference ON Computer Vision AND …").
_VENUE_STOP = frozenset("of on in the and for a an to at de la le du des et".split())


def _venue_acronyms(venue: str) -> set[str]:
    """Acronym-shaped tokens of a venue, as lowercase letter runs.

    "NeurIPS" -> "nips" (its capitals), "ICML 2021" -> "icml", "NAACL-HLT" -> "naacl",
    "hlt". A token counts when it carries at least two capitals and is short.
    """
    out: set[str] = set()
    for tok in re.findall(r"[A-Za-z][A-Za-z&]*", venue or ""):
        caps = "".join(ch for ch in tok if ch.isupper())
        if len(caps) >= 2 and len(tok) <= 10:
            out.add(caps.lower())
    return out


def _venue_initials(venue: str) -> str:
    """First letters of a venue name's content words, in order — "icml" for
    "International Conference on Machine Learning"."""
    words = [w for w in _norm(venue).split() if w not in _VENUE_STOP and not w.isdigit()]
    return "".join(w[0] for w in words)


def _is_subsequence(needle: str, haystack: str) -> bool:
    it = iter(haystack)
    return all(ch in it for ch in needle)


def _unlisted_venues_match(cited: str, canonical: str) -> bool:
    """The general tests, for a venue the alias table does not list.

    Without the table there is only the shape of the two strings to go on, compared by
    fixed rules, never a similarity score: one contains the other (:func:`_strings_match`:
    "Proceedings of the 38th International Conference on Machine Learning" contains
    "International Conference on Machine Learning"); they are the same words by the title
    rules once numbers are set aside (another order, function words, "&" for "and",
    spelling, a plural, a letter added or dropped: "Transactions on Pattern Analysis and
    Machine Intelligence, IEEE"); one is the other abbreviated word by word ("Comput.
    Educ. Artif. Intell." / "Computers and Education: Artificial Intelligence"); or one is
    an acronym whose letters are, in order, among the initials of the other's words.
    Permissive on purpose — with nothing known about either venue, a miss costs one
    unreported detail and a false report is an accusation.
    """
    if _strings_match(cited, canonical) or venues.is_abbreviation_of(cited, canonical):
        return True
    for acronyms, other in ((_venue_acronyms(cited), canonical), (_venue_acronyms(canonical), cited)):
        other_tokens = set(_norm(other).split()) | _venue_acronyms(other)
        initials = _venue_initials(other)
        for acr in acronyms:
            if acr in other_tokens or (len(acr) >= 3 and _is_subsequence(acr, initials)):
                return True
    return False


def _venue_issue(cited: str, canonical: str) -> str | None:
    """The finding for a cited venue against the venue of the record, or ``None``.

    A venue is written a dozen ways — "NeurIPS", "NIPS", "Advances in Neural Information
    Processing Systems 35", "Adv. Neural Inf. Process. Syst." — and compared as strings the
    spellings share almost nothing, so the commonest correct citation there is was reported
    as a mismatch. The alias table (:mod:`citation_verifier.venues`) decides whenever it
    knows both venues; the string tests above decide the rest.

    Two things a record cannot contradict, however different the strings look:

    * a **preprint** record. It says where a copy lives, not that the work was never
      published, so "cited as ICLR, record from arXiv" is not a finding.
    * a **proceedings series** ("PMLR", "Lecture Notes in Computer Science"), which names
      the volume and not the conference.

    Nor is the reverse a finding — cited as a preprint while the record gives a venue: the
    preprint is a version of the work, and a citation of any version is right (as for the
    year). It is a note instead (:func:`_published_version`).
    """
    if not cited or not canonical or not _venues_disagree(cited, canonical):
        return None
    if venues.is_preprint(cited):
        return None  # the preprint of a published work: a note, not a finding
    note = ""
    if venues.is_workshop(canonical) and not venues.is_workshop(cited):
        if venues.venue_ids(cited) & venues.venue_ids(canonical):
            note = " (a workshop at that conference, not the conference itself)"
    return f"venue mismatch: cited '{_short(cited)}' vs '{_short(canonical)}'{note}"


_ARXIV_VERSION_RE = re.compile(r"v(\d+)$", re.IGNORECASE)


def _venues_disagree(cited: str, canonical: str) -> bool:
    """The two venue strings name different venues: the alias table says so, or, for a
    venue it does not list, the general string tests find no likeness."""
    verdict = venues.compare_venues(cited, canonical)
    if verdict in (venues.SAME, venues.UNCOMPARABLE):
        return False
    return not (verdict == venues.UNKNOWN and _unlisted_venues_match(cited, canonical))


def _published_version(cited: str, canonical: str) -> str:
    """The venue the record gives when the citation names only the preprint ("arXiv
    preprint arXiv:2501.12948" for DeepSeek-R1, which Nature published) — else ``""``."""
    if cited and canonical and venues.is_preprint(cited) and _venues_disagree(cited, canonical):
        return canonical
    return ""


# Organization "authors": a paper credited to an org / "* Team" against a citation
# that lists individuals (or vice versa) is a benign, common attribution discrepancy,
# NOT a metadata error. This suppresses the WARNING only — the resolver's match gate
# is untouched, so it never loosens what counts as a match.
_ORG_AUTHOR_RE = re.compile(
    r"(?i)\b(?:open\s?ai|deepseek|qwen|google|deepmind|meta|essential\s?ai|anthropic|"
    r"microsoft|mistral|cohere|nvidia|hugging\s?face|allen\s?ai|ai2|stability|"
    r"alibaba|baidu|tencent|bytedance)\b"
)
_ORG_SUFFIX_RE = re.compile(
    r"(?i)\b(?:team|teams|labs?|inc|institute|consortium|collaboration|contributors?|group)\b"
)


def _is_org_author(name: str) -> bool:
    """True when an author string is an organization, not a person ('OpenAI', 'Qwen Team')."""
    n = (name or "").strip()
    return bool(n) and bool(_ORG_AUTHOR_RE.search(n) or _ORG_SUFFIX_RE.search(n))


def _author_issues(claimed: list[str], canonical: list[str], raw: str | None = None) -> list[str]:
    """Compare the cited author list with the record's, in order, by fixed name rules.

    Each cited name is looked up on the record by :func:`grounding.names.same_person`
    (abbreviations, orders and spellings of one name — never a similarity score), and:

    - the first cited author must be the record's first ("first-author mismatch");
    - the cited authors found on the record must keep the record's order: one cited
      before another must stand before it on the record ("author order differs");
    - a record author whom the citation passes over — listed on the record before a name
      the citation prints after it — is left out ("the citation leaves out …");
    - a cited name on the record nowhere is reported ("… not on the canonical author
      list"), or "author list differs substantially" when that is most of the list.

    - a citation that prints the record's first authors and stops, without marking the
      list as shortened ("et al.", "and others"), is reported as such — when ``raw``, the
      reference as printed, is given to tell whether it marks it.

    Order is judged as RELATIVE order, so one person missing on either side does not
    shift everyone after them into an error. A citation may stop early ("et al."): only
    what it prints is compared. A cited name past the end of the record's list is on the
    record nowhere, and is reported like any other — an invented co-author appended to a
    real author list — unless the record has so many authors that its source may have
    cut the list. Entries of the record that are no person — "Qwen", ":", "DeepSeek-AI"
    ahead of the people, "OpenAI Josh Achiam" — are cleaned first; an organisation the
    citation itself names first cannot be aligned with people and ends the comparison.
    """
    claimed = _clean_cited_authors(claimed)
    canonical = _record_people(canonical, claimed)
    if not claimed or not canonical or _is_org_author(claimed[0]):
        return []
    issues: list[str] = []
    first_wrong = not same_person(claimed[0], canonical[0])
    if first_wrong:
        issues.append(f"first-author mismatch: cited '{claimed[0]}' vs '{canonical[0]}'")
    used: set[int] = set()
    found: list[tuple[int, str]] = []  # (record position, cited name), in cited order
    missing: list[str] = []
    for i, name in enumerate(claimed):
        if _is_org_author(name):
            continue
        at = next((j for j, k in enumerate(canonical) if j not in used and same_person(name, k)), None)
        if at is None:
            beyond = i >= len(canonical) and len(canonical) >= _TRUNCATED_RECORD
            if not beyond and not (i == 0 and first_wrong):  # the first is reported above
                missing.append(name)
            continue
        used.add(at)
        found.append((at, name))
    swapped = [
        f"'{a}' before '{b}'" for (pa, a), (pb, b) in zip(found, found[1:], strict=False) if pb < pa
    ]
    if swapped:
        issues.append(
            "author order differs from the record: the citation puts " + ", ".join(swapped[:3])
            + (" …" if len(swapped) > 3 else "") + "; the record has them the other way round"
        )
    if found:
        last = max(p for p, _ in found)
        # (the record's first author, when the cited first is someone else, is reported above)
        skipped = [canonical[j] for j in range(last) if j not in used and not (j == 0 and first_wrong)]
        if skipped and not missing:
            names = ", ".join(f"'{n}'" for n in skipped[:3]) + (" …" if len(skipped) > 3 else "")
            issues.append(f"the citation leaves out {len(skipped)} author{'s' if len(skipped) > 1 else ''} the record lists among those it names: {names}")
    if missing and len(missing) * 2 > len(claimed) and len(claimed) >= 2:
        issues.append("author list differs substantially from the canonical record")
    elif missing:
        names = ", ".join(f"'{n}'" for n in missing[:3]) + (" …" if len(missing) > 3 else "")
        noun = "cited author is" if len(missing) == 1 else "cited authors are"
        issues.append(f"{len(missing)} {noun} not on the canonical author list: {names}")
    people = [n for n in claimed if not _is_org_author(n)]
    if (
        raw is not None and not issues and people and len(people) < len(canonical)
        and [p for p, _ in found] == list(range(len(people)))
        and not _ET_AL_IN_RAW_RE.search(raw)
    ):
        issues.append(
            f"the citation lists the first {len(people)} of the record's {len(canonical)} authors "
            "and does not mark the list as shortened (no 'et al.')"
        )
    return issues


# A record with this many authors may be one its source cut short (OpenAlex lists at most
# 100); a cited name past its end is then not reported.
_TRUNCATED_RECORD = 100
# How a reference marks an author list it shortened.
_ET_AL_IN_RAW_RE = re.compile(r"(?i)\bet\.?\s*al\b|\band\s+others\b|\bothers\b|\bu\.\s*a\.|\bet\s+alii\b")


def _record_people(canonical: list[str], claimed: list[str]) -> list[str]:
    """The record's author list with what is no person taken out: entries without letters
    (":"), organisations ("Qwen", "DeepSeek-AI") when the citation names people, and an
    organisation printed in front of a person's name ("OpenAI Josh Achiam")."""
    people = not claimed or not _is_org_author(claimed[0])
    out: list[str] = []
    for name in canonical or []:
        name = (name or "").strip()
        if sum(ch.isalpha() for ch in name) < 2:
            continue
        m = _ORG_AUTHOR_RE.match(name)
        if m and people:
            rest = name[m.end():].strip(" -:,")
            if len(rest.split()) >= 2 and not _is_org_author(rest):
                name = rest  # "OpenAI Josh Achiam" -> "Josh Achiam"
        if people and _is_org_author(name):
            continue  # an organisation where the citation names people
        out.append(name)
    return out


def _author_issue(claimed: list[str], canonical: list[str]) -> str | None:
    """:func:`_author_issues` joined into one line (``None`` when there is nothing)."""
    issues = _author_issues(claimed, canonical)
    return "; ".join(issues) if issues else None


# What an author field carries besides the name when a reference was read from a PDF:
# the "and" before the last author, the year that follows the list ("and Jeff Dean. 2017"),
# footnote marks ("*Azalia Mirhoseini"), and the "et al." that closes a shortened list.
_ET_AL_RE = re.compile(r"(?i)^(?:and\s+)?(?:et\.?\s*al\.?|others|and\s+others)$")
_AUTHOR_LEAD_RE = re.compile(r"(?i)^(?:and|&)\s+")
_AUTHOR_YEAR_TAIL_RE = re.compile(r"[\s.,;:(\[]*\b(?:19|20)\d{2}[a-z]?\b.*$")
_AUTHOR_MARK_RE = re.compile(r"[*†‡§¶∗⋆#\d]+")


def _clean_cited_authors(names: list[str]) -> list[str]:
    """The cited author list with everything that is not a name taken out."""
    out: list[str] = []
    for raw in names or []:
        if author_note(str(raw or "")):
            continue  # "[Anonymous]" stands where the names belong
        name = _AUTHOR_YEAR_TAIL_RE.sub("", str(raw or ""))
        name = _AUTHOR_MARK_RE.sub("", name).strip(" .,;:")
        name = _AUTHOR_LEAD_RE.sub("", name)
        name = re.sub(r"-\s+", "-", name)                  # "Pérez- Cruz": a line break
        # "Ł ukasz": a capital the PDF set apart from the rest of its word
        name = re.sub(r"^([^\W\d_]) (?=[a-z])", lambda m: m.group(1) if m.group(1).isupper() else m.group(0), name)
        name = re.sub(r"\s+", " ", name).strip(" .,;:")
        if name and not _ET_AL_RE.match(name) and sum(ch.isalpha() for ch in name) >= 2:
            out.append(name)
    return out


def _letters(name: str) -> str:
    return re.sub(r"[^a-z]", "", _fold(name))


def _on_author_list(cited: str, canonical: list[str]) -> bool:
    """True when ``cited`` is one of the people on the canonical list (fixed name rules)."""
    return any(same_person(cited, k) for k in canonical if (k or "").strip())


# ───────────────────────────────────────────────────────────────
# Evidence + small helpers
# ───────────────────────────────────────────────────────────────
def _metadata_evidence(resolved: Resolved) -> Evidence:
    """Package the canonical record as retrieved evidence (NOT model memory)."""
    bits = [b for b in (resolved.title, _join(resolved.authors), str(resolved.year or "")) if b]
    src = resolved.doi or resolved.arxiv_id or resolved.url or (resolved.source or "structured")
    return Evidence(
        kind="metadata",
        source=str(src),
        quote=" — ".join(bits)[:600],
        url=resolved.url,
    )


def _dedupe_evidence(items: list[Evidence]) -> list[Evidence]:
    seen: set[tuple[str, str, str]] = set()
    out: list[Evidence] = []
    for e in items:
        k = (e.kind, e.source, e.quote)
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out


def _reference_string(record: CitationRecord) -> str:
    """Best available reference text for grounding.

    Prefer the cleanly-parsed structured fields (authors + *quoted* title + venue +
    year) over the raw bibliography string. PDF extraction can leave running
    header/footer contamination in ``raw`` (e.g. "Cognitive Computation (2024)
    16:248") that corrupts the resolver's year/title extraction — so a correct,
    exact-title candidate gets vetoed by the year gate. The structured fields are
    clean and carry a single year; quoting the title also lets the resolver's
    title-field search lock onto the right title (it prefers a quoted segment).
    Falls back to ``raw`` when no title was parsed.

    Either way the structured identifiers the extractor parsed (``arxiv_id`` /
    ``doi``) are appended so the resolver's exact-match cascade can fire — still
    *grounded*: the resolver only accepts an id a fetched candidate also carries.
    """
    c = record.cited_as
    if c.title:
        # A byline run on after the title ("… online optimization elad hazan ibm") is no
        # part of what is searched for; the title as printed is still what is compared.
        title = title_without_byline(c.title, c.authors)
        base = " ".join(
            p for p in (_join_people(c.authors), f'"{title}"', c.venue or "", str(c.year or "")) if p
        ).strip()
    else:
        raw = (c.raw or "").strip()
        base = raw or " ".join(
            p for p in (_join_people(c.authors), str(c.year or ""), c.venue or "") if p
        ).strip()
    parts = [base]
    base_lower = base.lower()
    if c.arxiv_id and "arxiv" not in base_lower:
        parts.append(f"arXiv:{c.arxiv_id}")
    if c.doi and c.doi.lower() not in base_lower:
        parts.append(f"doi:{c.doi}")
    return " ".join(p for p in parts if p).strip()


def _strings_match(a: str, b: str) -> bool:
    """Two venue strings are one venue's name by fixed rules: one contains the other
    (also with the spaces dropped: "Scale-Invariant" / a PDF's glued "scaleinvariant"), or
    they are the same words by the title rules once the numbers — years, editions,
    volume and meeting numbers — are set aside."""
    a2, b2 = _norm(a), _norm(b)
    if not a2 or not b2:
        return True  # nothing to contradict
    if a2 in b2 or b2 in a2:
        return True
    a3, b3 = a2.replace(" ", ""), b2.replace(" ", "")
    if a3 in b3 or b3 in a3:
        return True
    a4, b4 = (re.sub(r"\b\w*\d\w*\b", " ", x) for x in (a2, b2))
    return bool(a4.strip() and b4.strip()) and same_title(a4, b4, parts=False)


_INITIALS_TOKEN_RE = re.compile(r"^[A-Z](?:[.\-]?[A-Z]){0,3}\.?$")


# Letters that are not a base letter plus an accent, so NFKD leaves them as they are —
# and a record that writes "Lukasz" / "Krompass" for "Łukasz" / "Krompaß" never matches.
_LETTER_FOLD = str.maketrans({
    "ß": "ss", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "œ": "oe",
    "Œ": "OE", "đ": "d", "Đ": "D", "ı": "i", "þ": "th", "Þ": "Th", "ð": "d",
    "‐": "-", "‑": "-",  # Unicode hyphens: "El‐Yaniv" is "El-Yaniv"
})


def _is_spacing_accent(ch: str) -> bool:
    """An accent set as a glyph of its own ("Gutˇa" for "Guţă"), not on its letter."""
    return unicodedata.category(ch) == "Sk" or 0x02B0 <= ord(ch) <= 0x02FF


def _fold(s: str) -> str:
    """Lowercase + strip diacritics, for robust surname/initial comparison."""
    s = "".join(c for c in (s or "").translate(_LETTER_FOLD) if not _is_spacing_accent(c))
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _name_key(author: str) -> tuple[str, str]:
    """Reduce an author to ``(surname, given-initial)``.

    Cited references are ``Surname Initials`` (Vancouver); canonical records are
    ``First Last`` or ``Last, First``. All forms collapse to the same key, so an
    abbreviated given name (``Firat M``) matches its full form (``Mehmet Firat``).
    """
    a = (author or "").strip()
    if not a:
        return ("", "")
    # Heal a despacing-split surname: a lone capital + a lowercase run ("V aswani"
    # -> "Vaswani", "Y uan" -> "Yuan"). A capital before a *capitalized* word is
    # given-name-first ("M Jadeja") and is left as initial + surname.
    a = re.sub(r"^([A-Z]) (?=[a-z])", r"\1", a)
    if "," in a:  # "Last, First M"
        last, rest = (p.strip() for p in a.split(",", 1))
        return (_fold(last.split()[-1]) if last.split() else "", _fold(rest[:1]))
    toks = a.split()
    if len(toks) == 1:  # single token, possibly glued ("YangZ" -> Yang, Z)
        m = re.match(r"^(.*[a-z])([A-Z]{1,3})$", toks[0])
        return (_fold(m.group(1)), _fold(m.group(2)[:1])) if m else (_fold(toks[0]), "")
    words = [t for t in toks if not _INITIALS_TOKEN_RE.match(t)]
    initials = [t for t in toks if _INITIALS_TOKEN_RE.match(t)]
    if not words:
        # A surname in capitals after dotted initials ("I. J. GOOD") is a surname, not
        # one more initial; anything else is an all-initials fragment ("S. R.").
        last = toks[-1]
        if len(last) >= 2 and not re.search(r"[.\-]", last) and any("." in t for t in toks[:-1]):
            return (_fold(last), _fold(toks[0][:1]))
        return ("", _fold(initials[0][:1]) if initials else "")
    if len(words) == 1:  # "Surname I[I]" — surname-first (Vancouver)
        return (_fold(words[0]), _fold(initials[0][:1]) if initials else "")
    # Two or more words: the surname is the last; the given initial is the first token
    # when that is an initial ("P. Del Moral", "R. Channing Moore" — not "Del", not
    # "Channing"), the initials after the surname in Vancouver order ("Del Moral P"),
    # else the first word ("Pierre Del Moral").
    if initials and _INITIALS_TOKEN_RE.match(toks[0]):
        return (_fold(words[-1]), _fold(toks[0][:1]))
    if initials and _INITIALS_TOKEN_RE.match(toks[-1]):
        return (_fold(words[-1]), _fold(initials[0][:1]))
    return (_fold(words[-1]), _fold(words[0][:1]))  # "First [M] Last" — given-first


# Particles a surname may carry as a word of its own or joined to it ("de Groot" and
# "DeGroot", "van der Berg" and "Vanderberg"). The surname is keyed on its last word, so
# the joined form has the particle in front of the same letters.
_SURNAME_PARTICLES = frozenset({
    "da", "das", "de", "dei", "degli", "del", "dela", "della", "delle", "den", "der",
    "des", "di", "do", "dos", "du", "la", "le", "ten", "ter", "van", "vande", "vanden",
    "vander", "von", "vonder", "zu",
})


def _surname_close(a: str, b: str) -> bool:
    """Surnames equal, one a prefix of the other (PDF glue / abbreviation), or one the
    other with a particle joined in front ("degroot" / "groot")."""
    if not a or not b:
        return False
    if a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a))):
        return True
    short, long_ = sorted((a, b), key=len)
    return len(short) >= 4 and long_.endswith(short) and long_[: -len(short)] in _SURNAME_PARTICLES


_NAME_SUFFIX_RE = re.compile(r"[\s,]+(?:jr|sr|ii|iii|iv)\.?$", re.IGNORECASE)


def _name_tokens(author: str) -> frozenset[str]:
    """The words of a name, folded — for comparing two full names regardless of order."""
    return frozenset(t for t in re.findall(r"[^\W\d_]{2,}", _fold(author or "")))


def _same_author(cited: str, canonical: str) -> bool:
    """Same person, by the fixed name rules of :func:`grounding.names.same_person`."""
    return same_person(cited, canonical)


def _norm(s: str) -> str:
    """Lowercase, diacritics folded, punctuation to spaces — for comparing titles/venues.

    Folding matters: bibliographies write "Schrodinger" or "Schr\\"odinger" for a title
    the record spells "Schrödinger", and unfolded those are different strings.
    """
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", _fold(s or ""))).strip()


def _join(authors: list[str]) -> str:
    return ", ".join(a for a in authors if a)


def _join_people(authors: list[str]) -> str:
    """The cited people for the resolver, separated by ";": a name can hold a comma
    ("Vaswani, A."), and the resolver takes the first author as what precedes the first
    ";" (:func:`grounding.resolver._ref_lead_author`)."""
    return "; ".join(a for a in authors if a)


def _short(s: str, n: int = 60) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[: n - 1] + "…"
