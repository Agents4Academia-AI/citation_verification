"""Findings the checks reported on correct citations, and the errors they must still catch.

Four sources of false findings:

* the author comparison read the wrong given-name initial ("P. Del Moral" keyed on "Del"),
  took an all-capitals surname for initials, and kept spacing accents and Unicode hyphens
  that the record does not have;
* the colon-subtitle fallback accepted a record that matched only a short subtitle while
  its authors and its year both contradicted the citation;
* the relevance stage took the abstract of a second resolution of the reference without
  checking it was the work the correctness stage had accepted (or rejected);
* the year check compared a later published (or revised) year against the year of an
  arXiv record's first version.
"""

from __future__ import annotations

from citation_verifier.grounding.resolver import MultiSourceResolver
from citation_verifier.interfaces import Candidate
from citation_verifier.schema import CitationRecord, CitedAs, Claim, MatchMethod, Resolved
from citation_verifier.stages import relevance
from citation_verifier.stages.correctness import _author_issue, _diff_metadata, _same_author


# ── author names ───────────────────────────────────────────────────────────
def test_a_leading_initial_is_the_given_name_before_a_two_word_surname():
    assert _author_issue(["P. Del Moral"], ["Pierre Del Moral"]) is None
    assert _author_issue(["Pierre Del Moral"], ["P. Del Moral"]) is None
    assert _author_issue(["R. C. Moore"], ["R. Channing Moore"]) is None
    assert _same_author("Del Moral P", "Pierre Del Moral")  # surname first, initial last


def test_a_surname_in_capitals_is_not_a_run_of_initials():
    assert _author_issue(["I. J. Good"], ["I. J. GOOD"]) is None
    assert _same_author("SMITH JA", "John A. Smith")  # capitals and Vancouver initials


def test_spacing_accents_and_unicode_hyphens_are_folded():
    assert _author_issue(["Madalin Gutˇa"], ["Mădălin Guţă"]) is None  # caron as a glyph
    assert _author_issue(["R. El-Yaniv"], ["Ran El‐Yaniv"]) is None  # U+2010 hyphen


def test_a_surname_particle_may_be_written_apart_or_joined():
    assert _author_issue(["M. de Groot"], ["Morris H. DeGroot"]) is None
    assert _same_author("Ludwig van Beethoven", "L. Vanbeethoven")


def test_different_people_are_still_reported():
    assert _author_issue(["Nikolay Kostov"], ["Svetoslav Kostov"]) is not None  # given name
    assert _author_issue(["Del Moral J"], ["Pierre Del Moral"]) is not None  # initial
    assert _author_issue(["P. Del Moral"], ["Arnaud Doucet"]) is not None  # surname
    assert not _same_author("T. Mann", "T. Hermann")  # a shared ending is no particle
    assert not _same_author("A. Denton", "A. Ton")


# ── colon subtitles ────────────────────────────────────────────────
_TUTORIAL = (
    "Arnaud Doucet and Adam M. Johansen. A tutorial on particle filtering and smoothing: "
    "Fifteen years later. In The Oxford Handbook of Nonlinear Filtering. Oxford University "
    "Press, 2011."
)


def _resolver_returning(cands_for):
    """A resolver whose only source answers ``cands_for(query)`` for a title query."""
    r = MultiSourceResolver(validate_urls=False)

    def title_source(query):
        return cands_for(query)

    r._id_query_steps = lambda ref: []
    r._title_query_steps = lambda ref, n, **kw: [(title_source, (kw.get("query") or ref,))]
    r._fetch = lambda fn, *args: fn(*args) if fn is title_source else []
    r._abstract_top_up = lambda c: ""
    return r


def test_a_subtitle_alone_needs_the_authors_or_the_year_to_agree():
    namesake = Candidate(
        source="crossref", title="Fifteen years later", authors=["A. Weeke", "E. Strömgren"],
        year=1978, doi="10.1111/j.1600-0447.1978.tb06881.x",
        abstract="The census study in 1972, including all psychiatric institutions, ...",
    )
    r = _resolver_returning(lambda q: [namesake])
    assert r._cascade(_TUTORIAL) is None


def test_the_subtitle_query_still_finds_a_retitled_work(monkeypatch):
    # The title tier asks for the part after the colon; the prefix is no part of the
    # record's title, and the record is held against the whole cited title.
    from citation_verifier.grounding import paper_lookup

    retitled = {"source": "crossref", "title": "Toward trustworthy neural program synthesis",
                "authors": ["Darren Key", "Wen-Ding Li"], "year": 2022, "doi": "10.1/x"}
    asked = []

    def crossref(title, author=None, n=4):
        asked.append(title)
        return [] if "I Speak" in title else [dict(retitled)]

    for name in ("search_semantic_scholar_match", "search_arxiv_by_title", "search_openalex_by_title",
                 "search_openlibrary", "search_openreview"):
        monkeypatch.setattr(paper_lookup, name, lambda *a, **k: [])
    monkeypatch.setattr(paper_lookup, "search_crossref_by_fields", crossref)
    r = MultiSourceResolver(validate_urls=False)
    monkeypatch.setattr(r, "_abstract_top_up", lambda c: "")
    ref = "Darren Key and Wen-Ding Li. I Speak, You Verify: Toward trustworthy neural program synthesis. 2022."
    found = r._cascade(ref)
    assert found is not None and found.doi == "10.1/x"
    assert asked == ["Toward trustworthy neural program synthesis"]

# ── abstract for the relevance judge ───────────────────────────────────────
def _record(**kw):
    rec = CitationRecord(
        paper_id="p", claim_id="c", cite_key="k",
        claim=Claim(claim_id="c", text="We use the Feynman-Kac formalism."),
        cited_as=CitedAs(raw=_TUTORIAL, title="A tutorial on particle filtering and smoothing: Fifteen years later"),
    )
    for k, v in kw.items():
        setattr(rec, k, v)
    return rec


class _Resolver:
    def __init__(self, resolved):
        self.resolved = resolved

    def resolve(self, cite_key, reference):
        return self.resolved


_NAMESAKE = Resolved(
    source="crossref", match_method=MatchMethod.FUZZY_TITLE, match_score=1.0,
    title="Fifteen years later", authors=["A. Weeke", "E. Strömgren"], year=1978,
    doi="10.1111/j.1600-0447.1978.tb06881.x", abstract="The census study in 1972 ...",
)
_WEB_PAGE = Resolved(
    source="web", match_method=MatchMethod.DIRECT_URL, match_score=0.94,
    title="A tutorial on particle filtering and smoothing : fiteen years later - Research Archive",
    authors=["Arnaud Doucet", "Adam M. Johansen"], year=2011, url="https://example.org/37961",
)


def test_an_abstract_of_another_work_is_not_used():
    rec = _record(resolved=_WEB_PAGE)
    assert relevance._retrieve_abstract(rec, _Resolver(_NAMESAKE)) == ""
    assert rec.resolved is _WEB_PAGE


def test_an_abstract_of_a_rejected_match_is_not_used():
    rec = _record(resolved=None, metadata_issues=["abstained from a weak fuzzy-title match — ..."])
    assert relevance._retrieve_abstract(rec, _Resolver(_NAMESAKE)) == ""
    assert rec.resolved is None


def test_an_abstract_of_the_same_work_is_still_used():
    same = _WEB_PAGE.model_copy(update={"abstract": "We review particle methods.", "source": "s2"})
    rec = _record(resolved=_WEB_PAGE.model_copy(update={"doi": "10.1/t"}))
    same = same.model_copy(update={"doi": "10.1/T"})
    assert relevance._retrieve_abstract(rec, _Resolver(same)) == "We review particle methods."
    # A repository page appends its name to the title and lists the authors in another
    # order: the same work, so its record's abstract is used.
    page = Resolved(
        source="url", match_method=MatchMethod.DIRECT_URL, match_score=1.0,
        title="On adaptive particle numbers. University Research Archive",
        authors=["Joaquın Mıguez Arenas", "Petar M. Djuric"], year=2021,
    )
    record = Resolved(
        source="crossref", match_method=MatchMethod.DOI, match_score=1.0,
        title="On adaptive particle numbers", authors=["Petar M. Djurić", "Joaquín Miguez"],
        year=2021, doi="10.1/a", abstract="We study particle filters.",
    )
    assert relevance._retrieve_abstract(_record(resolved=page), _Resolver(record)) == "We study particle filters."
    # Correctness never ran: the resolution fills the record as before.
    fresh = _record(resolved=None)
    assert relevance._retrieve_abstract(fresh, _Resolver(same)) == "We review particle methods."
    assert fresh.resolved is same


# ── year of an arXiv record ────────────────────────────────────────────────
def _year_issues(cited_year, **resolved):
    rec = CitationRecord(
        paper_id="p", claim_id="c", cite_key="k",
        claim=Claim(claim_id="c", text="A claim."),
        cited_as=CitedAs(raw="ref", title="On particle filters", year=cited_year),
    )
    res = Resolved(
        source=resolved.pop("source", "arxiv"), match_method=MatchMethod.ARXIV, match_score=1.0,
        title="On particle filters", **resolved,
    )
    return [i for i in _diff_metadata(rec, res) if i.startswith("year mismatch")]


class _Versions:
    """A resolver that knows the years of a work's other versions."""

    def __init__(self, years=(), others=()):
        self.years, self.others = list(years), list(others)

    def other_records(self, resolved):
        return self.others


def _years_after_versions(cited_year, resolver, **resolved):
    from citation_verifier.stages.correctness import _against_other_versions

    cited = CitedAs(raw="ref", title="On particle filters", year=cited_year)
    res = Resolved(source=resolved.pop("source", "arxiv"), match_method=MatchMethod.ARXIV,
                   match_score=1.0, title="On particle filters", **resolved)
    rec = CitationRecord(paper_id="p", claim_id="c", cite_key="k",
                         claim=Claim(claim_id="c", text="A claim."), cited_as=cited)
    issues, notes = _against_other_versions(cited, res, _diff_metadata(rec, res), resolver)
    return [i for i in issues if i.startswith("year mismatch")], notes


def test_a_year_in_the_future_is_reported(monkeypatch):
    from citation_verifier.stages import correctness as C

    monkeypatch.setattr(C, "_this_year", lambda: 2026)
    rec = CitationRecord(paper_id="p", claim_id="c", cite_key="k", claim=Claim(claim_id="c", text="A claim."),
                         cited_as=CitedAs(raw="ref", title="On particle filters", year=2031))
    res = Resolved(source="arxiv", match_method=MatchMethod.ARXIV, match_score=1.0, title="On particle filters", year=2023)
    assert "the cited year 2031 is in the future" in C._diff_metadata(rec, res)
    rec.cited_as.year = 2026  # this year: no finding
    assert not any("year" in i for i in C._diff_metadata(rec, res))


def test_a_year_is_never_reported():
    # A work's versions carry different years — the preprint, its revisions, the published
    # article — and a citation of any of them is right: the year is not compared.
    assert _year_issues(2026, year=2024, arxiv_id="2410.23001v1", venue="arXiv (preprint)") == []
    assert _year_issues(2005, year=2007, source="crossref", venue="The Annals of Statistics") == []
    issues, notes = _years_after_versions(2026, _Versions(), year=2017, arxiv_id="1706.03762v7",
                                          venue="arXiv (preprint)")
    assert issues == [] and notes == []
