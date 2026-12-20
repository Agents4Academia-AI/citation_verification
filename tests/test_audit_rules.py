"""The rules added after the loophole audit.

Each closes a way a wrong citation went through clean (an invented subtitle on a real
title, a DOI or arXiv id naming nothing, an author list cut short without saying so) or
a way the run itself misled (a failed source cached as "not found", a severity blind to
metadata findings, a keyword that flipped the judge's own label). All offline.
"""

from __future__ import annotations

import urllib.error

import pytest

from citation_verifier.grounding import paper_lookup, resolve_cache
from citation_verifier.grounding.resolver import MultiSourceResolver
from citation_verifier.grounding.title_match import numerals, same_title, split_title
from citation_verifier.interfaces import Candidate
from citation_verifier.schema import (
    CitationRecord,
    CitedAs,
    Claim,
    Exists,
    MatchMethod,
    Priority,
    Resolved,
    Severity,
    SupportsClaim,
    derive_severity,
    record_severity,
)
from citation_verifier.stages import correctness as C


@pytest.fixture
def offline_resolver(monkeypatch):
    monkeypatch.setattr(MultiSourceResolver, "_abstract_top_up", lambda self, c: "")
    return MultiSourceResolver(validate_urls=False)


def _record(cited: CitedAs, **kw) -> CitationRecord:
    return CitationRecord(paper_id="p", claim_id="c", cite_key=kw.pop("cite_key", "k"),
                          claim=Claim(claim_id="c", text=kw.pop("claim", "A claim.")), cited_as=cited, **kw)


def _found(title, authors, year, **kw) -> Resolved:
    return Resolved(source=kw.pop("source", "crossref"), match_method=kw.pop("match_method", MatchMethod.FUZZY_TITLE),
                    match_score=0.9, title=title, authors=authors, year=year, **kw)


# ── titles ─────────────────────────────────────────────────────────────────
def test_titles_that_differ_in_a_number_are_two_works():
    assert numerals("Llama 2: Open foundation and fine-tuned chat models") == ["2"]
    assert not same_title("Qwen2 technical report", "Qwen2.5 technical report")
    assert not same_title("Llama 2: Open foundation and fine-tuned chat models",
                          "Llama: Open and efficient foundation language models")
    assert same_title("GPT-4 technical report", "GPT-4 Technical Report.")


def test_a_title_without_its_main_part_is_the_title_unless_the_whole_is_required():
    # The kept rule: "SafeAgent: A survey of LLMs" and "A survey of LLMs" are one title,
    # since the part before the colon is often dropped.
    assert split_title("SafeAgent: A survey of LLMs") == ("SafeAgent", "A survey of LLMs")
    assert same_title("SafeAgent: A survey of LLMs", "A Survey of LLMs")
    assert not same_title("SafeAgent: A survey of LLMs", "A Survey of LLMs", parts=False)


def test_a_part_title_by_other_people_is_another_work(offline_resolver):
    ref = 'Jane Roe, Rick Moe "SafeAgent: A survey of large language model agents" 2024'
    theirs = Candidate(source="crossref", title="A Survey of Large Language Model Agents",
                       authors=["Wayne Zhao", "Kun Zhou"], year=2024)
    assert offline_resolver._match(ref, [theirs]) is None
    ours = Candidate(source="crossref", title="A Survey of Large Language Model Agents",
                     authors=["Jane Roe", "Rick Moe"], year=2024)
    assert offline_resolver._match(ref, [ours]) is not None


def test_a_reference_that_names_nobody_is_found_only_by_its_own_title(offline_resolver):
    kaplan = Candidate(source="arxiv", title="Scaling Laws for Neural Language Models",
                       authors=["Jared Kaplan", "Sam McCandlish"], year=2020)
    assert offline_resolver._match('"Neural scaling laws for language model agents" 2023', [kaplan]) is None
    assert offline_resolver._match('"Scaling laws for neural language models" 2014', [kaplan]) is None
    assert offline_resolver._match('"Scaling laws for neural language models" 2020', [kaplan]) is not None


def test_the_fuzzy_veto_holds_a_nameless_citation_to_its_title_and_year():
    cited = CitedAs(raw='"Neural scaling laws for language model agents", 2023.',
                    title="Neural scaling laws for language model agents", authors=[], year=2023)
    kaplan = _found("Scaling Laws for Neural Language Models", ["Jared Kaplan"], 2020)
    assert "names no authors" in C._reject_bad_fuzzy_match(cited, kaplan)
    cited = CitedAs(raw='"Scaling laws for neural language models", 2012.',
                    title="Scaling laws for neural language models", authors=[], year=2012)
    assert "from 2020, not 2012" in C._reject_bad_fuzzy_match(cited, kaplan)


def test_a_record_title_inside_the_cited_title_is_not_the_cited_title():
    cited = CitedAs(raw="M. Garcia. Applications of large models in legal document analysis. 2024.",
                    title="Applications of large models in legal document analysis", authors=["M. Garcia"], year=2024)
    assert not C._title_agrees(cited, "Legal Document Analysis")
    # text the parser glued on after a full stop is no part of the title
    cited = CitedAs(raw="A. Vaswani. Attention is all you need. In NeurIPS, 2017.",
                    title="Attention is all you need. In NeurIPS", authors=["A. Vaswani"], year=2017)
    assert C._title_agrees(cited, "Attention Is All You Need")


# ── authors ────────────────────────────────────────────────────────────────
def test_an_author_the_record_lacks_is_reported_even_past_the_end_of_its_list():
    record = ["Ada Lovelace", "Charles Babbage"]
    assert C._author_issues(["Ada Lovelace", "Charles Babbage", "John Doe"], record) == [
        "1 cited author is not on the canonical author list: 'John Doe'"
    ]
    # … unless the record has so many names that its source may have cut the list
    letters = "abcdefghij"
    many = [f"Kim {letters[i // 10].upper()}{letters[i % 10]}son" for i in range(100)]
    assert C._author_issues([*many, "John Doe"], many) == []


def test_a_shortened_author_list_must_say_so():
    record = ["Ada Lovelace", "Charles Babbage", "Mary Somerville"]
    cut = ["A. Lovelace", "C. Babbage"]
    assert C._author_issues(cut, record, raw="A. Lovelace and C. Babbage. Sketch of the engine. 1843.") == [
        "the citation lists the first 2 of the record's 3 authors and does not mark the list as shortened (no 'et al.')"
    ]
    assert C._author_issues(cut, record, raw="A. Lovelace, C. Babbage, et al. Sketch of the engine. 1843.") == []
    assert C._author_issues(cut, record) == []  # the printed reference is not known


# ── identifiers and links ─────────────────────────────────────────────────
class _DoiResolver:
    def __init__(self, answer):
        self.answer = answer

    def doi_record(self, doi):
        return self.answer


def test_a_printed_doi_must_name_the_cited_work():
    cited = CitedAs(raw="A. Vaswani. Attention is all you need. 2017. doi:10.1234/abc",
                    title="Attention is all you need", authors=["Ashish Vaswani"], year=2017, doi="10.1234/abc")
    found = _found("Attention Is All You Need", ["Ashish Vaswani"], 2017, source="arxiv", arxiv_id="1706.03762")
    assert C._doi_issues(cited, found, _DoiResolver(("missing", None))) == [
        "DOI 10.1234/abc is not registered: doi.org does not know it"
    ]
    other = {"title": "Deep residual learning for image recognition", "authors": ["Kaiming He"], "year": 2016}
    assert C._doi_issues(cited, found, _DoiResolver(("found", other))) == [
        "DOI 10.1234/abc names another work: 'Deep residual learning for image recognition' (Kaiming He, 2016)"
    ]
    version = {"title": "Attention is All you Need", "authors": ["Ashish Vaswani"], "year": 2017}
    assert C._doi_issues(cited, found, _DoiResolver(("found", version))) == []
    assert C._doi_issues(cited, found, _DoiResolver(("failed", None))) == []  # no answer, no finding
    cited.doi = "10.48550/arXiv.1706.03762"  # an arXiv DOI is checked as the arXiv id
    assert C._doi_issues(cited, found, _DoiResolver(("missing", None))) == []


def test_doi_lookup_tells_an_unknown_doi_from_a_registry_that_did_not_answer(monkeypatch):
    def http(code):
        def fail(url, retries=None):
            raise urllib.error.HTTPError(url, code, "x", hdrs=None, fp=None)
        return fail

    monkeypatch.setattr(paper_lookup, "_get", http(404))
    assert paper_lookup.lookup_doi("10.1234/none") == ("missing", None)

    def down(url, retries=None):
        if "crossref" in url:
            raise urllib.error.URLError("timed out")
        raise urllib.error.HTTPError(url, 404, "x", hdrs=None, fp=None)

    monkeypatch.setattr(paper_lookup, "_get", down)
    assert paper_lookup.lookup_doi("10.1234/none") == ("failed", None)


def test_an_edited_book_names_its_editors():
    item = {"title": ["The Oxford Handbook of Nonlinear Filtering"], "type": "edited-book",
            "editor": [{"given": "Dan", "family": "Crisan"}, {"given": "Boris", "family": "Rozovskii"}],
            "issued": {"date-parts": [[2011]]}}
    assert paper_lookup._parse_crossref_item(item)["authors"] == ["Dan Crisan", "Boris Rozovskii"]


class _IdResolver:
    def __init__(self, exists):
        self.exists = exists

    def arxiv_records(self, reference):
        return "2501.99999", []

    def arxiv_id_exists(self, arxiv_id):
        return self.exists


def test_an_arxiv_id_that_names_no_paper_is_reported():
    cited = CitedAs(raw="X. Doe. A paper. arXiv:2501.99999, 2025.", title="A paper", authors=["X. Doe"],
                    year=2025, arxiv_id="2501.99999")
    assert C._arxiv_id_issues(cited, None, _IdResolver(False), cited.raw) == [
        "arXiv id 2501.99999 does not exist: arXiv has no paper with that id"
    ]
    assert C._arxiv_id_issues(cited, None, _IdResolver(None), cited.raw) == []  # arXiv did not answer
    assert C._arxiv_id_issues(cited, None, _IdResolver(True), cited.raw) == []  # it exists; the fetch failed


def test_arxiv_says_whether_an_id_exists(monkeypatch):
    def gone(url, retries=None):
        raise urllib.error.HTTPError(url, 404, "x", hdrs=None, fp=None)

    monkeypatch.setattr(paper_lookup, "_get", gone)
    assert paper_lookup.arxiv_id_exists("2501.99999") is False

    def down(url, retries=None):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(paper_lookup, "_get", down)
    assert paper_lookup.arxiv_id_exists("2501.99999") is None
    monkeypatch.setattr(paper_lookup, "_get", lambda url, retries=None: "<html>")
    assert paper_lookup.arxiv_id_exists("1706.03762v7") is True


def test_a_dead_printed_url_is_reported_when_the_work_was_found_elsewhere(monkeypatch):
    import citation_verifier.grounding.url_validate as uv

    cited = CitedAs(raw="J. Doe. A tool. 2024. https://example.org/gone", title="A tool", authors=["J. Doe"],
                    year=2024, url="https://example.org/gone")
    found = _found("A Tool", ["J. Doe"], 2024)
    status = {"s": "dead"}
    monkeypatch.setattr(uv, "validate_citation_url",
                        lambda raw, github_token=None: uv.UrlCheck(url=raw, status=status["s"], http=404))
    assert C._printed_url_issues(cited, found, None) == ["the cited URL does not resolve: https://example.org/gone (HTTP 404)"]
    status["s"] = "blocked"  # a refused address may well exist
    assert C._printed_url_issues(cited, found, None) == []
    status["s"] = "dead"
    cited.url = "https://doi.org/10.1234/abc"  # an identifier is checked as one
    assert C._printed_url_issues(cited, found, None) == []


def test_a_blocked_url_does_not_stop_the_web_search(monkeypatch):
    import citation_verifier.grounding.url_validate as uv
    from citation_verifier.grounding.web_lookup import WebLookup

    monkeypatch.setattr(uv, "validate_citation_url",
                        lambda raw, github_token=None: uv.UrlCheck(url=raw, status="blocked", http=403))
    page = _found("o3 and o4-mini system card", [], 2025, source="web", match_method=MatchMethod.DIRECT_URL,
                  url="https://cdn.openai.com/o3-system-card.pdf")

    class _Web:
        def locate(self, reference, cited):
            return WebLookup("page", resolved=page, urls=[page.url], detail="found by web search: the work's own page")

    class _None:
        sources = ("crossref",)

        def resolve(self, cite_key, reference):
            return None

    rec = _record(CitedAs(raw="OpenAI. o3 and o4-mini system card. 2025.", title="o3 and o4-mini system card",
                          authors=["OpenAI"], year=2025, url="https://openai.com/index/o3-o4-mini-system-card/"))
    out = C.fill_correctness(rec, resolver=_None(), web=_Web())
    assert out.exists == Exists.YES.value and out.resolved.url == page.url


def test_a_page_that_states_no_people_leaves_the_cited_people_unchecked():
    cited = CitedAs(raw="J. Doe. tool. 2024.", title="tool", authors=["J. Doe"], year=2024)
    page = _found("tool", [], None, source="url", match_method=MatchMethod.DIRECT_URL)
    assert C._page_only_issues(cited, page) == [
        "the cited authors and year could not be checked: the work was found only as the cited page, which states none"
    ]
    assert C._page_only_issues(cited, _found("tool", ["J. Doe"], 2024)) == []  # a record, not a page


# ── severity ──────────────────────────────────────────────────────────────
def test_severity_counts_metadata_findings_and_a_complete_search():
    yes, unresolved = Exists.YES, Exists.UNRESOLVED
    supports, inconclusive = SupportsClaim.SUPPORTS, SupportsClaim.INCONCLUSIVE
    must, nice = Priority.OBLIGATORY, Priority.HELPFUL
    assert derive_severity(yes, supports, must) == Severity.OK  # the axes alone: as before
    assert derive_severity(yes, supports, must, metadata_trouble=True) == Severity.MEDIUM
    assert derive_severity(yes, supports, nice, metadata_trouble=True) == Severity.LOW
    assert derive_severity(unresolved, inconclusive, must) == Severity.LOW
    assert derive_severity(unresolved, inconclusive, must, not_found_after_full_search=True) == Severity.MEDIUM
    assert derive_severity(Exists.NO, supports, nice) == Severity.HIGH


def test_record_severity_reads_the_flags_off_a_record():
    rec = _record(CitedAs(raw="ref", title="A title"), exists=Exists.UNRESOLVED,
                  supports_claim=SupportsClaim.INCONCLUSIVE, priority=Priority.OBLIGATORY,
                  metadata_issues=["not found in Crossref, arXiv, DBLP"])
    assert record_severity(rec) == Severity.MEDIUM
    rec.metadata_issues = ["lookup incomplete: Semantic Scholar did not answer"]
    assert record_severity(rec) == Severity.LOW
    rec.metadata_issues = ["url access blocked: HTTP 403 from direct fetch"]
    assert record_severity(rec) == Severity.LOW
    rec = _record(CitedAs(raw="ref", title="A title"), exists=Exists.YES, supports_claim=SupportsClaim.SUPPORTS,
                  priority=Priority.OBLIGATORY, metadata_issues=["year mismatch: cited 2019 vs 2021"])
    assert record_severity(rec) == Severity.MEDIUM


# ── the run itself ────────────────────────────────────────────────────────
def test_a_source_that_failed_is_asked_again_and_an_answer_is_kept():
    calls = []

    def search_crossref(query):
        calls.append(query)
        if len(calls) == 1:
            raise RuntimeError("timed out")
        return [{"source": "crossref", "title": "A title", "authors": ["J. Doe"], "year": 2020}]

    r = MultiSourceResolver(validate_urls=False)
    paper_lookup.reset_failures()
    assert r._fetch(search_crossref, "q") == []
    assert "Crossref" in paper_lookup.failures()  # an error is no answer
    assert len(r._fetch(search_crossref, "q")) == 1
    assert len(r._fetch(search_crossref, "q")) == 1 and len(calls) == 2  # the answer is kept


def test_cached_resolutions_are_keyed_by_the_code_and_the_s2_key():
    from types import SimpleNamespace

    assert resolve_cache.code_fingerprint() in resolve_cache.versioned("v1")
    assert resolve_cache.versioned("v1") != resolve_cache.versioned("v1", "s2key")
    assert MultiSourceResolver(validate_urls=False)._cache_variant() == ""
    keyed = MultiSourceResolver(settings=SimpleNamespace(s2_api_key="x"), validate_urls=False)
    assert keyed._cache_variant() == "s2key"


def test_arxiv_revision_years_are_read_off_the_submission_history():
    page = ("<strong>[v1]</strong> Mon, 12 Jun 2017 17:57:34 UTC (1,102 KB)<br/>"
            "<strong><a href='/abs/1706.03762v6'>[v6]</a></strong> Mon, 24 Jul 2023 08:44:18 UTC")
    assert paper_lookup._ARXIV_HISTORY_RE.findall(page) == [("1", "2017"), ("6", "2023")]


# ── extraction ────────────────────────────────────────────────────────────
def test_a_bib_entry_may_give_its_url_in_howpublished():
    from citation_verifier.extract.latex import parse_bib_text

    refs = parse_bib_text(
        "@misc{easyr1, title={EasyR1}, author={Zheng, Yaowei}, year={2025},"
        " howpublished={\\url{https://github.com/hiyouga/EasyR1}}}"
    )
    assert refs["easyr1"].url == "https://github.com/hiyouga/EasyR1"


def test_a_bbl_line_wrapped_with_a_comment_is_joined():
    from citation_verifier.extract.latex import _parse_bibitems

    bbl = (
        "\\bibitem[Zheng(2025)]{easyr1}\nYaowei Zheng.\n\\newblock EasyR1: An efficient RL training framework.\n"
        "\\newblock \\url{https://github.com/hiyouga/Easy%\n  R1}, 2025.\n"
    )
    assert _parse_bibitems(bbl)["easyr1"].url == "https://github.com/hiyouga/EasyR1"


@pytest.mark.parametrize("text", [
    "Transformers dominate NLP. [12] We study vision models here.",
    "Transformers dominate NLP.[12] We study vision models here.",
])
def test_a_marker_after_the_full_stop_belongs_to_the_sentence_before(text):
    from citation_verifier.extract.sentences import sentence_span

    start, end = sentence_span(text, text.index("[12]"))
    assert text[start:end].startswith("Transformers") and text[start:end].endswith("[12]")


def test_a_printed_author_year_citation_binds_only_its_own_year():
    from citation_verifier.extract.pdf import _bind_author_year

    refs = {"ref-1": CitedAs(authors=["Wang, H."], title="A study of agents", year=2021)}
    assert _bind_author_year("wang2024", refs) is not None  # a bibkey may carry another version's year
    assert _bind_author_year("wang2024", refs, exact_year=True) is None  # "(Wang, 2024)" read off the page


# ── the relevance judge ───────────────────────────────────────────────────
def test_the_judge_is_told_which_work_and_which_marker():
    from citation_verifier.stages import relevance

    rec = _record(CitedAs(raw="ref", title="Attention is all you need", authors=["A. Vaswani", "N. Shazeer"],
                          year=2017), cite_key="ref-12", claim="Transformers dominate NLP [3, 10-14].")
    assert relevance._cited_work(rec) == "A. Vaswani et al., 'Attention is all you need', 2017"
    assert relevance._marker(rec) == "[3, 10-14] (reference 12)"
    rec.claim.text = "Transformers dominate NLP [12]."
    assert relevance._marker(rec) == "[12]"
    rec.cite_key = "vaswani2017"  # a LaTeX key: the claim prints no number for it
    assert relevance._marker(rec) == ""


def test_supports_verdicts_are_escalated_unless_turned_off(monkeypatch):
    from citation_verifier.stages import relevance

    monkeypatch.delenv("ESCALATE_SUPPORTS", raising=False)
    assert relevance._escalate_supports()
    monkeypatch.setenv("ESCALATE_SUPPORTS", "0")
    assert not relevance._escalate_supports()
