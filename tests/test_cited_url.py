"""The URL a citation prints is read, not trusted.

An address that answers proves only that something is there. The work is the index
record behind an identifier in the URL, or the page when the page shows the cited title;
its authors and year are what the record or the page states, never the citation's own.
"""

from __future__ import annotations

import pytest

import citation_verifier.grounding.url_validate as uv
import citation_verifier.grounding.web_lookup as wl
from citation_verifier.grounding import paper_lookup
from citation_verifier.grounding.resolver import MultiSourceResolver
from citation_verifier.schema import CitationRecord, CitedAs, Claim, Exists, MatchMethod, Resolved
from citation_verifier.stages import correctness as C


def _record(title, authors, year, url, raw=None):
    return CitationRecord(
        paper_id="p", claim_id="c", cite_key="k", claim=Claim(claim_id="c", text="A claim."),
        cited_as=CitedAs(raw=raw or f"{', '.join(authors)}. {title}. {year}. {url}",
                         title=title, authors=authors, year=year, url=url),
    )


class _Resolver:
    """No index record; matches candidates by the resolver's own rules."""

    sources = ("crossref",)

    def __init__(self, resolved=None):
        self.resolved = resolved
        self._real = MultiSourceResolver(validate_urls=False)

    def resolve(self, cite_key, reference):
        return self.resolved

    def _match(self, reference, candidates):
        return self._real._match(reference, candidates)


@pytest.fixture
def live(monkeypatch):
    """Every cited URL answers 200; ``pages`` holds what each one serves."""
    pages: dict[str, str] = {}
    monkeypatch.setattr(uv, "validate_citation_url",
                        lambda raw, github_token=None: uv.UrlCheck(url=raw, status="live", http=200, method="fetch"))
    monkeypatch.setattr(wl, "_fetch_page", lambda url: pages.get(url, ""))
    monkeypatch.setattr(paper_lookup, "fetch_crossref_by_doi", lambda doi: [])
    return pages


def _exists(rec):
    return getattr(rec.exists, "value", rec.exists)


def test_a_live_page_that_shows_another_title_verifies_nothing(live):
    live["https://example.com"] = "<html><title>Example Domain</title><h1>Example Domain</h1></html>"
    rec = C.fill_correctness(
        _record("A cautionary tale for deep learning in climate science", ["MIT Climate Group"], 2019,
                "https://example.com"),
        resolver=_Resolver(),
    )
    assert _exists(rec) == Exists.UNRESOLVED.value
    assert any("does not show the cited title (the page reads 'Example Domain')" in m for m in rec.metadata_issues)


def test_a_page_that_cannot_be_read_verifies_nothing(live):
    # A script-rendered page ("JavaScript is disabled") shows no title at all.
    live["https://ieeexplore.ieee.org/document/307123"] = "<html><body>JavaScript is disabled</body></html>"
    rec = C.fill_correctness(
        _record("Deep learning techniques for avatar-based interaction", ["John Smith"], 2021,
                "https://ieeexplore.ieee.org/document/307123"),
        resolver=_Resolver(),
    )
    assert _exists(rec) == Exists.UNRESOLVED.value
    assert any("no title could be read" in m for m in rec.metadata_issues)


def test_a_page_with_the_cited_title_is_the_work_and_its_tags_name_the_authors(live):
    live["https://jmlr.org/v5/a.html"] = (
        '<meta name="citation_title" content="No Unbiased Estimator of the Variance of K-Fold Cross-Validation">'
        '<meta name="citation_author" content="Bengio, Yoshua"><meta name="citation_author" content="Grandvalet, Yves">'
        '<meta name="citation_publication_date" content="2004">'
    )
    title = "No unbiased estimator of the variance of k-fold cross-validation"
    ok = C.fill_correctness(_record(title, ["Yoshua Bengio", "Yves Grandvalet"], 2004, "https://jmlr.org/v5/a.html"),
                            resolver=_Resolver())
    assert _exists(ok) == Exists.YES.value and not ok.metadata_issues
    assert ok.resolved.authors == ["Bengio, Yoshua", "Grandvalet, Yves"] and ok.resolved.year == 2004
    # Invented authors on the real page: the page's authors, not the citation's, are the record.
    bad = C.fill_correctness(_record(title, ["John Doe", "Jane Roe"], 2004, "https://jmlr.org/v5/a.html"),
                             resolver=_Resolver())
    assert _exists(bad) == Exists.YES.value
    assert any(m.startswith("first-author mismatch") for m in bad.metadata_issues)


def test_a_site_name_beside_the_title_and_a_pdf_first_page(live):
    live["https://deepmind.google/blog/genie-2"] = (
        "<title>Genie 2: A large-scale foundation world model — Google DeepMind</title>")
    rec = C.fill_correctness(
        _record("Genie 2: A large-scale foundation world model", ["J Parker-Holder"], 2024,
                "https://deepmind.google/blog/genie-2"),
        resolver=_Resolver(),
    )
    assert _exists(rec) == Exists.YES.value
    assert "states no authors" in " ".join(e.quote for e in rec.evidence)
    live["https://proc.example.org/p.pdf"] = "\x0cCausal Interpretation of Self-Attention in Pre-Trained Transformers Raanan Y. Rohekar Intel Labs"
    pdf = C.fill_correctness(
        _record("Causal interpretation of self-attention in pre-trained transformers", ["Raanan Rohekar"], 2023,
                "https://proc.example.org/p.pdf"),
        resolver=_Resolver(),
    )
    assert _exists(pdf) == Exists.YES.value


def test_a_repository_is_the_work_its_name_names():
    easy = {"titles": ["GitHub - hiyouga/EasyR1"], "headings": [],
            "description": "EasyR1: An Efficient, Scalable, Multi-Modality RL Training Framework based on veRL"}
    assert wl._title_shown("EasyR1: An efficient, scalable, multi-modality RL training framework", easy,
                           "https://github.com/hiyouga/EasyR1")
    assert wl._title_shown("Langchain, October 2022", None, "https://github.com/langchain-ai/langchain")
    assert not wl._title_shown("Deep learning for avatars", None, "https://github.com/someone/avatars")


def test_a_repository_name_vouches_for_no_subtitle():
    # The repository's name is the cited title's main part; the subtitle is invented, and
    # nothing on the page shows it.
    page = {"titles": ["GitHub - langchain-ai/langchain: Build context-aware reasoning applications"],
            "headings": ["LangChain"], "description": "Build context-aware reasoning applications"}
    url = "https://github.com/langchain-ai/langchain"
    assert not wl._title_shown("LangChain: Verified long-horizon memory for autonomous agents", page, url)
    assert not wl._title_shown("EasyR1: An efficient, scalable, multi-modality RL training framework", None,
                               "https://github.com/hiyouga/EasyR1")
    assert wl._title_shown("LangChain: Build context-aware reasoning applications", page, url)


def test_an_identifier_that_names_another_work(live, monkeypatch):
    monkeypatch.setattr(paper_lookup, "fetch_crossref_by_doi", lambda doi: [{
        "source": "crossref", "title": "Text Detoxification using Large Pre-trained Neural Models",
        "authors": ["David Dale", "Anton Voronov"], "year": 2021, "doi": doi,
    }])
    rec = C.fill_correctness(
        _record("Key point analysis via contrastive learning and extractive argument summarization",
                ["Roy Bar-Haim", "Michal Jacovi"], 2021, "https://doi.org/10.18653/v1/2021.emnlp-main.629"),
        resolver=_Resolver(),
    )
    assert _exists(rec) == Exists.UNRESOLVED.value
    assert any("leads to another work: 'Text Detoxification" in m for m in rec.metadata_issues)


def test_a_link_in_the_citation_does_not_veto_the_record_with_its_title():
    cited = CitedAs(raw="x", title="Sparse autoencoders can interpret randomly initialized transformers",
                    authors=["Robert Huben", "Logan Riggs"], year=2025, url="https://arxiv.org/abs/2501.17727")
    record = Resolved(source="s2", match_method=MatchMethod.FUZZY_TITLE, match_score=1.0,
                      title="Sparse Autoencoders Can Interpret Randomly Initialized Transformers",
                      authors=["Thomas Heap", "Tim Lawson", "Lucy Farnik", "Laurence Aitchison"], year=2025)
    assert C._reject_bad_fuzzy_match(cited, record) is None
