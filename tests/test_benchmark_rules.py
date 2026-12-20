"""The rules added after the 2026-12-08 benchmark re-run.

The fixed title rules had replaced a similarity score in the metadata comparison without
carrying over what the score had tolerated, and correct citations came back with title
findings: text the parser glued onto a title, a symbol a record writes in LaTeX, an
index's "(Corresp.)" tag, a plural "s", the title of the version the citation copied. A
record that is not the cited work was taken because its people matched and its title was
close; an organisation on a Crossref record was read as its first author; a retitled
arXiv preprint read as another paper; and a silent Semantic Scholar marked every unfound
reference "lookup incomplete" whatever Crossref and OpenAlex had answered. All offline.
"""

from __future__ import annotations

import pytest

from citation_verifier.grounding import paper_lookup
from citation_verifier.grounding.resolver import MultiSourceResolver
from citation_verifier.grounding.title_match import same_title
from citation_verifier.interfaces import Candidate
from citation_verifier.schema import CitedAs, MatchMethod, Resolved
from citation_verifier.stages import correctness as C

_LOOKUPS = (
    "search_semantic_scholar_match", "search_crossref_by_fields", "search_arxiv_by_title",
    "search_openalex_by_title", "search_openlibrary", "search_openreview", "search_crossref",
    "search_semantic_scholar", "search_openalex", "search_arxiv",
)


@pytest.fixture()
def offline(monkeypatch):
    """Every lookup answers nothing; a test overrides the ones it needs."""
    monkeypatch.setenv("CITATION_VERIFIER_CACHE", "")
    for name in _LOOKUPS:
        monkeypatch.setattr(paper_lookup, name, lambda *a, **k: [])
    monkeypatch.setattr(MultiSourceResolver, "_abstract_top_up", lambda self, c: "")
    return monkeypatch


def _row(source, title, authors, year, abstract=""):
    return {"source": source, "title": title, "authors": authors, "year": year, "venue": "", "type": "",
            "doi": "", "arxiv_id": "", "url": "", "abstract": abstract}


def _found(title, authors, year, **kw) -> Resolved:
    return Resolved(source=kw.pop("source", "crossref"), match_method=MatchMethod.FUZZY_TITLE,
                    match_score=0.9, title=title, authors=authors, year=year, **kw)


# ── titles ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("parsed, record", [
    ("Identification and statistical inference. econ.EM", "Identification and Statistical Inference"),
    ("Online learning and convex optimization. now Publishers Inc", "Online Learning and Convex Optimization"),
    ("Filters with an adaptive number of particles. e-Archivo (Some University)",
     "Filters with an adaptive number of particles"),
    ("Multiple reject thresholds for classification, pp", "Multiple Reject Thresholds for Classification"),
])
def test_text_glued_on_after_the_title_is_no_part_of_it(parsed, record):
    cited = CitedAs(raw=f"A. Roe. {parsed}, 2020.", title=parsed, authors=["A. Roe"], year=2020)
    assert C._title_agrees(cited, record)


def test_only_what_precedes_glued_text_is_the_title():
    # A record whose title is the cited title's END, or a part cut at no full stop, is not it.
    cited = CitedAs(raw="M. Garcia. Applications of large models in legal document analysis. 2024.",
                    title="Applications of large models in legal document analysis", authors=["M. Garcia"])
    assert not C._title_agrees(cited, "Legal Document Analysis")
    cited = CitedAs(raw="A. Roe. Deep learning for graphs, volume 2. 2020.",
                    title="Deep learning for graphs. A survey", authors=["A. Roe"])
    assert not C._title_agrees(cited, "Deep learning")  # one content word is no title


def test_a_symbol_reads_as_its_word_and_an_editorial_tag_is_dropped():
    assert same_title("Bounds via infinity-ESS for particle methods", "Bounds via $\\infty$-ESS for particle methods")
    assert same_title("Bounds via ∞-ESS for particle methods", "Bounds via infinity-ESS for particle methods")
    assert same_title("Performance bounds for the resubstitution estimate",
                      "Performance bounds for the resubstitution estimate (Corresp.)")
    # A tag that names another item is not dropped: an erratum is not the article.
    assert not same_title("Performance bounds for the resubstitution estimate",
                          "Performance bounds for the resubstitution estimate (Erratum)", parts=False)


def test_a_word_and_its_plural_are_one_word():
    assert same_title("Probability inequalities for sum of bounded variables",
                      "Probability Inequalities for Sums of Bounded Variables")
    assert same_title("Training GAN with few samples", "Training GANs with Few Samples")
    assert not same_title("Llama 2 technical reports", "Llama 3 technical report")  # numbers still count


# ── people ───────────────────────────────────────────────────────────────────
def test_an_organisation_on_a_crossref_record_is_no_author():
    item = {"title": ["On a training scheme"], "issued": {"date-parts": [[2019]]},
            "author": [{"name": "Some National Laboratory (SNL), Somewhere (United States)"},
                       {"given": "Ada", "family": "Roe"},
                       {"name": "Some Funding Administration"},
                       {"given": "Ben", "family": "Moe"}]}
    assert paper_lookup._parse_crossref_item(item)["authors"] == ["Ada Roe", "Ben Moe"]


# ── which record is taken ────────────────────────────────────────────────────
_ABSTRACT = ("Selecting the data that show an effect and then measuring the effect on the same data "
             "inflates it. We describe how often this happens in imaging studies, show by simulation "
             "how large the bias can be, and give a procedure that keeps selection and test apart.")
_REF = "Ada Roe, Ben Moe, and Cy Poe. Circular analysis in systems imaging – the dangers of reuse. Some Journal, 2009."


def test_a_similar_title_by_the_same_people_is_another_work(offline):
    # The same people's conference abstract, the same year, under a similar title, is not
    # the cited article: the index with the cited title is the one taken.
    offline.setattr(paper_lookup, "search_crossref_by_fields", lambda *a, **k: [
        _row("crossref", "Circular inference in imaging: The dangers of reuse", ["Ada Roe", "Ben Moe", "Cy Poe"], 2009,
             abstract=_ABSTRACT)])
    offline.setattr(paper_lookup, "search_openalex_by_title", lambda *a, **k: [
        _row("openalex", "Circular analysis in systems imaging: the dangers of reuse", ["Ada Roe", "Ben Moe", "Cy Poe"],
             2009, abstract=_ABSTRACT)])
    found = MultiSourceResolver(validate_urls=False).resolve("roe2009", _REF)
    assert found is not None and found.source == "openalex" and found.year == 2009


def test_a_similar_title_is_not_taken_when_no_index_has_the_cited_one(offline):
    # Similar is not same, whoever wrote it: with no record of the cited title the
    # reference is unresolved, not matched to the closest title.
    offline.setattr(paper_lookup, "search_crossref_by_fields", lambda *a, **k: [
        _row("crossref", "Circular inference in imaging: The dangers of reuse", ["Ada Roe", "Ben Moe", "Cy Poe"], 2009,
             abstract=_ABSTRACT)])
    assert MultiSourceResolver(validate_urls=False).resolve("roe2009", _REF) is None


# ── a silent Semantic Scholar ────────────────────────────────────────────────
def _after_a_lookup(hosts, asked) -> MultiSourceResolver:
    r = MultiSourceResolver(validate_urls=False)
    r._failed.hosts = list(hosts)
    r._failed.asked = list(asked)
    return r


def test_semantic_scholar_is_covered_when_crossref_and_openalex_answered():
    r = _after_a_lookup(["api.semanticscholar.org"], ["Semantic Scholar", "Crossref", "OpenAlex", "arXiv"])
    assert r.failed_sources() == [] and r.covered_sources() == ["Semantic Scholar"]
    note = C._unresolved_note(r)
    assert note.startswith("could not retrieve a confident match")
    assert "Semantic Scholar did not respond; Crossref and OpenAlex, which hold its records, did" in note


@pytest.mark.parametrize("hosts, asked, silent", [
    # OpenAlex did not answer either: nothing covers Semantic Scholar.
    (["api.semanticscholar.org", "api.openalex.org"], ["Semantic Scholar", "Crossref", "OpenAlex"],
     ["Semantic Scholar", "OpenAlex"]),
    # OpenAlex was never asked.
    (["api.semanticscholar.org"], ["Semantic Scholar", "Crossref"], ["Semantic Scholar"]),
    # Only Semantic Scholar is covered: a silent arXiv still leaves the search incomplete.
    (["export.arxiv.org"], ["Semantic Scholar", "Crossref", "OpenAlex", "arXiv"], ["arXiv"]),
])
def test_any_other_silence_leaves_the_lookup_incomplete(hosts, asked, silent):
    r = _after_a_lookup(hosts, asked)
    assert r.failed_sources() == silent
    assert C._unresolved_note(r).startswith("lookup incomplete")


# ── versions ─────────────────────────────────────────────────────────────────
class _Versions:
    """A resolver whose indexes hold the preprint under the title a citation copied."""

    def __init__(self, preprint_title):
        self.preprint_title = preprint_title

    def arxiv_versions(self, resolved):
        return []

    def other_records(self, resolved, title=None):
        if title and same_title(title, self.preprint_title, parts=False):
            return [{"source": "arxiv", "title": self.preprint_title, "authors": resolved.authors,
                     "year": 2011, "venue": "arXiv", "doi": ""}]
        return []


def test_a_title_another_version_carries_is_the_cited_title():
    cited = CitedAs(raw="A. Roe and B. Moe. Error bounds for particle filters in high dimensions. 2011.",
                    title="Error bounds for particle filters in high dimensions", authors=["A. Roe", "B. Moe"],
                    year=2011)
    journal = _found("Error Bounds for Particle Filter Samplers in High Dimensions", ["A. Roe", "B. Moe"], 2014)
    issues = ["title mismatch: cited 'Error bounds for particle filters…' vs 'Error Bounds for Particle Filter…'"]
    kept, notes = C._against_other_versions(cited, journal, issues, _Versions(cited.title))
    assert kept == [] and "title is as cited in the arxiv record" in notes[0].quote
    kept, _ = C._against_other_versions(cited, journal, issues, _Versions("Some other title entirely"))
    assert kept == issues


class _Retitled:
    """arXiv's record of the printed id: the cited first author, a newer title."""

    def __init__(self, history):
        self.history = history

    def arxiv_records(self, reference):
        return "2501.00001", [Candidate(source="arxiv", title="A Stable Method for Policy Optimization",
                                        authors=["Jian Hu"], year=2025, arxiv_id="2501.00001")]

    def arxiv_versions_by_id(self, arxiv_id):
        return self.history


def test_an_arxiv_id_retitled_after_it_was_cited_is_the_cited_paper():
    cited = CitedAs(raw="Jian Hu. A simple approach for aligning models. arXiv:2501.00001, 2025.",
                    title="A simple approach for aligning models", authors=["Jian Hu"], year=2025,
                    arxiv_id="2501.00001")
    v1 = {"version": 1, "title": "A Simple Approach for Aligning Models", "authors": ["Jian Hu"]}
    v2 = {"version": 2, "title": "A Stable Method for Policy Optimization", "authors": ["Jian Hu"]}
    assert C._arxiv_id_issues(cited, None, _Retitled([v1, v2]), cited.raw) == []
    # No version had the cited title: the id stays reported as the author's other paper.
    out = C._arxiv_id_issues(cited, None, _Retitled([v2]), cited.raw)
    assert out and "a paper by the cited first author under another title" in out[0]


def test_a_work_indexed_under_its_main_title_alone_is_found_by_it(offline):
    """The record has the main title only; the whole cited title finds nothing."""
    asked = []

    def openalex(query, *a, **k):
        asked.append(query)
        if query == "Regularization Matters in Policy Optimization":
            return [_row("openalex", "Regularization Matters in Policy Optimization",
                         ["Zhuang Liu", "Xuanlin Li"], 2019)]
        return []

    offline.setattr(paper_lookup, "search_openalex_by_title", openalex)
    ref = ("Zhuang Liu, Xuanlin Li, Bingyi Kang, Trevor Darrell. Regularization Matters in Policy "
           "Optimization - An Empirical Study on Continuous Control. ICLR 2021.")
    found = MultiSourceResolver(validate_urls=False).resolve("k", ref)
    assert found is not None and found.title == "Regularization Matters in Policy Optimization"
    assert asked[-1] == "Regularization Matters in Policy Optimization"
    # by another first author, the main title alone is another work
    other = ("Wei Zhang, Ada Roe. Regularization Matters in Policy Optimization - An Empirical Study "
             "on Continuous Control. ICLR 2021.")
    assert MultiSourceResolver(validate_urls=False).resolve("k", other) is None
