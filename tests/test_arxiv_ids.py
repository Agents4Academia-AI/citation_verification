"""arXiv ids a citation prints: old-style numbers without their archive, and ids that name
another paper than the one cited.

An old-style id is "archive/YYMMNNN"; a bibliography that drops the archive
("arXiv:0507025") prints a number that every archive used. It was not read as an id at
all, and — read or not — an id whose record is another paper was never reported: the
resolver set it aside and found the work by its title.
"""

from __future__ import annotations

from dataclasses import replace

from citation_verifier.extract import latex, pdf
from citation_verifier.grounding import paper_lookup
from citation_verifier.grounding.resolver import (
    MultiSourceResolver,
    _extract_arxiv_id,
    _same_arxiv_id,
)
from citation_verifier.interfaces import Candidate
from citation_verifier.schema import CitationRecord, CitedAs, Claim, MatchMethod, Resolved
from citation_verifier.stages.correctness import fill_correctness

_HU = (
    "Xiao-Li Hu, Thomas B. Schon, and Lennart Ljung. A general convergence result for "
    "particle filtering. arXiv preprint arXiv:0507025,2005."
)


# ── reading the id ─────────────────────────────────────────────────────────
def test_an_old_style_number_without_its_archive_is_read_as_an_arxiv_id():
    assert pdf._parse_ref_entry(_HU).arxiv_id == "0507025"
    assert latex._ARXIV_IN_TEXT.search(_HU).group(1) == "0507025"
    assert _extract_arxiv_id(_HU) == "0507025"
    assert latex._bib_arxiv_id({"journal": "arXiv preprint arXiv:0507025"}) == "0507025"
    # the class a .bib entry gives is the archive
    assert latex._bib_arxiv_id({"eprint": "0507025", "primaryclass": "cs.LG"}) == "cs/0507025"


def test_a_number_outside_the_old_scheme_is_no_arxiv_id():
    for text in ("arXiv:1234567", "arXiv:0713001", "arXiv:0507025.5"):  # month 13, 2012, a dot
        assert _extract_arxiv_id(text) == ""
        assert pdf._ARXIV_RE.search(text) is None


def test_an_arxiv_record_keeps_the_archive_of_its_id():
    assert paper_lookup._arxiv_id_of_url("http://arxiv.org/abs/cs/0507025v1") == "cs/0507025v1"
    assert paper_lookup._arxiv_id_of_url("http://arxiv.org/abs/1706.03762v7") == "1706.03762v7"


def test_ids_compare_with_the_archive_only_when_the_citation_gives_it():
    assert _same_arxiv_id("0507025", "cs/0507025v1")
    assert _same_arxiv_id("cs/0507025", "cs/0507025v2")
    assert not _same_arxiv_id("cs/0507025", "math/0507025v1")
    assert not _same_arxiv_id("0507025", "math/0507026v1")
    assert _same_arxiv_id("solv-int/9701001", "solv-int/9701001v1")  # a "v" in the archive


# ── looking it up ──────────────────────────────────────────────────────────
_FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry><id>http://arxiv.org/abs/cs/0507025v1</id>
    <title>Comparison of Resampling Schemes for Particle Filtering</title>
    <published>2005-07-08T15:14:51Z</published><summary>Resampling approaches compared.</summary>
    <author><name>Randal Douc</name></author><author><name>Olivier Cappe</name></author></entry>
  <entry><id>http://arxiv.org/abs/math/0507025v2</id>
    <title>On the cohomology of some moduli spaces</title>
    <published>2005-07-01T00:00:00Z</published><summary>Topology.</summary>
    <author><name>A. Topologist</name></author></entry>
</feed>"""


def test_a_bare_number_is_looked_up_in_every_old_archive(monkeypatch):
    asked = []
    monkeypatch.setattr(paper_lookup, "_get", lambda url, **kw: asked.append(url) or _FEED.encode())
    rows = paper_lookup.fetch_arxiv_by_number("0507025v1")
    assert [r["arxiv_id"] for r in rows] == ["cs/0507025v1", "math/0507025v2"]
    assert len(asked) == 1 and "cs/0507025" in asked[0] and "quant-ph/0507025" in asked[0]
    assert paper_lookup.fetch_arxiv_by_number("2101.00001") == []


def _arxiv_candidates():
    return [
        Candidate(source="arxiv", title="Comparison of Resampling Schemes for Particle Filtering",
                  authors=["Randal Douc", "Olivier Cappe", "Eric Moulines"], year=2005,
                  arxiv_id="cs/0507025v1", abstract="Resampling approaches compared."),
        Candidate(source="arxiv", title="On the cohomology of some moduli spaces",
                  authors=["A. Topologist"], year=2005, arxiv_id="math/0507025v2"),
    ]


def test_the_title_picks_the_archive_of_a_bare_number(monkeypatch):
    monkeypatch.setattr(MultiSourceResolver, "_abstract_top_up", lambda self, c: "")  # offline
    r = MultiSourceResolver(validate_urls=False)
    ref = "Randal Douc, Olivier Cappe. Comparison of resampling schemes for particle filtering. arXiv:0507025, 2005."
    found = r._match(ref, _arxiv_candidates())
    assert found is not None and found.match_method == MatchMethod.ARXIV
    assert found.arxiv_id == "cs/0507025v1"
    # a number none of whose papers has the cited title matches nothing by id
    assert r._match(_HU, _arxiv_candidates()) is None


# ── reporting it ───────────────────────────────────────────────────────────
_JOURNAL = Resolved(
    source="s2", match_method=MatchMethod.FUZZY_TITLE, match_score=1.0,
    title="A General Convergence Result for Particle Filtering",
    authors=["Xiao-Li Hu", "Thomas Bo Schön", "L. Ljung"], year=2011,
    venue="IEEE Transactions on Signal Processing", doi="10.1109/tsp.2011.2135349",
)


class _Resolver:
    """Resolves by title to ``resolved``; the id names ``records``."""

    def __init__(self, resolved, records, cited_id="0507025"):
        self.resolved, self.records, self.cited_id = resolved, records, cited_id

    def resolve(self, cite_key, reference):
        return self.resolved

    def arxiv_records(self, reference):
        return (self.cited_id, self.records) if "arXiv:" in reference else ("", [])


def _record(raw=_HU, title="A general convergence result for particle filtering",
            authors=("Xiao-Li Hu", "Thomas B. Schon", "Lennart Ljung"), arxiv_id="0507025"):
    return CitationRecord(
        paper_id="p", claim_id="c", cite_key="hu2005",
        claim=Claim(claim_id="c", text="Residual and stratified resampling beat multinomial."),
        cited_as=CitedAs(raw=raw, title=title, authors=list(authors), year=2005, arxiv_id=arxiv_id),
    )


def _id_issues(rec):
    return [i for i in rec.metadata_issues if i.startswith("arXiv id")]


def test_an_id_naming_another_paper_is_reported():
    rec = fill_correctness(_record(), resolver=_Resolver(_JOURNAL, _arxiv_candidates()))
    assert rec.exists == "yes"
    (issue,) = _id_issues(rec)
    assert "lacks its archive prefix" in issue and "no paper with that number is the cited work" in issue
    assert "arXiv:cs/0507025 'Comparison of Resampling Schemes" in issue and "(Douc et al., 2005)" in issue
    # a full id that is another paper's
    other = [replace(_arxiv_candidates()[0], arxiv_id="2101.00001v1")]
    rec = fill_correctness(_record(arxiv_id="2101.00001"), resolver=_Resolver(_JOURNAL, other, "2101.00001"))
    assert _id_issues(rec) == [
        "arXiv id 2101.00001 names another paper: arXiv:2101.00001 "
        "'Comparison of Resampling Schemes for Particle Filtering' (Douc et al., 2005)"
    ]


def test_an_id_of_the_cited_work_is_no_finding():
    preprint = Candidate(source="arxiv", title="A general convergence result for particle filtering",
                         authors=["Xiao-Li Hu", "Thomas B. Schon"], year=2005, arxiv_id="1106.1234v1")
    rec = fill_correctness(_record(arxiv_id="1106.1234"), resolver=_Resolver(_JOURNAL, [preprint], "1106.1234"))
    assert _id_issues(rec) == []
    # retitled between preprint and journal: the same work when the record found by the
    # title is that arXiv paper (it carries the id) …
    retitled = replace(preprint, title="Convergence of particle filters for unbounded functions")
    linked = _JOURNAL.model_copy(update={"arxiv_id": "1106.1234"})
    rec = fill_correctness(_record(arxiv_id="1106.1234"), resolver=_Resolver(linked, [retitled], "1106.1234"))
    assert _id_issues(rec) == []
    # … and otherwise the record cannot tell a retitling from another paper of the author
    rec = fill_correctness(_record(arxiv_id="1106.1234"), resolver=_Resolver(_JOURNAL, [retitled], "1106.1234"))
    assert [i.split(":")[0] for i in _id_issues(rec)] == [
        "arXiv id 1106.1234 is a paper by the cited first author under another title"]
    # a namesake with the cited surname and no other cited person is someone else
    wang = replace(preprint, title="Another paper entirely", authors=["Xiaolong Wang", "Abhinav Gupta"])
    rec = fill_correctness(_record(arxiv_id="1106.1234", authors=("Wei Wang", "Kaiming He")),
                           resolver=_Resolver(_JOURNAL, [wang], "1106.1234"))
    assert [i.split(":")[0] for i in _id_issues(rec)] == ["arXiv id 1106.1234 names another paper"]
    # a bare number whose cs paper is the cited one: only the missing archive is reported
    douc = _record(raw="Randal Douc, Olivier Cappe. Comparison of resampling schemes for particle filtering. arXiv:0507025, 2005.",
                   title="Comparison of resampling schemes for particle filtering", authors=("Randal Douc", "Olivier Cappe"))
    found = Resolved(source="arxiv", match_method=MatchMethod.ARXIV, match_score=1.0,
                     title="Comparison of Resampling Schemes for Particle Filtering",
                     authors=["Randal Douc", "Olivier Cappe"], year=2005, arxiv_id="cs/0507025v1")
    rec = fill_correctness(douc, resolver=_Resolver(found, _arxiv_candidates()))
    assert _id_issues(rec) == ["arXiv id 0507025 lacks its archive prefix: arXiv:cs/0507025"]


def test_without_a_parsed_title_the_reference_as_printed_is_compared():
    # an author field the parser could not read leaves no title and no authors
    raw = ("[Author(s) not resolvable from retrieved metadata]. A comparison of resampling schemes "
           "for particle filtering. arXiv preprint arXiv:2101.00001, 2005.")
    record = [replace(_arxiv_candidates()[0], arxiv_id="2101.00001v1")]
    rec = fill_correctness(_record(raw=raw, title=None, authors=(), arxiv_id="2101.00001"),
                           resolver=_Resolver(None, record, "2101.00001"))
    assert _id_issues(rec) == []
    other = [replace(record[0], title="On the cohomology of some moduli spaces")]
    rec = fill_correctness(_record(raw=raw, title=None, authors=(), arxiv_id="2101.00001"),
                           resolver=_Resolver(None, other, "2101.00001"))
    assert [i.split(":")[0] for i in _id_issues(rec)] == ["arXiv id 2101.00001 names another paper"]


def test_an_unresolved_reference_whose_id_is_its_first_authors_paper_under_another_title():
    # the given name differs, the surname (with its particle) is the cited one
    record = [Candidate(source="arxiv", title="On the complexity of standard and waste-free SMC samplers",
                        authors=["Yvann Le Fay", "Nicolas Chopin"], year=2026, arxiv_id="2604.03352v1")]
    raw = "Guillaume Le Fay, Nicolas Chopin. Finite-sample complexity of sequential Monte Carlo methods. arXiv:2604.03352, 2025."
    rec = fill_correctness(
        _record(raw=raw, title="Finite-sample complexity of sequential Monte Carlo methods",
                authors=("Guillaume Le Fay", "Nicolas Chopin"), arxiv_id="2604.03352"),
        resolver=_Resolver(None, record, "2604.03352"),
    )
    assert _id_issues(rec) == [
        "arXiv id 2604.03352 is a paper by the cited first author under another title: arXiv:2604.03352 "
        "'On the complexity of standard and waste-free SMC samplers' (Le Fay et al., 2026)"
    ]


def test_no_finding_without_an_answer_from_arxiv():
    rec = fill_correctness(_record(), resolver=_Resolver(_JOURNAL, []))
    assert _id_issues(rec) == []

    class _Plain:  # a resolver without the lookup
        def resolve(self, cite_key, reference):
            return _JOURNAL

    assert _id_issues(fill_correctness(_record(), resolver=_Plain())) == []
