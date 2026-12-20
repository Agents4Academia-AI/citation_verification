"""A bracketed note printed where a reference's authors belong ("[Anonymous]. Title. …").

Square brackets mark what the work does not carry. Read as a name, such a note was
compared with the record's first author and reported as a mismatch; where the parser then
found no title, the resolver took the note for the title and rejected the record of the
cited work, leaving the reference unresolved.
"""

from __future__ import annotations

from citation_verifier.bibnotes import author_note, without_author_note
from citation_verifier.extract import latex, pdf
from citation_verifier.grounding.resolver import MultiSourceResolver, _likely_title
from citation_verifier.interfaces import Candidate
from citation_verifier.schema import CitationRecord, CitedAs, Claim, MatchMethod, Resolved
from citation_verifier.stages.correctness import fill_correctness

_NOTE = "[Author(s) not resolvable from retrieved metadata]"
_NS = f"{_NOTE}. Unbiased and consistent nested sampling via sequential Monte Carlo. arXiv preprint arXiv:1805.03924,2018."
_TITLE = "Unbiased and consistent nested sampling via sequential Monte Carlo"


def test_a_bracketed_note_closing_the_author_sentence_is_one():
    assert author_note(_NS) == _NOTE
    assert without_author_note(_NS).startswith("Unbiased and consistent")
    assert author_note("[Anonymous]. A title. 2020.") == "[Anonymous]"
    # labels printed before the names are not notes
    for label in ("[ABC+20] A. Author, B. Author. Title.", "[12] Smith J. Title.",
                  "[Vaswani et al., 2017] Ashish Vaswani. Attention is all you need."):
        assert author_note(label) == ""
        assert without_author_note(label) == label


def test_the_pdf_parser_reads_no_authors_and_the_title_after_the_note():
    c = pdf._parse_ref_entry(_NS)
    assert c.authors == [] and c.title == _TITLE
    assert c.arxiv_id == "1805.03924"
    # "[… from retrieved metadata]" is no access note: the year after it stays
    assert c.year == 2018
    c = pdf._parse_ref_entry(f"{_NOTE}. Adapting sample size in particle filters through KLD-resampling. arXiv preprint arXiv:1306.3172,2013.")
    assert c.authors == [] and c.title == "Adapting sample size in particle filters through KLD-resampling"


def test_the_latex_parser_reads_no_authors_from_the_note():
    assert latex.split_author_block(f"{_NOTE}.") == []
    tex = (
        "\\begin{thebibliography}{1}\n\\bibitem[Anon.(2018)]{nssmc2018}\n"
        f"{_NOTE}.\n\\newblock {_TITLE}.\n\\newblock \\emph{{arXiv preprint arXiv:1805.03924}}, 2018.\n"
        "\\end{thebibliography}\n"
    )
    c = latex._parse_bibitems(tex)["nssmc2018"]
    assert c.authors == [] and c.title == _TITLE


def test_the_resolver_takes_neither_title_nor_author_from_the_note(monkeypatch):
    monkeypatch.setattr(MultiSourceResolver, "_abstract_top_up", lambda self, c: "")  # offline
    assert _likely_title(_NS) == _TITLE
    record = Candidate(source="arxiv", title="Unbiased and Consistent Nested Sampling via Sequential Monte Carlo",
                       authors=["Robert Salomone", "Leah F. South"], year=2018, arxiv_id="1805.03924v8")
    found = MultiSourceResolver(validate_urls=False)._match(_NS, [record])
    assert found is not None and found.match_method == MatchMethod.ARXIV


class _Resolver:
    def __init__(self, resolved):
        self.resolved = resolved

    def resolve(self, cite_key, reference):
        return self.resolved


def _record(authors):
    return CitationRecord(
        paper_id="p", claim_id="c", cite_key="nssmc2018",
        claim=Claim(claim_id="c", text="NS-SMC gives unbiased evidence estimates."),
        cited_as=CitedAs(raw=_NS, title=_TITLE, authors=authors, year=2018, arxiv_id="1805.03924"),
    )


_FOUND = Resolved(source="arxiv", match_method=MatchMethod.ARXIV, match_score=1.0,
                  title="Unbiased and Consistent Nested Sampling via Sequential Monte Carlo",
                  authors=["Robert Salomone", "Leah F. South"], year=2018, arxiv_id="1805.03924v8")


def test_the_note_is_reported_as_missing_authors_not_as_a_wrong_first_author():
    for authors in ([], [_NOTE]):  # parsed as no authors, or the note kept as a name
        rec = fill_correctness(_record(authors), resolver=_Resolver(_FOUND))
        assert rec.exists == "yes"
        assert not [i for i in rec.metadata_issues if i.startswith("first-author")]
        # The people to name are the record's: the finding says who they are.
    assert (f"the citation names no authors: it prints '{_NOTE}' in their place; "
            "the record lists Robert Salomone and Leah F. South") in rec.metadata_issues
