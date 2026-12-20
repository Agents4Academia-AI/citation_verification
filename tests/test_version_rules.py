"""A citation is held against the version of the work it cites, and read as printed.

Each rule here answers a false finding seen on machine-written papers:

* the reference parser read a particle surname, an editors mark, a venue run on after a
  "?", an entry that opens with its title, and an unbracketed "no authors" sentence as
  names or titles they are not, and two entries that share no margin as one;
* the record served is one version of the work — the latest arXiv revision, an index's
  copy of it, the journal article — and the citation may be of another: an earlier
  revision's author order or title, arXiv's own spelling of a name, the preprint's year;
* the record's own link (an index's placeholder DOI) is no part of the citation.
"""

from __future__ import annotations

from citation_verifier.bibnotes import author_note, without_author_note
from citation_verifier.extract import pdf
from citation_verifier.grounding import paper_lookup
from citation_verifier.grounding import resolver as R
from citation_verifier.grounding.names import same_person
from citation_verifier.interfaces import Candidate
from citation_verifier.schema import CitationRecord, CitedAs, Claim, Resolved
from citation_verifier.stages import correctness as C

# ── the reference parser ───────────────────────────────────────


def test_a_particle_surname_does_not_end_the_author_list():
    c = pdf._parse_ref_entry(
        "Michel Caffarel, P. Del Moral, and Luc de Montella. On the mathematical foundations of "
        "diffusion monte carlo. Journal of Mathematics and Physics, 2024."
    )
    assert c.authors == ["Michel Caffarel", "P. Del Moral", "Luc de Montella"]
    assert c.title == "On the mathematical foundations of diffusion monte carlo"


def test_an_editors_mark_ends_the_author_list():
    c = pdf._parse_ref_entry(
        "Arnaud Doucet, Nando de Freitas, and Neil Gordon (eds.). Sequential Monte Carlo Methods "
        "in Practice. Springer, 2001."
    )
    assert c.authors == ["Arnaud Doucet", "Nando de Freitas", "Neil Gordon"]
    assert c.title == "Sequential Monte Carlo Methods in Practice"


def test_a_venue_after_a_question_mark_is_no_part_of_the_title():
    c = pdf._parse_ref_entry(
        "Rafael Muller, Simon Kornblith, and Geoffrey Hinton. When does label smoothing help? "
        "Advances in Neural Information Processing Systems (NeurIPS), 2019."
    )
    assert c.title == "When does label smoothing help?"


def test_a_subtitle_after_a_question_mark_stays():
    assert pdf._without_venue_after_question("Is review random? Evidence from NeurIPS 2014") == (
        "Is review random? Evidence from NeurIPS 2014"
    )


def test_an_entry_that_opens_with_its_title_names_nobody():
    for raw, title in (
        ("Proper scoring rules and Bregman divergences. arXiv preprint arXiv:1502.01178,2015.",
         "Proper scoring rules and Bregman divergences"),
        ("Beyond Tsybakov: model margin noise and H-consistency bounds. arXiv preprint arXiv:2511.15816,2025.",
         "Beyond Tsybakov: model margin noise and H-consistency bounds"),
        ("Evaluating posterior probabilities: Decision theory, proper scoring rules, and calibration. "
         "arXiv preprint arXiv:2408.02841,2024.",
         "Evaluating posterior probabilities: Decision theory, proper scoring rules, and calibration"),
        ("Likelihood-ratio calibration using prior-weighted proper scoring rules. arXiv preprint "
         "arXiv:1307.7981,2013.",
         "Likelihood-ratio calibration using prior-weighted proper scoring rules"),
    ):
        c = pdf._parse_ref_entry(raw)
        assert c.authors == [] and c.title == title, raw


def test_names_with_particles_and_initials_still_read_as_names():
    assert pdf._could_be_names("M. Jadeja and N. Varia,")
    assert pdf._could_be_names("Luc de Montella")
    assert pdf._could_be_names("yelong shen")  # a list in lower case is left as read
    assert not pdf._could_be_names("Proper scoring rules and")
    assert not pdf._could_be_names("Evaluating posterior probabilities:")


def test_an_unbracketed_no_authors_sentence_is_a_note():
    raw = ("Author list not identified in retrieved metadata. Online Conformal Prediction with "
           "Decaying Step Sizes. arXiv preprint arXiv:2402.01139,2024.")
    assert author_note(raw) == "Author list not identified in retrieved metadata"
    assert without_author_note(raw).startswith("Online Conformal Prediction")
    c = pdf._parse_ref_entry(raw)
    assert c.authors == [] and c.title == "Online Conformal Prediction with Decaying Step Sizes"
    assert c.year == 2024
    # a title or a name that merely begins with "Author" is no note
    assert author_note("Authorship attribution is not solved. arXiv, 2020.") == ""
    assert author_note("Author A. Smith. A title. 2020.") == ""


def test_an_entry_is_split_where_a_link_destination_begins_inside_it():
    glued = pdf._parse_ref_entry(
        "Compatible weighted proper scoring rules. arXiv preprint arXiv:1311.1131,2013. "
        "Likelihood-ratio calibration using prior-weighted proper scoring rules. arXiv preprint "
        "arXiv:1307.7981,2013."
    )
    refs = {"ref-6": pdf._parse_ref_entry("Proper scoring rules and Bregman divergences. arXiv:1502.01178, 2015."),
            "ref-7": glued}
    out = pdf._split_at_destinations(
        refs, ["Likelihood-ratio calibration using prior-weighted proper scoring rules. arXiv preprint"]
    )
    assert out["ref-7"].title == "Compatible weighted proper scoring rules"
    assert out["ref-7+1"].title == "Likelihood-ratio calibration using prior-weighted proper scoring rules"
    assert out["ref-7+1"].year == 2013
    # a destination that opens an entry already, or stands mid-sentence, splits nothing
    assert pdf._split_at_destinations(refs, ["Proper scoring rules and Bregman divergences. arXiv"]) == refs
    assert pdf._split_at_destinations(refs, ["weighted proper scoring rules. arXiv preprint"]) == refs


# ── names ──────────────────────────────────────────────────────


def test_a_record_that_glues_the_family_name_first_is_read_both_ways():
    assert same_person("J. Bergstra", "BergstraJames")
    assert same_person("Tim Brooks", "TimBrooks")
    assert not same_person("J. Bergstra", "BengioYoshua")


# ── the resolver ───────────────────────────────────────────────


def test_a_records_arxiv_stem():
    assert R._record_arxiv_stem(Resolved(source="crossref", match_method="doi", doi="10.48550/arxiv.2006.13092")) == "2006.13092"
    assert R._record_arxiv_stem(Resolved(source="arxiv", match_method="arxiv", arxiv_id="2411.17983v2")) == "2411.17983"


def test_of_two_records_alike_the_one_at_the_cited_venue_wins(monkeypatch):
    monkeypatch.setattr(R.MultiSourceResolver, "_abstract_top_up", lambda self, c: "")
    title = "Strictly proper scoring rules, prediction, and estimation"
    people = ["Tilmann Gneiting", "Adrian E. Raftery"]
    report = Candidate(source="crossref", title=title, authors=people, year=2005, venue="", doi="10.21236/ada454828")
    jasa = Candidate(source="crossref", title=title, authors=people, year=2007,
                     venue="Journal of the American Statistical Association", doi="10.1198/016214506000001437")
    ref = (f"Tilmann Gneiting and Adrian E Raftery. {title}. Journal of the American Statistical "
           "Association, 102(477):359–378, 2006.")  # a year that leaves both records in the window
    found = R.MultiSourceResolver(validate_urls=False)._match(ref, [report, jasa])
    assert found is not None and found.doi == "10.1198/016214506000001437"


def test_arxiv_versions_are_read_off_each_versions_page(monkeypatch):
    def page(ident, *a, **k):
        tags = {
            "2605.05973": ("Towards Reliable LLM Evaluation", ["Zhang, Jiefu", "Xu, Yang"]),
            "2605.05973v1": ("Towards Reliable LLM Evaluation", ["Xu, Yang", "Zhang, Jiefu"]),
        }[ident]
        meta = f'<meta name="citation_title" content="{tags[0]}" />'
        meta += "".join(f'<meta name="citation_author" content="{a}" />' for a in tags[1])
        meta += '<meta name="citation_date" content="2026/05/07" /><meta name="citation_arxiv_id" content="2605.05973" />'
        history = '<a href="/abs/2605.05973v1">[v1]</a> <strong>[v2]</strong>' if ident == "2605.05973" else ""
        return meta + history

    monkeypatch.setattr(paper_lookup, "_arxiv_abs_page", page)
    versions = paper_lookup.fetch_arxiv_versions("2605.05973v2")
    assert [v["version"] for v in versions] == [1, 2]
    assert versions[0]["authors"] == ["Yang Xu", "Jiefu Zhang"]
    assert versions[1]["authors"] == ["Jiefu Zhang", "Yang Xu"]


# ── the correctness stage ──────────────────────────────────────


def _record(raw, title, authors, year, **kw):
    return CitationRecord(
        paper_id="p", claim_id="c", cite_key="k", claim=Claim(claim_id="c", text="A claim."),
        cited_as=CitedAs(raw=raw, title=title, authors=authors, year=year, **kw),
    )


class _Resolver:
    """Serves one record; knows the other versions it is given."""

    def __init__(self, resolved, versions=()):
        self.resolved, self.versions = resolved, list(versions)

    def resolve(self, cite_key, reference):
        return self.resolved

    def arxiv_versions(self, resolved):
        return self.versions


def _issues(rec, resolver):
    return C.fill_correctness(rec, resolver=resolver).metadata_issues


def test_a_citation_of_an_earlier_arxiv_version_is_right_about_it():
    title = "Towards Reliable LLM Evaluation: Correcting the Winner's Curse in Adaptive Benchmarking"
    v2 = Resolved(source="arxiv", match_method="arxiv", title=title, year=2026, arxiv_id="2605.05973v2",
                  authors=["Jiefu Zhang", "Yang Xu", "Haixiang Sun"])
    rec = _record(f"Yang Xu, Jiefu Zhang, and Haixiang Sun. {title}. arXiv:2605.05973, 2026.",
                  title, ["Yang Xu", "Jiefu Zhang", "Haixiang Sun"], 2026, arxiv_id="2605.05973")
    versions = [{"version": 1, "title": title, "authors": ["Yang Xu", "Jiefu Zhang", "Haixiang Sun"]},
                {"version": 2, "title": title, "authors": ["Jiefu Zhang", "Yang Xu", "Haixiang Sun"]}]
    assert _issues(rec, _Resolver(v2)) != []  # without the versions: first author + order
    rec = _record(rec.cited_as.raw, title, rec.cited_as.authors, 2026, arxiv_id="2605.05973")
    C.fill_correctness(rec, resolver=_Resolver(v2, versions))
    assert rec.metadata_issues == []
    note = [e for e in rec.evidence if e.source == "arXiv v1"]
    assert note and "v2" in note[0].quote and note[0].url == "https://arxiv.org/abs/2605.05973v1"


def test_arxivs_own_listing_outranks_an_index_copy_of_it():
    title = "Improved online conformal prediction via strongly adaptive online learning"
    s2 = Resolved(source="s2", match_method="doi", title=title, year=2023, arxiv_id="2302.07869",
                  authors=["Aadyot Bhatnagar", "Haiquan Wang", "Caiming Xiong", "Yu Bai"])
    arxiv = [{"version": 1, "title": title, "authors": ["Aadyot Bhatnagar", "Huan Wang", "Caiming Xiong", "Yu Bai"]}]
    cited = ["Aadyot Bhatnagar", "Huan Wang", "Caiming Xiong", "Yu Bai"]
    rec = _record(f"{', '.join(cited)}. {title}. 2023.", title, cited, 2023)
    assert _issues(rec, _Resolver(s2, arxiv)) == []
    # the spelling no version has stays a finding
    wrong = ["Aadyot Bhatnagar", "Haiquan Wang", "Caiming Xiong", "Yu Bai"]
    rec = _record(f"{', '.join(wrong)}. {title}. 2023.", title, wrong, 2023)
    ax = Resolved(source="arxiv", match_method="arxiv", title=title, year=2023, arxiv_id="2302.07869",
                  authors=arxiv[0]["authors"])
    assert any("not on the canonical author list" in i for i in _issues(rec, _Resolver(ax, arxiv)))


def test_the_preprint_year_with_a_journal_name_is_no_finding():
    title = "On the role of interaction in sequential Monte Carlo algorithms"
    people = ["Nick Whiteley", "Anthony Lee", "Kari Heine"]
    journal = Resolved(source="openalex", match_method="fuzzy_title", title=title, year=2015,
                       venue="Bernoulli", doi="10.3150/14-bej666", authors=people)
    for year in (2013, 2009):  # the preprint's year, and a year no version has
        rec = _record(f"Nick Whiteley, Anthony Lee, and Kari Heine. {title}. Bernoulli, {year}.", title, people, year)
        assert _issues(rec, _Resolver(journal)) == []


def test_an_entry_that_opens_with_the_title_names_no_authors():
    title = "Proper scoring rules and Bregman divergences"
    rec_ = Resolved(source="arxiv", match_method="arxiv", title="Proper Scoring Rules and Bregman Divergences",
                    year=2015, arxiv_id="1502.01178v2", authors=["Evgeni Y. Ovcharov"])
    # as the old parse left it: the title's opening words taken for an author
    rec = _record(f"{title}. arXiv preprint arXiv:1502.01178,2015.", "Bregman divergences",
                  ["Proper scoring rules and"], 2015, arxiv_id="1502.01178")
    issues = _issues(rec, _Resolver(rec_))
    assert issues == ["the citation names no authors: it opens with the title; the record lists Evgeni Y. Ovcharov"]


def test_the_records_own_dead_link_is_no_finding_about_the_citation():
    title = "Random search for hyper-parameter optimization"
    acm = Resolved(source="openalex", match_method="fuzzy_title", title=title, year=2012,
                   authors=["J. Bergstra", "Y. Bengio"], doi="10.5555/2188385.2188395",
                   url="https://doi.org/10.5555/2188385.2188395", url_valid=False)
    rec = _record(f"J. Bergstra and Yoshua Bengio. {title}. J. Mach. Learn. Res., 13:281–305, 2012.",
                  title, ["J. Bergstra", "Yoshua Bengio"], 2012)
    assert _issues(rec, _Resolver(acm)) == []
    printed = _record(rec.cited_as.raw + " doi:10.5555/2188385.2188395", title, ["J. Bergstra", "Yoshua Bengio"],
                      2012, doi="10.5555/2188385.2188395")
    assert _issues(printed, _Resolver(acm)) == ["the cited URL did not validate: https://doi.org/10.5555/2188385.2188395"]


def test_a_title_reads_its_maths_markup_as_the_letters_it_prints():
    from citation_verifier.grounding.title_match import norm_title, same_title

    record = "Beyond Tsybakov: Model Margin Noise and $\\mathcal{H}$-Consistency Bounds"
    assert norm_title(record) == "beyond tsybakov model margin noise and h consistency bounds"
    assert same_title(record, "Beyond Tsybakov: model margin noise and H-consistency bounds")
    assert norm_title("$\\ell_2$ regularization") == "l2 regularization"
    assert norm_title("$\\alpha$-divergence") == norm_title("α-divergence")
    assert norm_title("Mrk\\v{s}i\\'c") == "mrksic"


def test_of_two_submissions_with_one_title_the_one_naming_the_cited_people_wins(monkeypatch):
    monkeypatch.setattr(R.MultiSourceResolver, "_abstract_top_up", lambda self, c: "")
    title = "Breaking the Winner's Curse with Bayesian Hybrid Shrinkage"
    first = Candidate(source="arxiv", title=title, year=2025, arxiv_id="2511.06318",
                      authors=["Richard Mudd", "Rina Friedberg", "Ilya Gorbachev", "Houssam Nassif", "Abbas Zaidi"])
    later = Candidate(source="arxiv", title=title, year=2026, arxiv_id="2603.12867",
                      authors=["Richard Mudd", "Abbas Zaidi", "Rina Friedberg", "Ilya Gorbachev",
                               "Anchal Choubey", "Houssam Nassif"])
    ref = ("R. Mudd, Abbas Zaidi, Rina Friedberg, I. Gorbachev, Anchal Choubey, and Houssam Nassif. "
           "Breaking the winner's curse with bayesian hybrid shrinkage, 2025.")
    found = R.MultiSourceResolver(validate_urls=False)._match(ref, [first, later])
    assert found is not None and found.arxiv_id == "2603.12867"


def test_an_arxiv_doi_names_the_arxiv_id_and_a_record_without_the_printed_doi_is_second_best():
    ref = ("Bowen Wang, Matteo Zecchin, and Osvaldo Simeone. Online conformal prediction with corrupted "
           "feedback. arXiv.org, 2026. doi: 10.48550/arXiv.2605.20515.")
    assert R._extract_arxiv_id(ref) == "2605.20515"
    other = Resolved(source="crossref", match_method="fuzzy_title", year=2025, doi="10.1109/lsp.2025.3588085",
                     title="Mirror Online Conformal Prediction With Intermittent Feedback",
                     authors=["Bowen Wang", "Matteo Zecchin", "Osvaldo Simeone"], abstract="x" * 300)
    assert R.MultiSourceResolver._second_best(ref, other)  # not cached while a source is down
    printed = "A. Author. A title. Journal, 2020. doi: 10.1234/abcd"
    rec = Resolved(source="s2", match_method="fuzzy_title", year=2020, doi="10.9999/other", title="A title",
                   authors=["A. Author"], abstract="x" * 300, arxiv_id="2001.00001")
    assert R.MultiSourceResolver._second_best(printed, rec)
    assert not R.MultiSourceResolver._second_best(printed, rec.model_copy(update={"doi": "10.1234/abcd"}))


def test_other_records_ask_arxiv_for_the_preprint_of_a_published_record(monkeypatch):
    asked = []

    def source(name, rows):
        def fn(*a, **k):
            asked.append(name)
            return rows
        fn.__name__ = name
        return fn

    title = "Improved online conformal prediction via strongly adaptive online learning"
    preprint = {"source": "arxiv", "title": title, "year": 2023, "arxiv_id": "2302.07869",
                "authors": ["Aadyot Bhatnagar", "Huan Wang", "Caiming Xiong", "Yu Bai"]}
    monkeypatch.setattr(paper_lookup, "search_crossref_by_fields", source("search_crossref_by_fields", []))
    monkeypatch.setattr(paper_lookup, "search_openalex_by_title", source("search_openalex_by_title", []))
    monkeypatch.setattr(paper_lookup, "search_arxiv_by_title", source("search_arxiv_by_title", [preprint]))
    monkeypatch.setattr(paper_lookup, "search_openreview", source("search_openreview", []))
    published = Resolved(source="crossref", match_method="doi", title=title, year=2023, doi="10.1/x",
                         authors=["Aadyot Bhatnagar", "Haiquan Wang", "Caiming Xiong", "Yu Bai"])
    found = R.MultiSourceResolver(validate_urls=False).other_records(published)
    assert "search_arxiv_by_title" in asked
    assert [r["authors"][1] for r in found] == ["Huan Wang"]
    # arXiv's own record: its preprint is itself
    asked.clear()
    R.MultiSourceResolver(validate_urls=False).other_records(published.model_copy(update={"source": "arxiv"}))
    assert "search_arxiv_by_title" not in asked


def test_a_year_the_model_adds_is_dropped_too():
    from citation_verifier.backends.claude_code import _without_year_issues

    assert _without_year_issues([
        "year mismatch: cited 2020 vs 2021", "wrong year (2019; the record says 2020)",
        "venue mismatch: cited NeurIPS vs ICML", "title truncated", "author name misspelt: 'Jon Smith'",
    ]) == ["venue mismatch: cited NeurIPS vs ICML", "title truncated", "author name misspelt: 'Jon Smith'"]
