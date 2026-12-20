"""The rules that decide which record a reference is, and whether two names are one person.

Fixed rules, not similarity scores: a title that ends with another title is not that
title, a year two off does not vouch for a record by other people, and two given names
spelled out differently are two people.
"""

from __future__ import annotations

from citation_verifier.grounding.names import same_person
from citation_verifier.grounding.resolver import MultiSourceResolver
from citation_verifier.grounding.title_match import printed_reference_carries, same_title
from citation_verifier.interfaces import Candidate
from citation_verifier.schema import CitedAs, MatchMethod, Resolved
from citation_verifier.stages import correctness as C


# ── titles ─────────────────────────────────────────────────────────────────
def test_a_dropped_subtitle_is_the_same_title_but_a_shared_ending_is_not():
    assert same_title("Llemma", "Llemma: An open language model for mathematics")
    assert same_title("Toward robust parsing", "Speak up: Toward robust parsing")
    assert same_title("When does label smoothing help?", "When Does Label Smoothing Help?")
    assert same_title("Deep residual learning for image recognition", "Deep Residual Learning for Image Recognition.")
    assert not same_title("Applications of large models in legal document analysis", "Legal Document Analysis")
    assert not same_title("Recurrent vision transformers for dense prediction", "Vision Transformers for Dense Prediction")
    assert not same_title("Deep residual learning for image recognition", "Deep learning for image recognition")
    # an unspaced en dash joins two names; it does not start a subtitle
    assert not same_title("Kullback", "Kullback–Leibler divergence bounds")


def test_the_printed_reference_vouches_only_for_a_longer_title():
    printed = "Risk bounds for CART classifiers under a margin condition. Pattern Recognition, 2012."
    cut = "CART classifiers under a margin condition"  # the parser took "Risk bounds for" as authors
    assert printed_reference_carries("Risk Bounds for CART Classifiers under a Margin Condition", printed, cut)
    # a shorter record title inside a longer cited one is another work
    printed = "M. Garcia and A. Thompson. Applications of large models in legal document analysis. 2024."
    assert not printed_reference_carries("Legal Document Analysis", printed, "Applications of large models in legal document analysis")


# ── names ──────────────────────────────────────────────────────────────────
def test_the_fixed_forms_of_one_name_agree():
    for a, b in [
        ("Zhang Tianhe", "Zhang, T."), ("Zhang Tianhe", "T. Zhang"), ("Zhang Tianhe", "Zhang T"),
        ("Tian-He Zhang", "T.-H. Zhang"), ("Tian-He Zhang", "Tianhe Zhang"), ("Tian-He Zhang", "T. H. Zhang"),
        ("Pierre Del Moral", "Del Moral P"), ("Morris H. DeGroot", "M. de Groot"), ("Hans-Georg Koepken", "Köpken, H.G."),
    ]:
        assert same_person(a, b), (a, b)


def test_similar_names_of_different_people_do_not_agree():
    for a, b in [
        ("Qing Zhang", "Qian Zhang"), ("Hantao Zhang", "Qian Zhang"), ("Gustavo Camps-Valls", "Gustau Camps-Valls"),
        ("Zhangwei Li", "Zhang Li"), ("T. Mann", "T. Hermann"), ("Wei Zhang", "Wei Wang"),
    ]:
        assert not same_person(a, b), (a, b)


def test_author_lists_are_compared_in_order():
    rec = ["Ada Lovelace", "Charles Babbage", "Mary Somerville"]
    assert C._author_issues(["Lovelace, A.", "Babbage, C.", "Somerville, M."], rec) == []
    assert C._author_issues(["A. Lovelace", "et al."], rec) == []  # a shortened list
    swapped = C._author_issues(["Ada Lovelace", "Mary Somerville", "Charles Babbage"], rec)
    assert swapped and swapped[0].startswith("author order differs") and "'Mary Somerville' before 'Charles Babbage'" in swapped[0]
    assert C._author_issues(["Charles Babbage", "Ada Lovelace"], rec)[0].startswith("first-author mismatch")


# ── which record a reference is ───────────────────────────────────────────
def _resolver() -> MultiSourceResolver:
    return MultiSourceResolver(validate_urls=False)


def test_a_similar_title_by_other_people_is_not_taken_on_a_close_year():
    ref = 'M. Garcia, A. Thompson "Applications of large models in legal document analysis" 2024'
    other = Candidate(source="crossref", title="Legal Document Analysis",
                      authors=["Khushi Chouhan", "Nikita Jha", "Roshni Jha"], year=2023)
    assert _resolver()._match(ref, [other]) is None


def test_the_cited_title_under_invented_authors_is_still_the_cited_work():
    ref = 'John Doe, Jane Smith "WebVoyager: Building an end-to-end web agent with large multimodal models" 2024'
    real = Candidate(source="arxiv", title="WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models",
                     authors=["Hongliang He", "Wenlin Yao", "Kaixin Ma"], year=2024)
    found = _resolver()._match(ref, [real])
    assert found is not None and found.match_method == MatchMethod.FUZZY_TITLE


def test_a_common_surname_elsewhere_in_the_list_is_no_first_author():
    cited = CitedAs(
        raw="Zhihao Chen, Hantao Zhang, Yuhan Zhang, and Qing Zhang. Slat: a transformer-based method for "
            "alignment and clustering of spatial transcriptomics data. 2023.",
        title="Slat: a transformer-based method for alignment and clustering of spatial transcriptomics data",
        authors=["Zhihao Chen", "Hantao Zhang", "Yuhan Zhang", "Qing Zhang"], year=2023,
    )
    other = Resolved(source="crossref", match_method=MatchMethod.FUZZY_TITLE, match_score=0.8,
                     title="Clustering method for spatial transcriptomics data based on spectral embedding",
                     authors=["Qian Zhang", "Zhihua Wang"], year=2025)
    assert C._reject_bad_fuzzy_match(cited, other)


def test_a_printed_identifier_with_the_whole_title_in_the_reference_is_the_work(monkeypatch):
    monkeypatch.setattr(MultiSourceResolver, "_abstract_top_up", lambda self, c: "")  # offline
    # The parser glued the publisher onto the title; the printed DOI and the whole title
    # still name the book.
    ref = 'Elad Hazan "Introduction to Online Convex Optimization. now Publishers Inc" 2016 doi:10.1561/9781680831719'
    book = Candidate(source="crossref", title="Introduction to Online Convex Optimization",
                     authors=["Elad Hazan"], year=2016, doi="10.1561/9781680831719")
    found = _resolver()._match(ref, [book])
    assert found is not None and found.match_method == MatchMethod.DOI
    # Maths markup: "$\ell_2$" is "l2".
    ref = 'Yan Sun "A confidence interval for the l2 expected calibration error" 2024 arXiv:2408.08998'
    paper = Candidate(source="arxiv", title="A Confidence Interval for the $\\ell_2$ Expected Calibration Error",
                      authors=["Yan Sun"], year=2024, arxiv_id="2408.08998v4")
    found = _resolver()._match(ref, [paper])
    assert found is not None and found.match_method == MatchMethod.ARXIV
    # A borrowed live id whose record is another work is still refused.
    ref = 'A. Song "Consistency in diffusion models: improving noise embeddings" 2023 arXiv:2304.08787'
    other = Candidate(source="arxiv", title="Constraining the equation of state with heavy quarks in the quasi-particle model",
                      authors=["Feng-Lei Liu"], year=2023, arxiv_id="2304.08787")
    assert _resolver()._match(ref, [other]) is None


# ── the title rule at the resolver: same, never similar ──────────────────
def test_a_title_one_word_off_is_not_taken_even_by_the_same_people():
    ref = "Ada Roe, Ben Moe. Circular analysis in systems imaging: the dangers of reuse. 2009."
    near = Candidate(source="crossref", title="Circular inference in systems imaging: the dangers of reuse",
                     authors=["Ada Roe", "Ben Moe"], year=2009)
    assert _resolver()._match(ref, [near]) is None


def test_a_part_of_the_cited_title_needs_the_first_author():
    ref = "Ada Roe, Ben Moe. SafeAgent: A survey of tool-using language model agents. 2024."
    part = dict(source="arxiv", title="A Survey of Tool-Using Language Model Agents", year=2024)
    assert _resolver()._match(ref, [Candidate(authors=["Ada Roe", "Ben Moe"], **part)]) is not None
    # another first author: a work with only a part of the cited title is another work
    assert _resolver()._match(ref, [Candidate(authors=["Wei Zhang", "Ada Roe"], **part)]) is None


def test_another_first_author_needs_the_cited_word_order():
    ref = "Ada Roe, Ben Moe. Deep reinforcement learning for limit order book-based market making. 2021."
    reordered = dict(source="crossref", title="Deep Reinforcement Learning-Based Market Making in Limit Order Books",
                     year=2021)
    # the same people: the content words in another order are still the cited title
    assert _resolver()._match(ref, [Candidate(authors=["Ada Roe"], **reordered)]) is not None
    # another first author: the content words must come in the cited order
    assert _resolver()._match(ref, [Candidate(authors=["Wei Zhang"], **reordered)]) is None
    # ... but function words may differ
    same_order = dict(source="crossref", title="Deep Reinforcement Learning for the Limit Order Book-Based Market Making",
                      year=2021)
    assert _resolver()._match(ref, [Candidate(authors=["Wei Zhang"], **same_order)]) is not None
    assert same_title("Probability inequalities for sum of bounded variables",
                      "Probability inequalities for sums of bounded variables", ordered=True)
    assert not same_title("market making in limit order books", "limit order book market making", ordered=True)


def test_a_short_title_by_other_people_is_a_namesake():
    ref = "Ada Roe, Ben Moe. Deep learning. 2016."
    other = Candidate(source="crossref", title="Deep Learning", authors=["Ian Goodfellow", "Yoshua Bengio"], year=2016)
    assert _resolver()._match(ref, [other]) is None


def test_the_first_author_counts_by_position():
    ref = 'Noam Shazeer, Ashish Vaswani "Attention is all you need: transformers for sequence transduction" 2017'
    rec = Candidate(source="arxiv", title="Attention is all you need", authors=["Ashish Vaswani", "Noam Shazeer"], year=2017)
    # a part of the cited title, and the record's first author is the reference's second
    assert _resolver()._match(ref, [rec]) is None


def test_a_reference_naming_nobody_needs_the_whole_title_in_a_year_that_fits():
    whole = Candidate(source="arxiv", title="Proper Scoring Rules and Bregman Divergences",
                      authors=["Evgeni Y. Ovcharov"], year=2015)
    assert _resolver()._match('"Proper scoring rules and Bregman divergences" 2016', [whole]) is not None
    assert _resolver()._match('"Proper scoring rules and Bregman divergences" 2009', [whole]) is None


# ── a real title under invented people, in an invented year ───────────────
class _Serves:
    def __init__(self, resolved):
        self.resolved = resolved

    def resolve(self, cite_key, reference):
        return self.resolved


def test_a_real_title_under_invented_people_is_found_with_the_people_as_the_finding():
    title = "DeepFM: A factorization-machine based neural network for CTR prediction"
    real = Resolved(source="arxiv", match_method=MatchMethod.FUZZY_TITLE, match_score=1.0, title=title,
                    authors=["Huifeng Guo", "Ruiming Tang", "Yunming Ye", "Zhenguo Li", "Xiuqiang He"],
                    year=2017, arxiv_id="1703.04247")
    cited = CitedAs(raw=f"Diederik P. Kingma and Jimmy Ba. {title}. 2012.", title=title,
                    authors=["Diederik P. Kingma", "Jimmy Ba"], year=2012)
    assert not C._reject_bad_fuzzy_match(cited, real)  # five years off: the year is not compared
    from citation_verifier.schema import CitationRecord, Claim

    rec = CitationRecord(paper_id="p", claim_id="c", cite_key="k", claim=Claim(claim_id="c", text="A claim."),
                         cited_as=cited)
    C.fill_correctness(rec, resolver=_Serves(real))
    assert rec.exists.value == "yes"
    assert any(i.startswith("first-author mismatch") for i in rec.metadata_issues)
    assert not any("year" in i for i in rec.metadata_issues)


# ── a web page, and two records of one work ──────────────────────────────
def test_a_page_title_is_the_cited_title_once_the_sites_name_is_set_aside():
    from citation_verifier.grounding.web_lookup import _page_title_is

    wanted = "Attention is all you need"
    assert _page_title_is("Attention Is All You Need | Papers With Code", wanted) == "Attention Is All You Need"
    assert _page_title_is("[1706.03762] Attention Is All You Need", wanted)
    assert _page_title_is("ACL Anthology - Attention is all you need", wanted)
    assert not _page_title_is("Attention is all you need, almost | Blog", wanted)  # similar is not same
    # a page titled with a part of the cited title is not the cited work's page
    assert not _page_title_is("Fifteen years later | Archive", "A tutorial on particle filtering: Fifteen years later")


def test_a_title_is_found_in_page_text_word_for_word():
    from citation_verifier.grounding.resolver import _norm_title
    from citation_verifier.grounding.web_lookup import _printed_at

    wanted = _norm_title("Sparse transformers for long sequences")
    text = _norm_title("Technical report 12. Sparse trans- formers for long sequences. J. Doe, 2019.")
    assert _printed_at(wanted, text) is not None  # a word split at a line break
    assert _printed_at(wanted, _norm_title("Sparse transformers for longer sequences. J. Doe")) is None
    assert _printed_at(wanted, _norm_title("Nonsparse transformers for long sequences")) is None


def test_two_records_are_one_work_by_the_fixed_rules():
    from citation_verifier.stages.relevance import _same_work

    def rec(title, authors, **kw):
        return Resolved(source="crossref", match_method=MatchMethod.FUZZY_TITLE, title=title, authors=authors, **kw)

    a = rec("On adaptive particle numbers", ["Petar M. Djurić", "Joaquín Miguez"])
    assert _same_work(a, rec("On adaptive particle numbers. University Research Archive", ["Petar M. Djuric"]))
    assert not _same_work(a, rec("On adaptive particle number selection", ["Petar M. Djurić"]))
    assert not _same_work(a, rec("On adaptive particle numbers", ["Qing Zhang"]))
    assert _same_work(rec("X", [], doi="10.1/A"), rec("Y", [], doi="10.1/a"))  # identifiers decide


def test_a_byline_run_on_after_the_title_is_not_searched_for_but_is_reported():
    from citation_verifier.grounding.title_match import title_without_byline

    people = ["Elad Hazan", "C. Seshadhri"]
    assert title_without_byline("Adaptive algorithms for online optimization elad hazan ibm", people) == \
        "Adaptive algorithms for online optimization"
    assert title_without_byline("On Elad Hazan's regret", people) == "On Elad Hazan's regret"  # too little before it
    assert title_without_byline("Computing machinery and intelligence", ["Alan Turing"]) == \
        "Computing machinery and intelligence"
    cited = CitedAs(raw="Elad Hazan and C. Seshadhri. Adaptive algorithms for online optimization elad hazan ibm. 2007.",
                    title="Adaptive algorithms for online optimization elad hazan ibm", authors=people, year=2007)
    rec = Resolved(source="crossref", match_method=MatchMethod.FUZZY_TITLE, match_score=1.0,
                   title="Adaptive Algorithms for Online Optimization", authors=people, year=2007)
    assert not C._reject_bad_fuzzy_match(cited, rec)  # the cited work …
    from citation_verifier.schema import CitationRecord, Claim

    record = CitationRecord(paper_id="p", claim_id="c", cite_key="k", claim=Claim(claim_id="c", text="A claim."),
                            cited_as=cited)
    assert '"Adaptive algorithms for online optimization"' in C._reference_string(record)
    assert any(i.startswith("title mismatch") for i in C._diff_metadata(record, rec))  # … with the title wrong


def test_a_title_written_another_way_is_the_same_title():
    for a, b in [
        ("Mis-match detection for GANs", "Mismatch detection for GAN"),            # hyphen, plural
        ("End-to-end object detection", "End to end object detection"),
        ("Error bounds and normalising constants for SMC", "Error Bounds and Normalizing Constants for SMC"),
        ("Modelling human behaviour", "Modeling human behavior"),
        ("Analysing deep networks", "Analyzing deep networks"),
        ("Two-stage training for retrieval", "2-stage training for retrieval"),
        ("The coverage probability of confidence intervals", "The coverage probabililty of confidence intervals"),
        ("A tutorial on particle filtering: Fifteen years later", "A tutorial on particle filtering: fiteen years later"),
    ]:
        assert same_title(a, b), (a, b)
    for a, b in [
        ("Tensor networks for learning", "Sensor networks for learning"),          # a letter changed
        ("Plane detection in images", "Planet detection in images"),               # a short word grown
        ("Two-stage training for retrieval", "Three-stage training for retrieval"),
        ("GPT-3 technical report", "GPT-4 technical report"),
        ("Circular analysis in systems neuroscience", "Circular inference in systems neuroscience"),
    ]:
        assert not same_title(a, b), (a, b)
