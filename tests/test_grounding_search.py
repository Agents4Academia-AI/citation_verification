"""
Offline tests for the grounding search cascade — the pure helpers and the
empty-input guards of the field-aware / title-match search functions (which must
return ``[]`` without touching the network, keeping the keyless floor green).
"""

from __future__ import annotations

from citation_verifier.grounding import paper_lookup
from citation_verifier.grounding.resolver import (
    MultiSourceResolver,
    _query_title,
    _title_tokens_contradict,
)


def test_title_token_gate_rejects_missing_version_tokens():
    ref = 'OpenAI. "OpenAI o3 and o4-mini System Card --- openai.com". 2025'
    assert _title_tokens_contradict(ref, "OpenAI o1 System Card")
    assert not _title_tokens_contradict(ref, "OpenAI o3 and o4-mini System Card")


def _steps(ref: str) -> list[tuple[str, tuple]]:
    return [(fn.__name__, args) for fn, args in MultiSourceResolver(validate_urls=False)._title_query_steps(ref)]


def test_title_tier_asks_every_index_once_by_the_title_alone():
    # One query per index, in a fixed order, with no author and no year: an author or a
    # year added to the query is a second form of the same search.
    ref = 'Radford, Alec, Wu, Jeffrey. "Language models are unsupervised multitask learners". 2019'
    t = "Language models are unsupervised multitask learners"
    assert _steps(ref) == [
        ("search_semantic_scholar_match", (t,)),
        ("search_crossref_by_fields", (t, None, 4)),
        ("search_arxiv_by_title", (t, 4, None)),
        ("search_openalex_by_title", (t, None, None, 4, None)),
        ("search_openreview", (t, 4)),
    ]


def test_every_reference_asks_arxiv_whatever_its_words():
    # No routing by the reference's vocabulary or year: it skipped arXiv for papers it holds.
    old_ref = "Colby KM, Hilf FD. Parry, the paranoid computer program. 1972."
    assert "search_arxiv_by_title" in [name for name, _ in _steps(old_ref)]


def test_a_book_also_asks_open_library_by_title_alone():
    ref = 'Bishop, C. M. "Pattern recognition and machine learning". Springer 2006'
    steps = _steps(ref)
    assert ("search_openlibrary", ("Pattern recognition and machine learning", None, None, 4)) in steps
    assert [name for name, _ in steps][-1] == "search_openreview"


def test_a_colon_title_is_asked_by_its_subtitle_except_at_semantic_scholar():
    # S2's /match compares whole titles: asked by the subtitle it does not find a record
    # that has the main title. The other indexes are asked by the subtitle, so a prefix the
    # record lacks costs nothing.
    ref = 'Key, D. "I speak, you verify: Toward trustworthy neural program synthesis" 2022'
    steps = dict(_steps(ref))
    assert steps["search_semantic_scholar_match"] == ("I speak, you verify: Toward trustworthy neural program synthesis",)
    assert steps["search_crossref_by_fields"][0] == "Toward trustworthy neural program synthesis"
    assert steps["search_arxiv_by_title"][0] == "Toward trustworthy neural program synthesis"
    assert steps["search_openalex_by_title"][0] == "Toward trustworthy neural program synthesis"
    assert steps["search_openreview"][0] == "Toward trustworthy neural program synthesis"


def test_query_title_keeps_the_whole_title_for_a_short_or_shorter_subtitle():
    assert _query_title("A plain title with no colon") == "A plain title with no colon"
    # Under three words, or shorter than the main title: the subtitle names many works.
    t = "A tutorial on particle filtering and smoothing: Fifteen years later"
    assert _query_title(t) == t
    assert _query_title("Llemma: An open language model for mathematics") == "An open language model for mathematics"
    assert _query_title("Deep learning: a review") == "Deep learning: a review"


def test_no_broad_or_dblp_search_is_left():
    # The whole-reference search found nothing the title missed; DBLP serves a bot-check
    # page to this deployment's network on every request.
    r = MultiSourceResolver(validate_urls=False)
    assert not hasattr(r, "_broad_candidates")
    assert not hasattr(paper_lookup, "search_dblp")


def test_search_functions_guard_empty_input_without_network():
    # Too-short / empty titles must short-circuit to [] (no request made).
    assert paper_lookup.search_semantic_scholar_match("") == []
    assert paper_lookup.search_semantic_scholar_match("ab") == []
    assert paper_lookup.search_arxiv_by_title("", author="Vaswani") == []
    assert paper_lookup.search_crossref_by_fields("") == []
