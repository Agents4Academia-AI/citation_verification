"""
Offline tests for the relevance judge seam (STEP 2).

No network and no SDK: we exercise the pure parsing/slicing helpers, the
honest-abstain path (empty evidence => unverified, never calls the model), and
that `fill_relevance` actually applies an injected judge's verdict.
"""

from __future__ import annotations

from citation_verifier.backends.relevance_judge import (
    LLMRelevanceJudge,
    _parse_batch_verdicts,
    _parse_verdict,
)
from citation_verifier.schema import (
    CitationRecord,
    CitedAs,
    Claim,
    Priority,
    SupportsClaim,
)
from citation_verifier.stages.relevance import (
    RelevanceVerdict,
    fill_relevance,
    fill_relevance_batch,
)


class _NullResolver:
    """Resolver stub — never matches (so no network is touched)."""

    def resolve(self, cite_key, reference, /):  # noqa: D401
        return None

    def candidates(self, reference, /, max_results=4):
        return []


def _stub(text: str = "Background on transformers.") -> CitationRecord:
    return CitationRecord(
        paper_id="p", claim_id="c1", cite_key="k1",
        claim=Claim(claim_id="c1", text=text), cited_as=CitedAs(),
    )


# ── pure parsing ─────────────────────────────────────────────────────
def test_parse_verdict_handles_loose_does_not():
    v = _parse_verdict('{"supports_claim":"does not","priority":"obligatory","confidence":0.8,"justification":"x"}')
    assert v.supports_claim is SupportsClaim.DOES_NOT
    assert v.priority is Priority.OBLIGATORY
    assert v.confidence == 0.8


def test_parse_verdict_fenced_and_pross():
    text = "Here is my verdict:\n```json\n{\"supports_claim\": \"supports\"}\n```\nDone."
    v = _parse_verdict(text)
    assert v.supports_claim is SupportsClaim.SUPPORTS


def test_parse_verdict_garbage_abstains():
    v = _parse_verdict("no json at all")
    assert v.supports_claim is SupportsClaim.INCONCLUSIVE
    assert v.priority is None


# ── intro slicing ────────────────────────────────────────────────────
def test_the_introduction_is_read_from_the_section_structure():
    """A table of contents at the top of a rendering ("1 Introduction 1.1 … 2 Methods")
    was taken for the section: 23 characters where the section had thousands."""
    from citation_verifier.grounding.fulltext import introduction_of

    body = "We study how conformal prediction adapts under distribution shift. " * 10
    text = (
        "Adaptive Conformal Inference\n1 Introduction 1.1 Conformal inference 2 Methods\n"
        f"1 Introduction\n{body}\n2 Related Work\nOther things entirely.\n"
    )
    intro = introduction_of(text)
    assert intro.startswith("We study how conformal prediction") and "Other things" not in intro
    assert introduction_of("no headings in this text at all") == ""
    assert len(introduction_of(text, max_chars=100)) <= 101


# ── honest abstain without evidence (no SDK/network) ─────────────────
def test_judge_abstains_without_evidence():
    judge = LLMRelevanceJudge(settings=None)
    assert judge.model == "claude-opus-4-8"
    verdict = judge(claim="X improves Y.", abstract="", resolved=None)
    assert verdict.supports_claim is SupportsClaim.INCONCLUSIVE


# ── the seam: fill_relevance applies an injected judge ────────────────
def test_fill_relevance_applies_injected_judge():
    rec = _stub("Background on transformers.")  # heuristic alone => HELPFUL

    def judge(**kwargs):  # accepts claim/abstract/resolved/... via **kwargs
        return RelevanceVerdict(
            supports_claim="supports", priority="obligatory", confidence=0.9, justification="stub"
        )

    out = fill_relevance(rec, resolver=_NullResolver(), judge=judge)
    # robust to enum-vs-value storage
    assert SupportsClaim(out.supports_claim) is SupportsClaim.SUPPORTS
    assert Priority(out.priority) is Priority.OBLIGATORY  # judge overrode the heuristic


def test_fill_relevance_without_judge_abstains():
    rec = _stub()
    out = fill_relevance(rec, resolver=_NullResolver(), judge=None)
    assert SupportsClaim(out.supports_claim) is SupportsClaim.INCONCLUSIVE


# ── batched judging ──────────────────────────────────────────────────
def test_parse_batch_verdicts_maps_by_index():
    text = '[{"i":0,"supports_claim":"supports","priority":"obligatory"},{"i":1,"supports_claim":"does not"}]'
    got = _parse_batch_verdicts(text)
    assert set(got) == {0, 1}
    assert got[0].supports_claim is SupportsClaim.SUPPORTS
    assert got[0].priority is Priority.OBLIGATORY
    assert got[1].supports_claim is SupportsClaim.DOES_NOT


def test_judge_batch_abstains_without_evidence():
    judge = LLMRelevanceJudge(settings=None)
    out = judge.judge_batch([
        {"claim": "X improves Y.", "abstract": "", "resolved": None},
        {"claim": "Z does W.", "abstract": "", "resolved": None},
    ])
    assert len(out) == 2
    assert all(v.supports_claim is SupportsClaim.INCONCLUSIVE for v in out)
    assert judge.calls == 0  # no model call when there is no evidence


def test_fill_relevance_batch_applies_verdicts():
    r1, r2 = _stub("We use method M as a baseline."), _stub("See also surveys.")

    def judge_batch(items):
        assert len(items) == 2
        return [
            RelevanceVerdict(supports_claim="supports", priority="obligatory"),
            RelevanceVerdict(supports_claim="partial", priority="helpful"),
        ]

    out = fill_relevance_batch([r1, r2], resolver=_NullResolver(), judge_batch=judge_batch)
    assert SupportsClaim(out[0].supports_claim) is SupportsClaim.SUPPORTS
    assert Priority(out[0].priority) is Priority.OBLIGATORY
    assert SupportsClaim(out[1].supports_claim) is SupportsClaim.PARTIAL


# ── table citations are not judged (in_table) ────────────────────────
def _table_stub() -> CitationRecord:
    return CitationRecord(
        paper_id="p", claim_id="ct", cite_key="ref-9",
        claim=Claim(claim_id="ct", text="Table 3 Comparison of models"),
        cited_as=CitedAs(), in_table=True,
    )


def test_fill_relevance_skips_table_citations():
    """A table/figure citation is SKIPPED (no verdict) and never reaches the judge."""
    called = []

    def judge(**kwargs):
        called.append(1)
        return RelevanceVerdict(supports_claim="supports", priority="obligatory")

    out = fill_relevance(_table_stub(), resolver=_NullResolver(), judge=judge)
    assert not called
    assert SupportsClaim(out.supports_claim) is SupportsClaim.SKIPPED


def test_fill_relevance_batch_excludes_table_citations_from_the_judge():
    table, prose = _table_stub(), _stub("We use method M as a baseline.")

    def judge_batch(items):
        assert [it["cite_key"] for it in items] == ["k1"]  # only the prose claim is judged
        return [RelevanceVerdict(supports_claim="supports", priority="obligatory")]

    out = fill_relevance_batch([table, prose], resolver=_NullResolver(), judge_batch=judge_batch)
    assert SupportsClaim(out[0].supports_claim) is SupportsClaim.SKIPPED  # table skipped, no verdict
    assert SupportsClaim(out[1].supports_claim) is SupportsClaim.SUPPORTS


def test_negated_or_out_of_scope_contradiction_is_not_a_label_override():
    """Only affirmative contradiction wording changes the label: "nothing contradicts the
    claim" once turned a "supports" into "does not support"."""
    from citation_verifier.backends.relevance_judge import _verdict_from_row

    for label, text in (
        ("supports", "The abstract directly states the result; nothing contradicts the claim."),
        ("partial", "Shows gains on GLUE but does not support the claim of SOTA on all tasks."),
        ("supports", "Results consistent with, not inconsistent with, the claim."),
        ("partial", "There is no contradiction; the source supports the attributed method."),
        ("partial", "The source does not support the authors' own new corollary, which is not attributed to it."),
        ("partial", "The evidence supports the aggregate observation, not the claimed global quantifier."),
    ):
        v = _verdict_from_row({"supports_claim": label, "justification": text})
        assert SupportsClaim(v.supports_claim) is SupportsClaim(label)


def test_explicit_affirmative_contradiction_still_overrides_soft_labels():
    from citation_verifier.backends.relevance_judge import _verdict_from_row

    for reason in ("Contradicts: the source gives the opposite result.", "The evidence contradicts the claim directly."):
        for label in ("supports", "partial"):
            v = _verdict_from_row({"supports_claim": label, "justification": reason})
            assert SupportsClaim(v.supports_claim) is SupportsClaim.DOES_NOT


def test_a_does_not_carries_its_named_basis():
    from citation_verifier.backends.relevance_judge import _verdict_from_row

    v = _verdict_from_row({"supports_claim": "does_not", "basis": "contradicts",
                           "justification": "the paper reports the opposite trend"})
    assert SupportsClaim(v.supports_claim) is SupportsClaim.DOES_NOT
    assert v.justification == "contradicts: the paper reports the opposite trend"
    v = _verdict_from_row({"supports_claim": "does_not", "basis": "off_topic", "justification": "off-topic: about X"})
    assert v.justification == "off-topic: about X"  # not said twice


def test_searched_not_found_needs_the_whole_text(monkeypatch):
    """"Searched, not found" said of an abstract or excerpts is "inconclusive"; said of the
    complete text it stands."""
    from citation_verifier.backends import relevance_judge as rj

    reply = ('[{"cite_key":"k","claims":[{"claim_id":"c","supports_claim":"does_not",'
             '"basis":"not_found_in_full_text","justification":"the result is absent"}]}]')
    judge = rj.LLMRelevanceJudge(mode="messages")
    monkeypatch.setattr(judge, "_run_messages", lambda *a, **k: reply)
    grp = {"evidence": "abstract", "members": [(0, "c", "a claim")]}
    got = judge._judge_citation_chunk([("k", dict(grp))])
    assert SupportsClaim(got["k"]["c"].supports_claim) is SupportsClaim.INCONCLUSIVE
    got = judge._judge_citation_chunk([("k", dict(grp, full_text=True))])
    assert SupportsClaim(got["k"]["c"].supports_claim) is SupportsClaim.DOES_NOT


def test_group_system_reserves_does_not_to_three_named_cases():
    """The judge prompt reserves does_not for three named cases (contradiction /
    off-topic / searched-full-text-not-found), requires stating the basis, and keeps
    mere abstract-absence as inconclusive — guarding against the old loose "does_not
    whenever the evidence fails to support" bias.
    """
    from citation_verifier.backends.relevance_judge import _GROUP_SYSTEM as s

    # does_not reserved to the three explicit cases, with the basis named
    assert "CONTRADICTION" in s and "OFF-TOPIC" in s and "SEARCHED, NOT FOUND" in s
    assert "name which in the justification" in s
    # mere absence from an ON-TOPIC abstract is inconclusive; an OFF-TOPIC abstract IS does_not
    assert "ON-TOPIC abstract is NOT 'does_not'" in s
    assert "OFF-TOPIC IS 'does_not'" in s
    assert "soft 'does_not'" in s
    # the old loose instruction ("does_not whenever the evidence fails to support") is gone
    assert "not only on explicit contradiction" not in s.lower()


def test_full_text_escalation_rejudges_only_detail_partial_claims(monkeypatch):
    """Detail claims (method/data/metric/result) that came back partial/inconclusive are
    re-judged against full text and the new verdict supersedes; non-detail claims and
    already-confident verdicts are left untouched. No network (full-text + judge mocked)."""
    from citation_verifier.backends.relevance_judge import LLMRelevanceJudge
    from citation_verifier.schema import SupportsClaim
    from citation_verifier.stages.relevance import RelevanceVerdict

    j = LLMRelevanceJudge(settings=None)
    monkeypatch.setattr(j, "_full_text_for", lambda resolved: "[Results]\nWe report 92.0 F1 on SQuAD.")

    def fake_chunk(chunk):  # [(ck, {"evidence","members"})] -> {ck: {claim_id: verdict}}
        ck, grp = chunk[0]
        return {
            ck: {
                cid: RelevanceVerdict(supports_claim="supports", justification="searched §Results — 92.0 F1 present")
                for _i, cid, _c in grp["members"]
            }
        }

    monkeypatch.setattr(j, "_judge_citation_chunk", fake_chunk)

    items = [
        {"cite_key": "a", "claim_id": "c1", "claim": "Model achieves 92 F1 accuracy on the SQuAD benchmark", "resolved": object()},
        {"cite_key": "b", "claim_id": "c2", "claim": "This work is a broad survey of the area", "resolved": object()},
        {"cite_key": "c", "claim_id": "c3", "claim": "Model reports state-of-the-art accuracy on ImageNet", "resolved": object()},
    ]
    verdicts = [
        RelevanceVerdict(supports_claim=SupportsClaim.INCONCLUSIVE),  # detail + inconclusive -> escalate
        RelevanceVerdict(supports_claim=SupportsClaim.INCONCLUSIVE),  # NOT a detail claim -> untouched
        RelevanceVerdict(supports_claim=SupportsClaim.SUPPORTS),      # already confident -> untouched
    ]
    j._escalate_full_text(items, verdicts)
    assert SupportsClaim(verdicts[0].supports_claim) is SupportsClaim.SUPPORTS       # re-judged
    assert SupportsClaim(verdicts[1].supports_claim) is SupportsClaim.INCONCLUSIVE   # non-detail, untouched
    assert SupportsClaim(verdicts[2].supports_claim) is SupportsClaim.SUPPORTS       # was already supports


def test_full_text_escalation_batches_one_call_for_many_cites(monkeypatch):
    """Many escalating citations are re-judged in ONE batched LLM call (batch_size per
    call), not one call per citation — the time/cost fix. Verdicts are unchanged."""
    from citation_verifier.backends.relevance_judge import LLMRelevanceJudge
    from citation_verifier.schema import SupportsClaim
    from citation_verifier.stages.relevance import RelevanceVerdict

    j = LLMRelevanceJudge(settings=None)
    monkeypatch.setattr(j, "_full_text_for", lambda resolved: "[Results]\nWe report 92.0 F1 on SQuAD.")
    calls: list[int] = []

    def fake_chunk(chunk):  # a single call may now carry MANY citations
        calls.append(len(chunk))
        return {
            ck: {cid: RelevanceVerdict(supports_claim="supports") for _i, cid, _c in grp["members"]}
            for ck, grp in chunk
        }

    monkeypatch.setattr(j, "_judge_citation_chunk", fake_chunk)
    items = [
        {"cite_key": f"c{i}", "claim_id": f"q{i}",
         "claim": "Model achieves 92 F1 accuracy on the SQuAD benchmark dataset", "resolved": object()}
        for i in range(5)
    ]
    verdicts = [RelevanceVerdict(supports_claim=SupportsClaim.PARTIAL) for _ in range(5)]
    j._escalate_full_text(items, verdicts)
    assert calls == [5]  # ONE batched call covering all 5 escalated cites (was 5 separate calls)
    assert all(SupportsClaim(v.supports_claim) is SupportsClaim.SUPPORTS for v in verdicts)


def test_full_text_escalation_skips_off_topic_abstract(monkeypatch):
    """A detail claim whose cited abstract is clearly off-topic is NOT escalated — no
    full-text fetch (reading the body of an off-topic paper won't help)."""
    from citation_verifier.backends.relevance_judge import LLMRelevanceJudge
    from citation_verifier.schema import SupportsClaim
    from citation_verifier.stages.relevance import RelevanceVerdict

    j = LLMRelevanceJudge(settings=None)
    fetched: list[int] = []
    monkeypatch.setattr(j, "_full_text_for", lambda resolved: (fetched.append(1), "x")[1])
    monkeypatch.setattr(j, "_judge_citation_chunk", lambda chunk: {})
    items = [{
        "cite_key": "a", "claim_id": "c1",
        "claim": "Model achieves 92 F1 accuracy on the SQuAD benchmark dataset",   # detail
        "abstract": "A study of medieval poetry and its rhyme schemes in old manuscripts.",  # off-topic
        "resolved": object(),
    }]
    verdicts = [RelevanceVerdict(supports_claim=SupportsClaim.INCONCLUSIVE)]
    j._escalate_full_text(items, verdicts)
    assert fetched == []  # off-topic abstract -> no full-text fetch
    assert SupportsClaim(verdicts[0].supports_claim) is SupportsClaim.INCONCLUSIVE  # unchanged


def test_full_text_escalation_caps_distinct_cites(monkeypatch):
    """At most ``escalate_max_cites`` distinct papers are fetched, even when more
    citations qualify — the per-paper cost cap."""
    from citation_verifier.backends.relevance_judge import LLMRelevanceJudge
    from citation_verifier.schema import SupportsClaim
    from citation_verifier.stages.relevance import RelevanceVerdict

    j = LLMRelevanceJudge(settings=None)
    j.escalate_max_cites = 2
    fetched: list[int] = []
    monkeypatch.setattr(j, "_full_text_for", lambda resolved: (fetched.append(1), "[Results] F1 92 on the dataset")[1])
    monkeypatch.setattr(
        j, "_judge_citation_chunk",
        lambda chunk: {ck: {cid: RelevanceVerdict(supports_claim="supports")
                            for _i, cid, _c in grp["members"]} for ck, grp in chunk},
    )
    claim = "Model achieves 92 F1 accuracy on the SQuAD benchmark dataset"
    abstract = "We evaluate models on the SQuAD benchmark and report F1 accuracy."  # on-topic
    items = [{"cite_key": f"c{i}", "claim_id": f"q{i}", "claim": claim, "abstract": abstract,
              "resolved": object()} for i in range(4)]
    verdicts = [RelevanceVerdict(supports_claim=SupportsClaim.INCONCLUSIVE) for _ in range(4)]
    j._escalate_full_text(items, verdicts)
    assert len(fetched) == 2  # capped at 2 distinct papers (4 qualified)
    assert sum(SupportsClaim(v.supports_claim) is SupportsClaim.SUPPORTS for v in verdicts) == 2


def test_the_introduction_after_a_contents_list_and_in_journal_style():
    from citation_verifier.grounding.fulltext import introduction_of

    prose = "Machine learning predictions are increasingly employed by downstream decision makers.\n" * 8
    html_like = (
        "Report Issue\nBack to Abstract\nAbstract\n1 Introduction\nOur Contributions.\n2 Background\n"
        "2.1 Setup\nAbstract text here.\n1 Introduction\n" + prose + "2 Background\nOther section.\n"
    )
    assert introduction_of(html_like).startswith("Machine learning predictions")
    journal = "Keywords — x, y.\n1 | INTRODUCTION\n" + prose + "2 | METHODS\nNot this.\n"
    got = introduction_of(journal)
    assert got.startswith("Machine learning predictions") and "Not this" not in got
