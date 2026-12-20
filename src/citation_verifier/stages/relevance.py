"""
relevance — STEP 2 (Relevance & Justification + Priority).

:func:`fill_relevance` decides whether the cited work supports the *specific*
claim it is attached to, sets the citation's priority (obligatory vs helpful),
and attaches the evidence + justification backing the verdict. It fills:

    record.supports_claim : supports | partial | does_not | inconclusive
    record.priority       : obligatory | helpful
    record.evidence       : the abstract/snippet the verdict rests on
    record.confidence     : 0..1
    record.model_tier     : which routed model produced the judgement

This is the stage where the **LLM / verify-citations skill** does its work. To
keep core import-safe and offline-runnable, the LLM is injected as an optional
``judge`` callable (a clean injection point — the agentic backend wires a real,
two-tier-routed judge here). Without a judge, a deterministic fallback runs:

  - **Priority** is inferred from cue words in the claim sentence (a method/
    baseline/dataset/"X showed that" => obligatory; survey/"see also"/background
    => helpful). This is a coarse but honest heuristic, not a hidden LLM.
  - **Supports-claim** ABSTAINS to ``inconclusive`` unless a retrieved abstract is
    available; with an abstract present but no judge, it still abstains rather
    than guess (the skill's "never decide relevance without reading" rule). The
    abstract is recorded as evidence so a later judge pass can adjudicate.

Per docs/decisions-phy.md: a relevance verdict must rest on *retrieved* evidence
(the resolved abstract), never on model memory; absent evidence => ``inconclusive``.

Degrade-not-crash: any judge/processing error sets ``record.error`` and leaves
``supports_claim`` at ``inconclusive``.

NOTE on the "construct-a-skill / justification" direction (SKILL.md): the judge
callable is the seam for the relevance-justification skill — it receives the
claim + the retrieved abstract and returns a verdict with a quoted justification,
which we store in ``record.notes`` and ``record.evidence``.
"""

from __future__ import annotations

import os
import re
from typing import Protocol, runtime_checkable

from ..grounding.names import same_person
from ..grounding.title_match import same_title_as_parsed
from ..interfaces import Resolver
from ..schema import (
    CitationRecord,
    Evidence,
    ModelTier,
    Priority,
    Resolved,
    SupportsClaim,
)


@runtime_checkable
class RelevanceJudge(Protocol):
    """Injection point for the LLM / verify-citations relevance skill.

    A judge takes the claim sentence and the retrieved abstract (+ optional
    cited/canonical metadata) and returns a structured verdict. Implementations
    live in the backends layer (lazy SDK import); this module never imports one.
    """

    def __call__(
        self,
        *,
        claim: str,
        abstract: str,
        cited_title: str = "",
        resolved_title: str = "",
        resolved: object | None = None,
    ) -> RelevanceVerdict: ...


class RelevanceVerdict:
    """Plain result object a :class:`RelevanceJudge` returns.

    Kept as a small concrete class (not a dataclass import dance) so backends can
    construct it without importing pydantic; all fields are optional with sane
    defaults so a partial judge response still degrades cleanly.
    """

    __slots__ = ("supports_claim", "priority", "confidence", "justification", "model_tier", "basis", "missing", "evidence_quote")

    def __init__(
        self,
        supports_claim: SupportsClaim | str = SupportsClaim.INCONCLUSIVE,
        priority: Priority | str | None = None,
        confidence: float | None = None,
        justification: str = "",
        model_tier: ModelTier | str = ModelTier.JUDGE,
        evidence_quote: str = "",
    ) -> None:
        self.supports_claim = SupportsClaim(supports_claim)
        self.priority = Priority(priority) if priority is not None else None
        self.confidence = confidence
        self.justification = justification
        self.model_tier = ModelTier(model_tier)
        # The passage the judge says its verdict rests on (verbatim; validated before use).
        self.evidence_quote = evidence_quote
        # What the judge was shown, for the report's "(based on …)" label; None = abstract.
        self.basis: str | None = None
        # True when no judgement was made at all (the judge's answer left this claim out,
        # or there was nothing to judge from) — a placeholder, not a verdict.
        self.missing = False


# Cue words for the deterministic priority heuristic (lowercased substrings).
_OBLIGATORY_CUES = (
    "we use",
    "we adopt",
    "we extend",
    "we build on",
    "based on",
    "baseline",
    "compared to",
    "compared with",
    "outperform",
    "state-of-the-art",
    "we follow",
    "dataset",
    "benchmark",
    "showed that",
    "demonstrated that",
    "proved",
    "as shown in",
    "introduced by",
    "proposed by",
)
_HELPFUL_CUES = (
    "see also",
    "for a survey",
    "survey",
    "overview",
    "background",
    "for example",
    "e.g.",
    "among others",
    "inter alia",
    "for instance",
)


def fill_relevance(
    record: CitationRecord, *, resolver: Resolver, judge: RelevanceJudge | None = None
) -> CitationRecord:
    """Fill ``supports_claim`` / ``priority`` / ``evidence`` / ``confidence``.

    Args:
        record: a record that has (ideally) already passed
            :func:`citation_verifier.stages.correctness.fill_correctness`, so
            ``record.resolved.abstract`` may be available as evidence.
        resolver: the :class:`Resolver` Protocol object (used as a fallback to
            retrieve an abstract if correctness did not populate one).
        judge: optional LLM relevance judge (the skill seam). ``None`` => the
            deterministic fallback runs (priority heuristic + abstain on support).

    Returns:
        The same record, mutated in place. On any error, ``record.error`` is set
        and ``supports_claim`` is left at ``inconclusive`` (degrade-not-crash).
    """
    try:
        return _fill_relevance(record, resolver=resolver, judge=judge)
    except Exception as exc:  # noqa: BLE001 — degrade-not-crash
        record.error = f"relevance: {exc!r}"
        record.supports_claim = SupportsClaim.INCONCLUSIVE
        return record


def _fill_relevance(
    record: CitationRecord, *, resolver: Resolver, judge: RelevanceJudge | None
) -> CitationRecord:
    # Always set a priority (coarse heuristic; a judge may override below).
    record.priority = _infer_priority(record.claim.text)

    # A table/figure citation is a table cell/caption, not a prose claim — do not judge
    # its relevance. SKIPPED (not "inconclusive"): no verdict, excluded from the
    # distribution and listed in a separate report appendix.
    if record.in_table:
        record.supports_claim = SupportsClaim.SKIPPED
        return record

    abstract = _retrieve_abstract(record, resolver)

    if judge is not None:
        verdict = judge(
            claim=record.claim.text,
            abstract=abstract,
            cited_title=record.cited_as.title or "",
            resolved_title=(record.resolved.title if record.resolved else "") or "",
            resolved=record.resolved,
        )
        record.supports_claim = verdict.supports_claim
        if verdict.priority is not None:
            record.priority = verdict.priority
        record.confidence = verdict.confidence
        record.model_tier = verdict.model_tier
        if verdict.justification:
            record.notes = (record.notes + "\n" if record.notes else "") + verdict.justification
        if abstract:
            record.evidence = _add_evidence(record.evidence, _abstract_evidence(record, abstract))
        return record

    # Deterministic fallback: no judge => abstain on support, but keep evidence.
    record.model_tier = ModelTier.NONE
    if abstract:
        record.evidence = _add_evidence(record.evidence, _abstract_evidence(record, abstract))
    # Honest abstain: support requires reading, which only the judge does.
    record.supports_claim = SupportsClaim.INCONCLUSIVE
    record.confidence = None
    return record


def fill_relevance_batch(
    records: list[CitationRecord], *, resolver: Resolver, judge_batch
) -> list[CitationRecord]:
    """Batched STEP 2: judge many records in one go (the judge chunks internally).

    For each record we set the priority heuristic and retrieve its abstract, then
    hand the whole list to ``judge_batch`` — a callable taking
    ``[{"claim","abstract","resolved"}]`` and returning a list of
    :class:`RelevanceVerdict` aligned to the input. Verdicts are applied back in
    place. Degrade-not-crash: on a batch error every record abstains to
    ``inconclusive``; a missing/`None` verdict abstains that one record.

    This exists so an LLM judge pays the per-call SDK/session overhead once per
    chunk instead of once per citation (see backends/relevance_judge.py).
    """
    if not records:
        return records

    # Table citations are table cells/captions, not prose claims — never judge
    # them; leave inconclusive (their extraction note already explains why). Judge
    # only the rest, and keep all records for the return.
    judged = [rec for rec in records if not rec.in_table]
    for rec in records:
        if rec.in_table:
            rec.priority = _infer_priority(rec.claim.text)
            rec.supports_claim = SupportsClaim.SKIPPED  # table/figure: no verdict, see appendix
    if not judged:
        return records

    items: list[dict] = []
    for rec in judged:
        rec.priority = _infer_priority(rec.claim.text)
        abstract = _retrieve_abstract(rec, resolver)
        # cite_key + claim_id let a batched judge group claim-sites by citation and
        # send each citation's evidence once (see backends/relevance_judge.py).
        items.append(
            {
                "cite_key": rec.cite_key,
                "claim_id": rec.claim_id,
                "claim": rec.claim.text,
                "abstract": abstract,
                "resolved": rec.resolved,
                "cited_work": _cited_work(rec),
                "marker": _marker(rec),
            }
        )

    try:
        verdicts = judge_batch(items)
    except Exception as exc:  # noqa: BLE001 — degrade-not-crash
        for rec in judged:
            rec.error = (rec.error + "; " if rec.error else "") + f"relevance batch: {exc!r}"
            rec.supports_claim = SupportsClaim.INCONCLUSIVE
        return records

    # Stage 2: re-judge the abstract-uncertain verdicts against full-text chunks.
    verdicts, escalated = _escalate_to_full_text(judged, verdicts, judge_batch)

    for pos, (rec, item, verdict) in enumerate(zip(judged, items, verdicts, strict=False)):
        if verdict is None:
            rec.supports_claim = SupportsClaim.INCONCLUSIVE
            continue
        rec.supports_claim = verdict.supports_claim
        if verdict.priority is not None:
            rec.priority = verdict.priority
        rec.confidence = verdict.confidence
        rec.model_tier = verdict.model_tier
        if verdict.justification:
            if pos in escalated:
                from ..grounding.fulltext import PREVIEW_LABEL  # noqa: PLC0415

                sec, notes = escalated[pos]
                what = "the cited work's first pages" if PREVIEW_LABEL in notes else "full text"
                basis = (f"{what} §{sec}" if sec else what) + notes
            else:
                basis = getattr(verdict, "basis", None) or "abstract only"
            note = f"(based on {basis}) {verdict.justification}"
            rec.notes = (rec.notes + "\n" if rec.notes else "") + note
        if item["abstract"]:
            rec.evidence = _add_evidence(rec.evidence, _abstract_evidence(rec, item["abstract"]))
    return records


# ───────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────
def _infer_priority(claim_text: str) -> Priority:
    """Coarse obligatory/helpful inference from claim-sentence cue words."""
    text = (claim_text or "").lower()
    if not text:
        return Priority.HELPFUL
    if any(cue in text for cue in _HELPFUL_CUES) and not any(c in text for c in _OBLIGATORY_CUES):
        return Priority.HELPFUL
    if any(cue in text for cue in _OBLIGATORY_CUES):
        return Priority.OBLIGATORY
    return Priority.HELPFUL


def _retrieve_abstract(record: CitationRecord, resolver: Resolver) -> str:
    """Prefer an abstract already on ``record.resolved``; else try the resolver.

    The correctness stage may have set aside what the resolver returns for this
    reference — rejected it as another work, or replaced it with the work's own page. A
    second resolution then returns that record again, and its abstract is another work's.
    So the abstract is taken from it only when it is the work ``record.resolved`` names,
    and not at all when correctness looked and accepted nothing.
    """
    if record.resolved and record.resolved.abstract:
        return record.resolved.abstract
    if record.resolved is None and record.metadata_issues:
        return ""  # correctness ran and abstained (its note says why)
    reference = (record.cited_as.raw or record.cited_as.title or "").strip()
    if not reference:
        return ""
    try:
        resolved = resolver.resolve(record.cite_key, reference)
    except Exception:  # noqa: BLE001
        return ""
    if not (resolved and resolved.abstract):
        return ""
    if record.resolved is None:  # correctness skipped: backfill
        record.resolved = resolved
        return resolved.abstract
    return resolved.abstract if _same_work(record.resolved, resolved) else ""


_ARXIV_STEM_RE = re.compile(r"v\d+$", re.IGNORECASE)


def _same_work(a: Resolved, b: Resolved) -> bool:
    """Do two records name one work? Identifiers decide when both carry one.

    Else the titles, by the fixed title rules (:mod:`grounding.title_match`), never a
    similarity score: one record's title is the other's — or the other's with text a
    repository glued on after it ("… particle numbers. University Research Archive"), or
    its main title or subtitle alone — and the author lists name a person in common (by
    the name rules: "Petar M. Djuric" is "Petar M. Djurić"), whatever their order, which
    a repository page does not keep. A part of a title by other people is another work:
    "Fifteen years later" (Weeke, Strömgren) is the subtitle of "A tutorial on particle
    filtering and smoothing: Fifteen years later" (Doucet, Johansen). Without authors to
    compare, the whole titles must be one title.
    """
    if a.doi and b.doi:
        return a.doi.strip().lower() == b.doi.strip().lower()
    if a.arxiv_id and b.arxiv_id:
        return _ARXIV_STEM_RE.sub("", a.arxiv_id.strip()) == _ARXIV_STEM_RE.sub("", b.arxiv_id.strip())
    if not ((a.title or "").strip() and (b.title or "").strip()):
        return False
    people_a = [x for x in a.authors or [] if (x or "").strip()]
    people_b = [x for x in b.authors or [] if (x or "").strip()]
    parts = bool(people_a and people_b)
    if not (same_title_as_parsed(a.title, b.title, parts=parts) or same_title_as_parsed(b.title, a.title, parts=parts)):
        return False
    return not parts or any(same_person(x, y) for x in people_a for y in people_b)


def _abstract_evidence(record: CitationRecord, abstract: str) -> Evidence:
    src = ""
    if record.resolved:
        src = record.resolved.doi or record.resolved.arxiv_id or record.resolved.url or (
            record.resolved.source or ""
        )
    return Evidence(
        kind="abstract",
        source=str(src or "structured"),
        quote=_snippet(abstract),
        url=record.resolved.url if record.resolved else None,
    )


_FULLTEXT_CHUNKS = 8  # claim-relevant chunks per escalated citation, for a paper too long to send whole
# Up to this length the WHOLE paper is the evidence. Chunks picked by word overlap with
# the claim missed the one sentence that settled it — "temperature scaling does not change
# the argmax, so accuracy is unaffected" shares few words with "leaves top-1 predictions
# unchanged" — and five such claims stayed "inconclusive" with the paper in hand.
_WHOLE_PAPER_CHARS = 100_000


def _escalate_to_full_text(
    records: list[CitationRecord], verdicts: list, judge_batch
) -> tuple[list, dict[int, tuple[str, str]]]:
    """Stage 2: re-judge abstract-uncertain records against the cited paper's full text.

    Escalates the verdicts the abstract can't be trusted on — ``inconclusive``,
    ``does_not`` (the body often supports a claim the abstract omits), and
    ``partial`` on a methods/data/results claim — by fetching the cited paper's full
    text, selecting the few claim-relevant chunks, and re-judging them in one batched
    call. A clear abstract-level ``supports`` is terminal and is not escalated.
    Returns the (mutated) verdict list plus ``{pos: (section_heading, source_notes)}`` for
    every record re-judged on full text (for the basis label + provenance). Fail-soft: a record with
    no id / no fetchable text / a judge error keeps its Stage-1 verdict.
    """
    from ..grounding.fulltext import (
        PREVIEW_LABEL,
        FullTextResult,
        full_text_with_trail,
        select_evidence_chunks,
        source_notes,
        split_sections,
    )

    # fetch each cited paper at most once per run; value carries text + provenance
    fulltext_cache: dict[str, FullTextResult] = {}
    esc_items: list[dict] = []
    esc_meta: list[tuple[int, str, str, str, str]] = []
    for pos, (rec, verdict) in enumerate(zip(records, verdicts, strict=False)):
        if verdict is None:
            continue
        sc = getattr(verdict.supports_claim, "value", verdict.supports_claim)
        # Escalate to full text when the abstract is not enough to be confident:
        #   - inconclusive: the abstract couldn't decide;
        #   - does_not: the most consequential verdict — the body often supports a
        #     claim the abstract never mentions, so confirm before accusing of miscite;
        #   - partial: "related but weaker than the claim" said on an abstract and an
        #     introduction is a statement about what those two parts contain. It was
        #     escalated only for claims a keyword list took for methods/data/results, and
        #     a third of one batch's pairs stopped at "partial" with the body unread.
        #   - supports: the same second reading. Escalating every verdict but this one gave
        #     the others a second draw towards "supports" and this one none away from it,
        #     so the verdicts leant towards "supports". (ESCALATE_SUPPORTS=0 restores the
        #     cheaper, one-sided behaviour.)
        escalate = sc in (
            SupportsClaim.INCONCLUSIVE.value, SupportsClaim.DOES_NOT.value, SupportsClaim.PARTIAL.value
        ) or (sc == SupportsClaim.SUPPORTS.value and _escalate_supports())
        if not escalate:
            continue
        # Full-text source, by precision/cost (each cited paper fetched once), through
        # the same cascade the judge reads the introduction from:
        #   1. arXiv e-print/HTML/PDF by id;
        #   2. the record's link — a PDF, or a page that links the work's PDF;
        #   3. the open-access cascade by DOI (OpenAlex / Unpaywall / landing page);
        #   4. a web search for a free, title-verified PDF (when a search is wired).
        # A scan is read by a model when the run installed a reader.
        res = rec.resolved
        if not res:
            continue
        cited_title = res.title or rec.cited_as.title or ""
        key = (
            res.arxiv_id
            or res.url
            or (f"doi:{res.doi}" if res.doi else "")
            or (f"search:{cited_title}" if cited_title else "")
        )
        if not key:
            continue
        if key not in fulltext_cache:
            try:
                fulltext_cache[key] = full_text_with_trail(res)
            except Exception:  # noqa: BLE001 — fail soft: the stage-1 verdict stands
                fulltext_cache[key] = FullTextResult("")
        ftr = fulltext_cache[key]
        if not ftr:
            continue
        from ..grounding.targeted_pdf import evidence_for_claim

        targeted = evidence_for_claim(ftr.url, rec.claim.text)
        sections = split_sections(ftr.text)
        # What counts as the work's full text, so that "searched, not found" may be said of
        # it: the complete text; for a long book, the pages selected for the claim; a scan
        # read up to the OCR page cap. Not a publisher's preview, which is only the first
        # pages, nor excerpts picked from a long text.
        whole = PREVIEW_LABEL not in (ftr.source or "") and (
            targeted is not None or len(ftr.text) <= _WHOLE_PAPER_CHARS
        )
        if targeted is not None:
            if not targeted['text']:
                verdicts[pos] = RelevanceVerdict(
                    SupportsClaim.INCONCLUSIVE,
                    justification='Relevant pages could not be extracted: ' + targeted['reason'],
                )
                continue
            heading = 'selected PDF pages ' + ', '.join(map(str, targeted['pages']))
            chunks = [(heading, targeted['text'])]
            evidence = ('[the pages of the cited work selected for this claim (PDF pages '
                        + ', '.join(map(str, targeted['pages'])) + f" of {targeted.get('total_pages', '?')}"
                        + '), read as its text for this claim]\n' + targeted['text'])
        elif len(ftr.text) <= _WHOLE_PAPER_CHARS:
            # A publisher's preview is the first pages: called the complete text, what it
            # does not say would read as what the work does not say.
            head = (
                "[the first pages of the cited work only — a publisher preview; the rest "
                "of the work was not available]"
                if PREVIEW_LABEL in (ftr.source or "")
                else "[text of the cited work, read from its scanned pages]"
                if 'were not read]' in ftr.text
                else "[complete text of the cited paper]"
            )
            evidence = f"{head}\n{ftr.text}"
        else:
            chunks = select_evidence_chunks(rec.claim.text, sections, k=_FULLTEXT_CHUNKS)
            if not chunks:
                continue
            evidence = "\n\n".join(f"[{h or 'body'}] {c}" for h, c in chunks)
        esc_items.append(
            {
                "cite_key": rec.cite_key,
                "claim_id": rec.claim_id,
                "claim": rec.claim.text,
                "abstract": evidence,
                "resolved": rec.resolved,
                "cited_work": _cited_work(rec),
                "marker": _marker(rec),
                # The whole work, not excerpts or a preview: only then can "searched, not
                # found" be said of it.
                "full_text": whole,
            }
        )
        source_text = targeted['text'] if targeted is not None else ftr.text
        source_label = ftr.source
        if targeted is not None:
            source_label += ' (selected PDF pages ' + ', '.join(map(str, targeted['pages'])) + ')'
        esc_meta.append((pos, evidence, source_text, source_label, ftr.url))

    if not esc_items:
        return verdicts, {}
    try:
        esc_verdicts = judge_batch(esc_items)
    except Exception:  # noqa: BLE001 — degrade-not-crash: keep the Stage-1 verdicts
        return verdicts, {}

    escalated: dict[int, tuple[str, str]] = {}  # pos -> (section heading, source notes)
    for (pos, evidence, source_text, source, url), v2 in zip(esc_meta, esc_verdicts, strict=False):
        # A claim the full-text answer left out keeps its first verdict: "the judge
        # returned no verdict" replaced a real one in an earlier run.
        if v2 is None or getattr(v2, "missing", False):
            continue
        verdicts[pos] = v2
        # A preview is not the whole work and a transcription is not the printed text:
        # the basis says so.
        # The evidence shown is the passage the judge names, once it is found in what the
        # judge was given and in the source itself (a context header is not source text).
        quote = _validated_quote(getattr(v2, "evidence_quote", ""), evidence)
        quote = _validated_quote(quote, source_text)
        notes = source_notes(source)
        if quote:
            records[pos].evidence = _add_evidence(
                records[pos].evidence,
                Evidence(kind="full_text", source=f"{source or 'full text'} (judge-selected passage)",
                         quote=quote, url=url or (records[pos].resolved.url if records[pos].resolved else None)),
            )
        else:
            # A heuristic excerpt can be unrelated to a whole-paper verdict. Do not
            # present one as the judge's evidence, or invent a section attribution.
            notes += "; no validated judge-selected quotation available"
        escalated[pos] = ("", notes)
    return verdicts, escalated


def _escalate_supports() -> bool:
    """Whether abstract-level ``supports`` verdicts get the full-text reading too."""
    return os.environ.get("ESCALATE_SUPPORTS", "1").strip().lower() not in ("0", "false", "no", "off")


def _cited_work(rec: CitationRecord) -> str:
    """The cited work as the reference list gives it — "Vaswani et al., 'Attention is all
    you need', 2017" — so the judge knows which work a citation is (the evidence alone
    does not say, and a sentence can cite several)."""
    c = rec.cited_as
    title = c.title or (rec.resolved.title if rec.resolved else "") or ""
    names = [a for a in c.authors or [] if (a or "").strip()]
    who = (names[0] + (" et al." if len(names) > 1 else "")) if names else ""
    bits = [b for b in (who, f"'{title}'" if title else "", str(c.year or "")) if b]
    return ", ".join(bits)


def _marker(rec: CitationRecord) -> str:
    """How the claim text marks this citation, when that can be told: ``[12]`` for the
    numbered reference ``ref-12`` whose number the claim prints."""
    m = re.fullmatch(r"ref-(\d{1,3})", rec.cite_key or "")
    if not m:
        return ""
    n = m.group(1)
    for group in re.findall(r"\[([\d,;\s–-]+)\]", rec.claim.text or ""):
        nums: set[str] = set()
        for part in re.split(r"[,;]", group):
            ends = [x for x in re.split(r"\s*[–-]\s*", part.strip()) if x.isdigit()]
            if len(ends) == 2 and int(ends[0]) <= int(ends[1]) and int(ends[1]) - int(ends[0]) < 50:
                nums |= {str(k) for k in range(int(ends[0]), int(ends[1]) + 1)}
            nums |= set(ends)
        if n in nums:
            return f"[{n}]" if group.strip() == n else f"[{group.strip()}] (reference {n})"
    return ""


def _validated_quote(quote: str, evidence: str) -> str:
    """Check occurrence, not entailment; only whitespace differences are ignored.

    Check the exact supplied context (including the long-paper excerpt path), not
    unseen parts of a retrieved paper. Reject invented/ellipsis-spliced text and
    overlong quotations instead of silently substituting or truncating them.
    """
    if not isinstance(quote, str):
        return ""
    quote = " ".join(quote.split())
    if not 20 <= len(quote) <= 2000:
        return ""
    return quote if quote in " ".join(evidence.split()) else ""


def _add_evidence(items: list[Evidence], new: Evidence) -> list[Evidence]:
    for e in items:
        if e.kind == new.kind and e.source == new.source and e.quote == new.quote:
            return items
    return items + [new]


def _snippet(text: str, limit: int = 600) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    return text[:limit] + ("…" if len(text) > limit else "")
