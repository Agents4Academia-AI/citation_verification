"""
relevance_judge — the LLM relevance judge for STEP 2 (the `agentic` backend seam).

The deterministic `agentic` backend abstains on relevance unless a judge is wired
into `stages.relevance`. This module provides that judge. It decides whether a
cited paper supports the SPECIFIC claim it is attached to, judging ONLY from
retrieved text — never model memory:

  - **L0** — the cited paper's abstract (always available from grounding).
  - **L1** — abstract + the cited paper's Introduction, read from its full text through
    every channel the project has (arXiv, the record's link and the PDF it leads to, the
    DOI's open-access copy; a scan is read by a model when the run installs a reader).
    With no abstract and no Introduction, the opening of the text stands in.

A verdict the first pass could not settle is re-judged on the full text by
:func:`citation_verifier.stages.relevance.fill_relevance_batch` (the whole paper when it
is short enough). With no text at all, the judge abstains and says what was tried.

**Two transports (chosen by auth).** The judge needs an LLM but reaches it two
ways:

  - **messages** — the direct Anthropic *Messages API* (`anthropic` SDK). Used
    when an ``ANTHROPIC_API_KEY`` is configured. This is the cheaper per-token
    path: a plain stateless request, so it avoids the Agent SDK's per-call Claude
    Code SESSION overhead (~tens of k tokens), and it lets us prompt-cache the
    static judge instructions (``cache_control`` on the system block).
  - **query** — the Agent SDK ``query()`` loop. The keyless Claude Code
    SUBSCRIPTION path (the raw Messages API has no subscription auth), kept as the
    floor so the judge still runs with no key.

**Batching + concurrency.** Each transport re-pays a fixed per-call overhead, so
:meth:`LLMRelevanceJudge.judge_batch` judges a whole chunk of citations in ONE
call (default ``_BATCH_SIZE``) — overhead paid ``ceil(N / batch)`` times, not
``N``. Chunks and the best-effort arXiv intro fetches both run concurrently
(bounded), and intros are de-duplicated by arXiv id so a paper cited many times
is fetched once.

Auth: the SDK/`anthropic` client use ``ANTHROPIC_API_KEY`` if one is configured
(env or ``.env``), else the authenticated Claude Code SUBSCRIPTION via ``query()``
— default (no key) is the subscription (see
:func:`citation_verifier.config.apply_auth`). Both SDKs are lazy imports: with
neither available, :func:`build_relevance_judge` returns ``None`` and the agentic
backend falls back to its honest deterministic abstain (the keyless floor stays up).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from typing import Any

from ..config import apply_auth
from ..errors import ModelUnavailable
from ..grounding.paper_lookup import substantive_abstract as _substantive_abstract
from ..interfaces import RunUsage
from ..schema import ModelTier, Priority, SupportsClaim
from ..stages.relevance import RelevanceVerdict
from .usage import usage_from_message, usage_from_result_message

_HTTP_TIMEOUT = 20
# How the Agent SDK labels a call that never reached the model for lack of access, and
# what the CLI says in that case when the label is missing (older SDKs).
_UNAVAILABLE_KINDS = frozenset({"authentication_failed", "billing_error"})
_UNAVAILABLE_TEXT = re.compile(
    r"(?i)failed to authenticate|oauth (?:access )?token|invalid (?:x-)?api[ -]key|"
    r"please run /login|credit balance is too low"
)
_INTRO_CAP = 2500
# What a first-pass verdict rested on, by evidence level.
_BASIS = {"L1": "abstract + introduction", "OPEN": "the opening of the cited work's text"}
_BATCH_SIZE = 40  # citations judged per LLM call (amortizes per-call overhead)
_CHUNK_CONCURRENCY = 4  # chunks judged in parallel (bounded to respect rate limits)
_INTRO_CONCURRENCY = 8  # arXiv intro fetches in flight at once (pure HTTP)


def build_relevance_judge(settings: Any | None = None) -> LLMRelevanceJudge | None:
    """Return an :class:`LLMRelevanceJudge`, or ``None`` if no LLM transport is available.

    Picks the transport by auth (see module docstring): the direct Messages API
    when an API key is configured and ``anthropic`` is importable, else the Agent
    SDK ``query()`` subscription path. ``None`` means "no judge" — the caller
    (agentic) keeps its honest deterministic abstain, so the keyless floor still
    runs with both SDKs absent.
    """
    mode = _select_mode(settings)
    if mode is None:
        return None
    return LLMRelevanceJudge(settings=settings, mode=mode)


def _select_mode(settings: Any | None) -> str | None:
    """Pick the LLM transport: prefer the cheaper Messages API when a key exists."""
    if _has_api_key(settings) and _module_available("anthropic"):
        return "messages"
    if _module_available("claude_agent_sdk"):
        return "query"
    return None


def _has_api_key(settings: Any | None) -> bool:
    """True when an Anthropic API key is configured (settings or environment)."""
    return bool(_setting(settings, "anthropic_api_key", None) or os.environ.get("ANTHROPIC_API_KEY"))


def _module_available(name: str) -> bool:
    """True if a module can be imported (lazy probe; never raises)."""
    try:
        __import__(name)
        return True
    except Exception:
        return False


class LLMRelevanceJudge:
    """Callable relevance judge satisfying ``stages.relevance.RelevanceJudge``.

    Single-call (``__call__``) and batched (``judge_batch``) entry points share
    one LLM round-trip per chunk (:meth:`_judge_chunk`), which accumulates REAL
    token/cost usage into :attr:`usage` (the agentic backend folds this into the
    run's accounting). ``mode`` selects the transport (``"messages"`` | ``"query"``).
    """

    def __init__(self, *, settings: Any | None = None, mode: str = "query") -> None:
        self.settings = settings
        self.mode = mode
        self.model = _setting(settings, "model_judge", "claude-opus-4-8")
        self.batch_size = int(_setting(settings, "relevance_batch_size", _BATCH_SIZE) or _BATCH_SIZE)
        self.chunk_concurrency = int(
            _setting(settings, "judge_concurrency", _CHUNK_CONCURRENCY) or _CHUNK_CONCURRENCY
        )
        self.calls = 0  # number of LLM invocations (= chunks)
        self.usage = RunUsage(backend="agentic", model=self.model)
        # Single-record calls only (``__call__``): detail claims (method/dataset/metric/
        # result/config) that come back partial/inconclusive on abstract+intro are re-judged
        # once on full-text excerpts. The batched path leaves this to its caller.
        self.escalate_full_text = bool(_setting(settings, "escalate_full_text", True))
        # Cost cap: fetch full text for at most this many distinct citations per paper
        # (the highest-ROI ones — most pending detail claims first). <=0 = unlimited.
        _mc = _setting(settings, "escalate_max_cites", 8)
        self.escalate_max_cites = int(_mc) if _mc is not None else 8
        # Guards usage/calls accumulation and the intro/full-text caches across threads.
        self._lock = threading.Lock()
        self._intro_cache: dict[str, str] = {}  # arXiv stem -> intro text ("" if none)
        self._ft_cache: dict[str, Any] = {}  # full-text key -> FullTextResult
        self._client: Any = None  # lazily-built anthropic client (messages mode)
        self._no_temperature = False  # the model refused a temperature once: ask without
        self._sent = threading.local()  # what this thread's last Messages call sent (for the audit)
        # Why the model cannot be reached, once a call has said so (expired login,
        # rejected key, no credit). Set once; every later call then fails at once instead
        # of repeating a request that cannot succeed.
        self.unavailable = ""

    def _guard(self) -> None:
        if self.unavailable:
            raise ModelUnavailable(self.unavailable)

    def _mark_unavailable(self, reason: str) -> ModelUnavailable:
        with self._lock:
            self.unavailable = self.unavailable or " ".join(str(reason).split())[:300]
        return ModelUnavailable(self.unavailable)

    # ── single-record entry (the per-record seam) ───────────────────
    def __call__(
        self,
        *,
        claim: str,
        abstract: str,
        cited_title: str = "",
        resolved_title: str = "",
        resolved: Any = None,
    ) -> RelevanceVerdict:
        items = [{"claim": claim, "abstract": abstract, "resolved": resolved}]
        out = self.judge_batch(items)
        # This single-record seam has no stage-level full-text pass, so the judge runs its
        # own, on excerpts. The batched path does not: fill_relevance_batch re-judges on
        # the whole paper, and an excerpt verdict after it would overwrite that one.
        if self.escalate_full_text and not self.unavailable:
            self._escalate_full_text(items, out)
        return out[0]

    # ── batched entry: GROUPED BY CITATION (evidence sent once per cite) ──
    def judge_batch(self, items: list[dict]) -> list[RelevanceVerdict]:
        """Judge many claim-sites, grouped by citation so evidence is sent once.

        ``items``: ``[{"cite_key", "claim_id", "claim", "abstract", "resolved"}]`` —
        one per claim-site. Relevance is genuinely per-claim, but a citation's
        evidence (abstract+intro) is a property of the cited PAPER. So we group by
        ``cite_key`` and send each citation's evidence to the model ONCE alongside
        all of its claims, instead of re-sending the same abstract per pair (the
        cost/latency lever ported from the claude_code backend). Returns a list of
        :class:`RelevanceVerdict` aligned to ``items``.

        Citations with no retrievable evidence abstain all their claims (no model
        call); a chunk failure degrades every claim in it to ``unresolved/inconclusive``.
        """
        # Warm the intro cache once (dedup'd by arXiv id + fetched in parallel).
        self._prefetch_intros(items)

        # Group claim-sites by citation; assemble each citation's evidence ONCE.
        groups: dict[str, dict] = {}
        order: list[str] = []
        for idx, it in enumerate(items):
            ck = it.get("cite_key") or f"__row{idx}"  # ungrouped fallback (e.g. __call__)
            grp = groups.get(ck)
            if grp is None:
                evidence, level = self._assemble_evidence(it.get("abstract") or "", it.get("resolved"))
                grp = groups[ck] = {
                    "evidence": evidence, "members": [], "level": level,
                    "abstract": it.get("abstract") or "", "resolved": it.get("resolved"),
                    "cited_work": it.get("cited_work") or "", "marker": it.get("marker") or "",
                    "full_text": bool(it.get("full_text")),
                }
                order.append(ck)
            grp["members"].append((idx, it.get("claim_id") or str(idx), it.get("claim") or ""))

        verdicts: list[RelevanceVerdict | None] = [None] * len(items)

        # Citations with no evidence abstain all their claims (no model call).
        todo: list[str] = []
        for ck in order:
            if groups[ck]["evidence"].strip():
                todo.append(ck)
            else:
                why = self._no_text_reason(groups[ck]["abstract"], groups[ck]["resolved"])
                for idx, _cid, _c in groups[ck]["members"]:
                    verdicts[idx] = _abstain(why)

        # Chunk by CITATION; one LLM call per chunk, chunks judged concurrently.
        # Batched by count AND by size: a citation's evidence can now be its whole paper,
        # and forty of those are not one request.
        def judge(cks_wanted: list[str]) -> dict[str, dict[str, RelevanceVerdict]]:
            chunk_lists = list(
                _chunks_by_budget(cks_wanted, lambda ck: len(groups[ck]["evidence"]), self.batch_size, _BATCH_CHARS)
            )
            results = _parallel_map(
                chunk_lists,
                lambda cks: self._judge_citation_chunk([(ck, groups[ck]) for ck in cks]),
                self.chunk_concurrency,
            )
            got: dict[str, dict[str, RelevanceVerdict]] = {}
            for part in results:
                for ck, per_claim in (part or {}).items():
                    got.setdefault(ck, {}).update(per_claim)
            return got

        def unanswered(got: dict, cks: list[str]) -> list[str]:
            return [
                ck for ck in cks
                if any(cid not in got.get(ck, {}) for _i, cid, _c in groups[ck]["members"])
            ]

        got = judge(todo)
        # A chunk whose reply could not be read, or that left claims out, is asked once
        # more for what is missing: a malformed reply to one call is not a finding about
        # the citations in it.
        missing = unanswered(got, todo)
        if missing and not self.unavailable:
            again = judge(missing)
            for ck in missing:
                got[ck] = {**again.get(ck, {}), **got.get(ck, {})}
        for ck in todo:
            per_claim = got.get(ck, {})
            for idx, cid, _c in groups[ck]["members"]:
                verdicts[idx] = per_claim.get(cid) or _abstain(
                    f"not judged — the model could not be reached ({self.unavailable})"
                    if self.unavailable else "batch judge returned no verdict"
                )
                basis = _BASIS.get(groups[ck].get("level") or "")
                if basis and verdicts[idx] is not None:
                    verdicts[idx].basis = basis + self._source_note(groups[ck]["resolved"])

        # No full-text pass here: the caller (fill_relevance_batch) re-judges what this
        # pass leaves uncertain on the whole paper. Running the excerpt pass here as well
        # replaced that whole-paper verdict with one formed on three short excerpts.
        return [v if v is not None else _abstain("no verdict") for v in verdicts]

    # ── evidence (L0 / L1) ───────────────────────────────────────────
    def _assemble_evidence(self, abstract: str, resolved: Any) -> tuple[str, str]:
        text = (abstract or "").strip()
        if not _substantive_abstract(text, _title_of(resolved)):
            # A series' boilerplate is a placeholder, not an abstract: "This paper presents
            # research carried out at CIRANO and aims at encouraging discussion and comment."
            # was all one record carried, and the judge, reading it as off-topic evidence,
            # said the paper "does not support" three claims it had never seen. A short
            # abstract that is about the work is kept.
            text = ""
        intro = self._intro_for(resolved)
        if intro:
            return ((text + "\n\n[Introduction]\n" + intro).strip(), "L1")
        if not text:
            # No abstract and no section headed Introduction — a short report, a book
            # chapter, a transcribed scan: its opening is what it says it is about.
            opening = re.sub(r"\s+", " ", self._full_text_for(resolved) or "").strip()
            if opening:
                cut = opening[:_INTRO_CAP] + ("…" if len(opening) > _INTRO_CAP else "")
                return ("[Opening of the text]\n" + cut, "OPEN")
        return (text, "L0")

    def _no_text_reason(self, abstract: str, resolved: Any) -> str:
        """Why a citation has nothing to judge from: the record's abstract, then each
        full-text channel asked and what it gave (read from the per-run cache, so no
        fetch is repeated)."""
        has = bool((abstract or "").strip())
        head = (
            "the record's abstract is a placeholder, not about the work" if has
            else "the record has no abstract"
        )
        if resolved is None:
            return f"no text of the cited work to judge from: {head}, and nothing identifies the work to fetch it"
        with self._lock:
            got = self._ft_cache.get(_paper_key(resolved))
        tried = "; ".join(getattr(got, "tried", ()) or ())
        return f"no text of the cited work to judge from: {head}" + (
            f"; full text not found — {tried}" if tried else ""
        )

    def _source_note(self, resolved: Any) -> str:
        """What qualifies the full text the verdict rests on — a publisher's preview (the
        first pages only), a model's transcription of a scan — or ``""``."""
        from ..grounding.fulltext import source_notes  # noqa: PLC0415

        with self._lock:
            got = self._ft_cache.get(_paper_key(resolved)) if resolved is not None else None
        return source_notes(getattr(got, "source", "") or "")

    def _intro_for(self, resolved: Any) -> str:
        """The cited paper's Introduction (L1 evidence), from its full text.

        It used to come from arXiv's HTML rendering alone: papers before late 2023 have
        none, and where one existed its table of contents was taken for the section — 0
        and 23 characters for two of the most-cited papers in one batch. Now it is read
        from the full text, which every channel of the project can supply (arXiv source
        or PDF, an open-access copy by URL or DOI), and that text is kept for the
        full-text pass.
        """
        from ..grounding.fulltext import introduction_of  # noqa: PLC0415

        key = _paper_key(resolved)
        if not key:
            return ""
        with self._lock:
            if key in self._intro_cache:
                return self._intro_cache[key]
        intro = introduction_of(self._full_text_for(resolved), _INTRO_CAP)
        with self._lock:
            self._intro_cache[key] = intro
        return intro

    def _prefetch_intros(self, items: list[dict]) -> None:
        """Fetch every distinct, not-yet-cached paper's introduction concurrently."""
        todo: list[Any] = []
        seen: set[str] = set()
        for it in items:
            resolved = it.get("resolved")
            key = _paper_key(resolved)
            if not key or key in seen:
                continue
            seen.add(key)
            with self._lock:
                cached = key in self._intro_cache
            if not cached:
                todo.append(resolved)
        if todo:
            _parallel_map(todo, self._intro_for, _INTRO_CONCURRENCY)

    # ── full-text escalation (L2): detail claim still partial/inconclusive ──
    def _escalate_full_text(self, items: list[dict], verdicts: list[RelevanceVerdict]) -> None:
        """Re-judge DETAIL claims (method/dataset/metric/result/config) that came back
        ``partial``/``inconclusive`` on abstract+intro against full-text excerpts.

        In place. Best-effort: any fetch/parse/judge failure keeps the abstract-only
        verdict, so escalation only ever *adds* coverage (and makes the does_not
        "searched, not found" case reachable). Two phases: full text is fetched
        per citation concurrently, then the citations are re-judged in BATCHES
        (``batch_size`` per LLM call, like the main pass) — far fewer round-trips
        than one call per citation.
        """
        cand = [
            i
            for i, v in enumerate(verdicts)
            if v
            and getattr(v.supports_claim, "value", v.supports_claim)
            in (SupportsClaim.PARTIAL.value, SupportsClaim.INCONCLUSIVE.value)
            and _is_detail_claim(items[i].get("claim") or "")
            # Skip clearly off-topic papers: if the abstract shares almost nothing with
            # the claim, its body won't contain the claim either — don't spend a fetch.
            and not _abstract_off_topic(items[i].get("claim") or "", items[i].get("abstract") or "")
        ]
        if not cand:
            return
        by_ck: dict[str, list[int]] = {}
        for i in cand:
            by_ck.setdefault(items[i].get("cite_key") or f"__row{i}", []).append(i)
        # Cost cap: fetch full text for at most ``escalate_max_cites`` distinct papers,
        # keeping the highest-ROI ones (most pending detail claims first).
        if 0 < self.escalate_max_cites < len(by_ck):
            by_ck = dict(
                sorted(by_ck.items(), key=lambda kv: len(kv[1]), reverse=True)[: self.escalate_max_cites]
            )

        # Phase 1 — fetch full text + select claim-relevant chunks PER citation,
        # concurrently (the slow network step). Build one (cite_key, group) payload
        # each; skip cites with no fetchable text or no relevant chunks.
        def _build(pair: tuple[str, list[int]]):
            from ..grounding.fulltext import select_evidence_chunks, split_sections

            ck, idxs = pair
            full = self._full_text_for(items[idxs[0]].get("resolved"))
            if not full:
                return None
            sections = split_sections(full)
            chunks: list[tuple[str, str]] = []
            members = []
            for idx in idxs:
                claim = items[idx].get("claim") or ""
                members.append((idx, items[idx].get("claim_id") or str(idx), claim))
                chunks += select_evidence_chunks(claim, sections, k=3, max_chars=600)
            evidence = _format_chunks(chunks)
            if not evidence.strip():
                return None
            return (ck, {"evidence": evidence, "members": members})

        payloads = [
            p for p in _parallel_map(list(by_ck.items()), _build, self.chunk_concurrency) if p
        ]
        if not payloads:
            return

        # Phase 2 — judge the escalated citations in BATCHES (batch_size cites per
        # LLM call, like the main pass) instead of one call per citation; chunks run
        # concurrently. Same verdicts, far fewer round-trips.
        idx_by: dict[tuple[str, str], int] = {
            (ck, cid): idx for ck, grp in payloads for idx, cid, _c in grp["members"]
        }
        chunk_lists = list(_chunks(payloads, self.batch_size))
        results = _parallel_map(
            chunk_lists, lambda chunk: self._judge_citation_chunk(chunk), self.chunk_concurrency
        )
        for got in results:
            for ck, per_claim in (got or {}).items():
                for cid, nv in per_claim.items():
                    idx = idx_by.get((ck, cid))
                    if nv and idx is not None:  # full-text verdict supersedes abstract-only
                        verdicts[idx] = nv

    def _full_text_for(self, resolved: Any) -> str:
        """Cached full text for a resolved paper, through the project's whole cascade.

        The cache keeps the whole result — its provenance, or what was tried when there is
        no text — for the abstain reason and the basis label.
        """
        from ..grounding.fulltext import FullTextResult, full_text_with_trail  # noqa: PLC0415

        key = _paper_key(resolved)
        if not key:
            return ""
        with self._lock:
            if key in self._ft_cache:
                return self._ft_cache[key].text
        try:
            search = getattr(self, "fulltext_searcher", None)
            got = full_text_with_trail(resolved, search=search) if search else full_text_with_trail(resolved)
        except Exception as exc:  # noqa: BLE001 — fail soft: the abstract still stands
            got = FullTextResult("", tried=(f"fetching failed ({type(exc).__name__})",))
        with self._lock:
            self._ft_cache[key] = got
        return got.text

    # ── one chunk of CITATIONS -> {cite_key: {claim_id: verdict}} ─────
    def _judge_citation_chunk(
        self, chunk: list[tuple[str, dict]]
    ) -> dict[str, dict[str, RelevanceVerdict]]:
        """Judge a chunk of citations in one call: evidence once, a verdict per claim."""
        payload = []
        for ck, grp in chunk:
            row: dict[str, Any] = {"cite_key": ck}
            if grp.get("cited_work"):
                row["cited_work"] = grp["cited_work"]
            if grp.get("marker"):
                row["marker"] = grp["marker"]
            row["evidence"] = grp["evidence"]
            row["claims"] = [{"claim_id": cid, "claim": c} for (_i, cid, c) in grp["members"]]
            payload.append(row)
        user = (
            "Judge each citation's claims using ONLY that citation's evidence "
            "text.\n" + json.dumps(payload, ensure_ascii=False)
        )
        # Output is one verdict per CLAIM, so size the cap by total claims in the chunk.
        n_claims = sum(len(grp["members"]) for _ck, grp in chunk)
        from .judge_audit import JudgeAudit

        audit = JudgeAudit(_setting(self.settings, "judge_audit_dir", None), {
            "model": self.model, "transport": self.mode, "system": _GROUP_SYSTEM,
            "user": user, "max_tokens": _max_output_tokens(n_claims) if self.mode == "messages" else None,
            # What is asked for; response.json says what was sent (a model that refuses a
            # temperature is asked without one).
            "temperature": 0.0 if self.mode == "messages" and not self._no_temperature else None,
            "evidence": JudgeAudit.evidence_hashes(payload),
            "scope": "Exact application prompts; excludes SDK-added instructions and credentials.",
        })
        try:
            if self.mode == "messages":
                text = self._run_messages(_GROUP_SYSTEM, user, _max_output_tokens(n_claims))
            else:
                import claude_agent_sdk as sdk

                apply_auth(self.settings)  # API key if configured, else the subscription
                text = asyncio.run(self._run_query(sdk, _GROUP_SYSTEM, user))
            audit.write("response.json", {"text": text, "temperature_sent": getattr(self._sent, "temperature", None)})
            got = _parse_group_verdicts(text)
        except Exception as exc:
            # Exception messages can contain provider headers or credentials.
            audit.write("error.json", {"type": type(exc).__name__})
            raise
        # "Searched, not found" is a verdict about a whole text. Given an abstract, an
        # introduction or a handful of excerpts, the judge has not searched the work, and
        # the rubric's answer is "inconclusive".
        for ck, grp in chunk:
            if grp.get("full_text"):
                continue
            for cid, v in (got.get(ck) or {}).items():
                if v.supports_claim is SupportsClaim.DOES_NOT and v.justification.lower().startswith(NOT_FOUND_BASIS):
                    got[ck][cid] = RelevanceVerdict(
                        supports_claim=SupportsClaim.INCONCLUSIVE, priority=v.priority, confidence=v.confidence,
                        justification=f"not in the text read (not the whole work): {v.justification}",
                        model_tier=v.model_tier,
                    )
        return got

    # ── transport: direct Messages API (cheaper per-token path) ───────
    def _run_messages(
        self, system: str, user: str, max_tokens: int, prefix: str = ""
    ) -> str:
        """One Messages API round-trip; records real usage. No agent session.

        The static system block carries a ``cache_control`` breakpoint so it is
        prompt-cached across chunks. (Caching only engages above the model's
        minimum cacheable prefix; the dominant saving here is simply NOT paying the
        Agent-SDK session overhead the ``query()`` path incurs.) No thinking/effort
        params: this is a bounded JSON classification, kept lean for cost/latency.

        ``prefix`` is material that is long, constant across a series of questions and
        placed AFTER the instructions: a whole cited paper, asked about one column at a
        time. It gets its own ``cache_control`` breakpoint, so the second and later
        questions about the same paper re-use the cached prefix instead of re-sending it.
        """
        self._guard()
        client = self._anthropic_client()
        blocks = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        if prefix:
            blocks.append(
                {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}
            )
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": blocks,
            "messages": [{"role": "user", "content": user}],
        }
        # The same evidence and claim should get the same verdict: sample at temperature 0
        # where the model takes a temperature (one that does not is asked without it, once
        # told so).
        if not self._no_temperature:
            request["temperature"] = 0.0
        self._sent.temperature = request.get("temperature")
        try:
            try:
                resp = client.messages.create(**request)
            except Exception as exc:
                if "temperature" in request and type(exc).__name__ == "BadRequestError" and "temperature" in str(exc).lower():
                    with self._lock:
                        self._no_temperature = True
                    request.pop("temperature")
                    self._sent.temperature = None
                    resp = client.messages.create(**request)
                else:
                    raise
        except Exception as exc:
            # A rejected key or a forbidden model is not a transient failure.
            if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                raise self._mark_unavailable(f"{type(exc).__name__}: {exc}") from exc
            raise
        with self._lock:
            self.usage.add(usage_from_message(resp, self.model, "agentic"))
            self.calls += 1
        if getattr(resp, "stop_reason", None) == "max_tokens":
            # The permissive parser can salvage complete objects from a truncated
            # array. They are only a prefix, not a completed judgment of the batch.
            # Surface a run error instead of accepting that prefix and rejudging
            # whichever citations happened to fall after the output boundary.
            raise self._mark_unavailable(
                f"incomplete Messages API judgment: output token limit ({max_tokens}) reached; "
                "increase the response allowance or reduce the judgment batch size"
            )
        return "".join(
            getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text"
        )

    def _anthropic_client(self) -> Any:
        """Lazily build (once) the anthropic client; reused across chunks/threads."""
        with self._lock:
            if self._client is None:
                import anthropic

                key = _setting(self.settings, "anthropic_api_key", None)
                self._client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
            return self._client

    # ── transport: Agent SDK query() (subscription floor) ─────────────
    async def _run_query(self, sdk: Any, system: str, user: str) -> str:
        options = _judgement_options(sdk, system, self.model)
        self._guard()
        out: list[str] = []
        usage: RunUsage | None = None
        # When the CLI cannot reach the model it does not raise: it answers with a
        # SYNTHETIC assistant message whose text is the error ("Failed to authenticate.
        # API Error: 401 …") and flags the result. Returned as an answer, that text parses
        # to no verdict at all and the failure vanishes into "inconclusive".
        kind, failure = "", ""
        clipped = False  # the answer stopped at the output limit (see _run_messages)
        try:
            async for message in sdk.query(prompt=user, options=options):
                if isinstance(message, sdk.AssistantMessage):
                    kind = kind or str(getattr(message, "error", "") or "")
                    clipped = clipped or getattr(message, "stop_reason", None) == "max_tokens"
                    for block in message.content:
                        if isinstance(block, sdk.TextBlock):
                            out.append(block.text)
                elif isinstance(message, sdk.ResultMessage):
                    usage = usage_from_result_message(message, self.model, "agentic")
                    clipped = clipped or getattr(message, "stop_reason", None) == "max_tokens"
                    if getattr(message, "is_error", False):
                        failure = str(getattr(message, "result", "") or "") or "".join(out)
        except Exception as exc:
            if not (kind or failure):
                raise
            failure = failure or "".join(out) or str(exc)
        with self._lock:
            if usage is not None:
                self.usage.add(usage)
            self.calls += 1
        if kind or failure:
            said = " ".join((failure or "".join(out)).split())[:300]
            if kind in _UNAVAILABLE_KINDS or _UNAVAILABLE_TEXT.search(said):
                raise self._mark_unavailable(said or kind)
            raise RuntimeError(f"model call failed ({kind or 'error result'}): {said}")
        if clipped:
            # As on the Messages API: a clipped answer is not a judgment of the batch.
            raise self._mark_unavailable(
                "incomplete judgment: the model's output limit was reached; reduce the "
                "judgment batch size"
            )
        return "".join(out)




def _judgement_options(sdk: Any, system: str, model: str) -> Any:
    """Agent-SDK options for ONE answer from the prompt alone.

    The SDK starts a Claude Code session, and a session is an agent: it has the built-in
    tools and it sits in the caller's working directory. ``allowed_tools=[]`` does not
    take the tools away — it only pre-approves none — and in more than half of the judge
    calls of one run the model first went to ``Read`` the project's ``CLAUDE.md`` or the
    verification skill (once it reached for ``Bash``) before answering. That is a judge
    reading the repository's instructions instead of the evidence it was given; it also
    doubled the round-trips, ran some calls out of turns before they answered, and was
    most of what a call cost.

    So: no tools exist (``tools=[]``), no user/project settings are loaded (no
    ``CLAUDE.md``, skills, hooks, plugins), and the session runs in an empty directory.
    Fields an older SDK does not know are left out rather than failing the call.
    """
    import dataclasses
    import tempfile
    from pathlib import Path

    cwd = Path(tempfile.gettempdir()) / "cverify-judge"
    try:
        cwd.mkdir(parents=True, exist_ok=True)
    except OSError:
        cwd = Path(tempfile.gettempdir())
    wanted: dict[str, Any] = {
        "system_prompt": system,
        "tools": [],
        "allowed_tools": [],
        "setting_sources": [],
        "cwd": str(cwd),
        "model": model,
        "max_turns": 2,
    }
    try:
        known = {f.name for f in dataclasses.fields(sdk.ClaudeAgentOptions)}
    except TypeError:
        known = set(wanted)  # not a dataclass (a test double): it takes what it is given
    return sdk.ClaudeAgentOptions(**{k: v for k, v in wanted.items() if k in known})


# ───────────────────────────────────────────────────────────────
# Prompt
# ───────────────────────────────────────────────────────────────
_GROUP_SYSTEM = (
    "You are a citation RELEVANCE judge. You receive a JSON array of CITATIONS; each "
    "has a `cite_key`, `cited_work` (the work as the citing paper's reference list gives "
    "it), sometimes a `marker` (how the claim text marks this citation, e.g. [12]), the "
    "retrieved `evidence` text from the cited work (its abstract, sometimes plus its "
    "introduction, excerpts marked with [section] tags, or its complete text), and a "
    "list of `claims` (each a `claim_id` + the claim text from the citing paper). A "
    "claim may cite several works: judge only what THIS citation is attached to — the "
    "part of the sentence its marker belongs to, or the part a work like `cited_work` "
    "would back — not what the other citations in the sentence are there for. For EACH "
    "claim decide, using ONLY that citation's evidence (never prior knowledge), whether "
    "the cited work supports THAT specific claim. Choose the label by this rubric:\n"
    "- 'supports': the evidence states or backs the specific claimed fact, result, "
    "or method (do not infer from prior knowledge).\n"
    "- 'partial': the evidence is on-topic and related but weaker or narrower than "
    "the claim asserts.\n"
    "- 'does_not': RESERVED for three cases — and you MUST name which in the "
    "justification: (a) CONTRADICTION — the evidence states the opposite of the "
    "claim; (b) OFF-TOPIC / WRONG OBJECT — the cited work is plainly about a "
    "materially different object, task, or domain than the claim, so it cannot back "
    "it (e.g. a text-generation language model cited for a healthcare- or "
    "customer-service-deployment claim); (c) SEARCHED, NOT FOUND — the evidence "
    "includes full-text excerpts ([section] tags) and, having read them, the specific "
    "claimed fact/result is supported NOWHERE in them. Mere ABSENCE of the detail "
    "from an ON-TOPIC abstract is NOT 'does_not' (use 'inconclusive') — but an "
    "abstract that itself shows the work is OFF-TOPIC IS 'does_not' (case b).\n"
    "- 'inconclusive': the work is on the SAME topic as the claim but the specific "
    "detail is absent from the retrieved text (an abstract, or partial excerpts) and "
    "could plausibly appear elsewhere in the paper you could not fully read. This is "
    "the default when you hold only an abstract and cannot confirm the specific "
    "claim — never a soft 'does_not' for an on-topic source.\n"
    "Calibrate to COVERAGE: with only an abstract on an on-topic paper, use "
    "supports/partial if it backs the claim, else 'inconclusive' — do NOT use "
    "'does_not' unless the evidence CONTRADICTS or is clearly OFF-TOPIC. Reserve the "
    "'searched, not found' does_not for when the evidence is the COMPLETE text of the "
    "work ([complete text of the cited paper]); excerpts or a first-pages preview are "
    "not the whole work. For every 'does_not' give `basis`: 'contradicts', 'off_topic' "
    "or 'not_found_in_full_text', and in the justification quote or name what the basis "
    "rests on. The label is yours alone: say 'supports' when the evidence backs the "
    "claim, whatever words your justification uses. "
    "Never guess 'supports'. Classify each claim's "
    "priority: 'obligatory' (the claim depends on this source — a method "
    "used/extended, a baseline, a dataset, a specific result/quote) or 'helpful' "
    "(background / see-also). Do NOT judge existence or metadata — only relevance. "
    "Return ONE JSON array, exactly one object per input CITATION, echoing its "
    "`cite_key`, with one verdict per claim_id: "
    '[{"cite_key":"...","claims":[{"claim_id":"...",'
    '"supports_claim":"supports|partial|does_not|inconclusive",'
    '"basis":"contradicts|off_topic|not_found_in_full_text (does_not only)",'
    '"priority":"obligatory|helpful","confidence":0.0-1.0,'
    '"justification":"one short sentence","evidence_quote":"verbatim passage or empty string"}]}]. '
    'For evidence_quote select a short contiguous passage (about 20–400 characters) from the '
    'supplied evidence that explains YOUR verdict for this claim. Copy it verbatim; no ellipses, '
    'paraphrase, or invented text. For absence/insufficient-evidence judgments, use an empty '
    'string if no particular passage establishes the judgment; do not invent a quotation '
    'to prove absence. A matching quotation is not itself proof of entailment. Output JSON only, no prose.'
)


# ───────────────────────────────────────────────────────────────
# Concurrency (I/O-bound fan-out; stdlib only)
# ───────────────────────────────────────────────────────────────
def _title_of(resolved: Any) -> str:
    """The resolved record's title, whether it is a ``Resolved`` or its dict form."""
    if resolved is None:
        return ""
    if isinstance(resolved, dict):
        return str(resolved.get("title") or "")
    return str(getattr(resolved, "title", "") or "")


def _parallel_map(items: list, fn, max_workers: int) -> list:
    """Run ``fn`` over ``items`` concurrently (I/O-bound); failures map to ``None``.

    Order-preserving. Used for the network-bound steps (arXiv intro fetch, judge
    chunks) so a paper with many citations is not paced one round-trip at a time.
    Degrades to a serial loop for a single item / single worker.
    """
    if not items:
        return []
    workers = max(1, min(int(max_workers), len(items)))
    if workers == 1:
        out = []
        for it in items:
            try:
                out.append(fn(it))
            except Exception:  # noqa: BLE001 — degrade-not-crash per item
                out.append(None)
        return out
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(fn, it) for it in items]
        out = []
        for f in futures:
            try:
                out.append(f.result())
            except Exception:  # noqa: BLE001 — degrade-not-crash per item
                out.append(None)
        return out


def _max_output_tokens(n_items: int) -> int:
    """Output-token cap for a chunk of ``n_items`` verdicts, with headroom (a cap, not a
    spend: an answer cut at the cap is rejected, see :meth:`LLMRelevanceJudge._run_messages`)."""
    return min(16384, max(4096, 256 * n_items))


# ───────────────────────────────────────────────────────────────
# Helpers (pure / network — no SDK), unit-testable offline
# ───────────────────────────────────────────────────────────────
def _setting(settings: Any | None, attr: str, default: Any) -> Any:
    if settings is None:
        return default
    if isinstance(settings, dict):
        return settings.get(attr, default)
    return getattr(settings, attr, default)


_BATCH_CHARS = 240_000  # evidence characters per judge call (~60k tokens)


def _chunks_by_budget(seq: list, size, max_items: int, max_chars: int):
    """Consecutive groups of at most ``max_items`` whose ``size`` sums to at most
    ``max_chars`` — an item bigger than the budget goes alone."""
    group: list = []
    used = 0
    for item in seq:
        n = size(item)
        if group and (len(group) >= max(1, max_items) or used + n > max_chars):
            yield group
            group, used = [], 0
        group.append(item)
        used += n
    if group:
        yield group


def _chunks(seq: list, n: int):
    for i in range(0, len(seq), max(1, n)):
        yield seq[i : i + max(1, n)]


def _abstain(reason: str) -> RelevanceVerdict:
    v = RelevanceVerdict(
        supports_claim=SupportsClaim.INCONCLUSIVE, justification=reason, model_tier=ModelTier.JUDGE
    )
    v.missing = True
    return v


def _is_detail_claim(claim: str) -> bool:
    """A claim about methods/data/metrics/results/config — the answer lives past the
    abstract, so a partial/inconclusive verdict on it warrants full-text escalation.
    Reuses the grounding heuristic that already gates experimental-section retrieval."""
    from ..grounding.fulltext import _needs_experimental

    return _needs_experimental(claim or "")


def _abstract_off_topic(claim: str, abstract: str, thresh: float = 0.12) -> bool:
    """True when the cited ABSTRACT shares almost no content tokens with the claim.

    Such a paper is off-topic for this claim, so reading its body won't help — skip
    the full-text fetch (the abstract-only verdict stands). Conservative: fires only
    on near-zero overlap, and never when there is no abstract to assess.
    """
    from ..grounding.fulltext import _tokens

    if not (abstract or "").strip():
        return False
    ct = _tokens(claim)
    if not ct:
        return False
    return len(ct & _tokens(abstract)) / len(ct) < thresh


def _format_chunks(chunks: list[tuple[str, str]]) -> str:
    """Render selected ``(heading, chunk)`` full-text evidence with ``[section]`` tags
    (deduped) — the [section] markers let the rubric apply its "searched, not found"
    does_not case."""
    seen: set[str] = set()
    out: list[str] = []
    for heading, chunk in chunks:
        c = (chunk or "").strip()
        if not c or c in seen:
            continue
        seen.add(c)
        tag = (heading or "").strip()
        out.append(f"[{tag}]\n{c}" if tag else c)
    return "\n\n".join(out)


_VERDICT_ALIASES = {
    "does not": "does_not",
    "doesnt": "does_not",
    "n/a": "inconclusive",
    "na": "inconclusive",
    "unknown": "inconclusive",
    "unverified": "inconclusive",  # accept the old token; map to the renamed value
}


# A justification that affirms a contradiction ("Contradicts: …", "the evidence
# contradicts the claim") must not be softened to "partial"/"supports" — that is a "does
# not" support. Only that affirmative wording counts: negated or out-of-scope wording
# ("nothing contradicts the claim", "does not support the authors' own corollary") once
# turned a "supports" into "does not support" by a broader keyword rule.
_CONTRADICTION_RE = re.compile(
    r"^contradicts\s*:|\bthe evidence contradicts the claim\b",
    re.IGNORECASE,
)

# What a "does_not" rests on, as the judge names it.
_DOES_NOT_BASES = {
    "contradicts": "contradicts",
    "contradiction": "contradicts",
    "off_topic": "off-topic",
    "off-topic": "off-topic",
    "wrong_object": "off-topic",
    "not_found_in_full_text": "searched full text, not found",
    "searched_not_found": "searched full text, not found",
    "not_found": "searched full text, not found",
}
NOT_FOUND_BASIS = "searched full text, not found"


def _verdict_from_row(data: dict) -> RelevanceVerdict:
    sc = _coerce(SupportsClaim, data.get("supports_claim"), SupportsClaim.INCONCLUSIVE)
    pr = _coerce(Priority, data.get("priority"), None)
    conf = data.get("confidence")
    conf = float(conf) if isinstance(conf, int | float) else None
    justification = str(data.get("justification") or "").strip()
    # A clearly-contradictory justification overrides a soft supports/partial label.
    if sc in (SupportsClaim.SUPPORTS, SupportsClaim.PARTIAL) and _CONTRADICTION_RE.search(justification):
        sc = SupportsClaim.DOES_NOT
    if sc is SupportsClaim.DOES_NOT:
        basis = _DOES_NOT_BASES.get(str(data.get("basis") or "").strip().lower().replace(" ", "_"))
        if basis and not justification.lower().startswith(basis):
            justification = f"{basis}: {justification}" if justification else basis
    return RelevanceVerdict(
        supports_claim=sc,
        priority=pr,
        confidence=conf,
        justification=justification,
        model_tier=ModelTier.JUDGE,
        evidence_quote=data.get("evidence_quote") if isinstance(data.get("evidence_quote"), str) else "",
    )


def _parse_verdict(text: str) -> RelevanceVerdict:
    """Parse a single JSON-object verdict (fail-soft -> abstain)."""
    blob = _first_json(text, "{", "}")
    data: dict = {}
    if blob:
        try:
            parsed = json.loads(blob)
            data = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            data = {}
    return _verdict_from_row(data)


def _parse_batch_verdicts(text: str) -> dict[int, RelevanceVerdict]:
    """Parse a JSON array of verdicts into ``{i: RelevanceVerdict}`` (fail-soft)."""
    blob = _first_json(text, "[", "]")
    out: dict[int, RelevanceVerdict] = {}
    if not blob:
        return out
    try:
        rows = json.loads(blob)
    except json.JSONDecodeError:
        return out
    if not isinstance(rows, list):
        return out
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("i"), int):
            out[row["i"]] = _verdict_from_row(row)
    return out


def _parse_group_verdicts(text: str) -> dict[str, dict[str, RelevanceVerdict]]:
    """Parse the grouped output into ``{cite_key: {claim_id: RelevanceVerdict}}``.

    Mirrors the citation-grouped prompt: a JSON array of citation objects, each
    echoing its ``cite_key`` and carrying one verdict per ``claim_id``. Fail-soft:
    a garbled chunk yields ``{}`` (callers then abstain); a citation/claim missing
    its id is skipped (that claim abstains).

    The citation objects are read wherever they stand, not only inside a well-formed
    array: a reply that dropped the opening ``[`` used to be read from the first bracket
    it did contain — one citation's list of claims — and every citation of the chunk came
    back "no verdict".
    """
    out: dict[str, dict[str, RelevanceVerdict]] = {}
    for row in _citation_objects(text):
        per_claim: dict[str, RelevanceVerdict] = {}
        for cl in row.get("claims") or []:
            if isinstance(cl, dict) and isinstance(cl.get("claim_id"), str):
                per_claim[cl["claim_id"]] = _verdict_from_row(cl)
        out[row["cite_key"]] = per_claim
    return out


def _citation_objects(text: str) -> list[dict]:
    """Every JSON object in ``text`` that carries a ``cite_key``, outermost first."""
    decoder = json.JSONDecoder()
    rows: list[dict] = []
    text = text or ""
    pos = text.find("{")
    while pos != -1:
        try:
            value, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            value, end = None, pos + 1
        if isinstance(value, dict) and isinstance(value.get("cite_key"), str):
            rows.append(value)
            pos = text.find("{", end)  # its claims are inside it; skip past them
        else:
            pos = text.find("{", pos + 1)
    return rows


def _coerce(enum_cls: Any, value: Any, default: Any) -> Any:
    if value is None:
        return default
    raw = str(value).strip().lower()
    token = _VERDICT_ALIASES.get(raw, raw.replace(" ", "_").replace("-", "_"))
    try:
        return enum_cls(token)
    except ValueError:
        return default


def _first_json(text: str, opener: str, closer: str) -> str | None:
    """Return the JSON value in ``text`` that starts with ``opener`` (prefers a fenced block).

    Found by decoding at each ``opener`` rather than by taking the first opener and the
    last closer: a preamble that mentions "[6, 7]" or a trailing remark with a bracket in
    it moved that span off the real answer, the whole chunk failed to parse, and every
    claim in it — up to forty citations — came back "no verdict". For an array, the
    answer is the first one that holds an object.
    """
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(.+?)\s*```", text, flags=re.DOTALL)
    decoder = json.JSONDecoder()
    for candidate in ([fence.group(1)] if fence else []) + [text]:
        start = candidate.find(opener)
        while start != -1:
            try:
                value, end = decoder.raw_decode(candidate, start)
            except json.JSONDecodeError:
                value = None
            if isinstance(value, dict) or (
                isinstance(value, list) and any(isinstance(v, dict) for v in value)
            ):
                return candidate[start:end]
            start = candidate.find(opener, start + 1)
    # Nothing decodes: hand back the outermost span as before, for the caller to reject.
    candidate = fence.group(1) if fence else text
    s, e = candidate.find(opener), candidate.rfind(closer)
    return candidate[s : e + 1] if s != -1 and e > s else None


def _paper_key(resolved: Any) -> str:
    """One key per cited paper, whatever identifies it (for the per-run caches)."""
    if resolved is None:
        return ""
    stem = _arxiv_stem(resolved)
    if stem:
        return f"arxiv:{stem}"
    for field in ("doi", "url", "title"):
        value = (getattr(resolved, field, "") or "").strip()
        if value:
            return f"{field}:{value.lower()}"
    return ""


def _arxiv_stem(resolved: Any) -> str:
    """The version-stripped arXiv id of a resolved record, or '' if none."""
    arxiv_id = getattr(resolved, "arxiv_id", None) if resolved is not None else None
    return str(arxiv_id).split("v")[0] if arxiv_id else ""


__all__ = ["build_relevance_judge", "LLMRelevanceJudge"]
