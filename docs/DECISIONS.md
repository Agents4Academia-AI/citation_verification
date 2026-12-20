# Team decisions

The high-level decisions the team agreed at initialization, adapted to the
**realized** repo structure. Promoted from [`decisions-phy.md`](decisions-phy.md)
(kept verbatim as the proposal-of-record / provenance). Tags: **[frozen]** =
decided and locked at init (changing needs team sign-off); **[open]** = proposal
still under discussion (these were the `[change]` items in the proposal).

## 1. Where the contract lives — [frozen]

`CitationRecord` lives in **`src/citation_verifier/schema.py`** (pydantic v2) and
is mirrored by a committed, language-agnostic JSON Schema at
**`spec/v0.1/record.schema.json`**. Both, plus
`src/citation_verifier/interfaces.py` and
`.claude/skills/verify-citations/SKILL.md`, are the **frozen seam**. The four
modules import the schema/interfaces and nothing else of each other.
`make schema` regenerates the spec and CI fails on drift
(`tests/test_schema.py::test_committed_spec_matches_model`).

## 2. The record is keyed by `(paper_id, claim_id, cite_key)`, 1:1 with SKILL.md — [frozen]

One record = one `(claim, citation)` pair = one table row. A reference cited in N
places yields N records. The eight SKILL.md columns map 1:1 to schema fields and
no column exists that is not a field. The four enum vocabularies
(`exists` / `supports_claim` / `priority` / `severity`) are token-for-token
identical between `schema.py`, `SKILL.md`, and the renderer; the only
token-vs-string difference is `does_not` → "does not".

## 3. JSON is the source of truth; the table is rendered — [frozen]

The model emits `CitationRecord`s; `render.py` renders the SKILL.md table and the
summary **deterministically**. The model never hand-authors the table. JSON
(`report.json`) is what eval and the dataset consume.

## 4. Severity is derived deterministically — [frozen at init; was [change]]

`severity` is derived from `(exists, supports_claim, priority)` by
`schema.derive_severity()` (e.g. `exists=no → high`; obligatory + `does_not` →
high). *This overrides SKILL.md's free-judged severity* for reproducibility and
agent/gold agreement. The schema still permits a model-judged value (the field
records whichever was used), but the pipeline derives it. Rationale and the full
map are in `schema.py` and `tests/test_schema.py`.

- **[decided 2026-12-07]** *Severity also reads what the correctness stage found.* The
  three axes alone rated a found reference with wrong authors, a wrong year or a DOI
  naming another work `ok`, and an unresolved one `low` whether every source had answered
  or half were down. `derive_severity()` takes two keyword flags, both off by default (a
  caller passing only the axes gets the old map): `metadata_trouble` (found, and
  `metadata_issues` is non-empty) raises an obligatory cite to `medium`, a helpful one to
  `low`; `not_found_after_full_search` (unresolved, and no note says the lookup was
  incomplete — `INCOMPLETE_LOOKUP_PREFIXES`) raises it to `medium`. `record_severity(record)`
  reads both off a record; the backends and the orchestrator use it. Enums and fields are
  unchanged; only the derivation is.

- **[decided 2026-12-08]** *A silent Semantic Scholar does not make a search incomplete when
  Crossref and OpenAlex answered.* Without a key S2 is rate-limited most of the time, and
  its silence alone marked every unfound reference "lookup incomplete" — so
  `not_found_after_full_search`, and the severity above, changed with the rate limit from
  run to run. Crossref and OpenAlex hold what S2 indexes (publishers' records, arXiv;
  OpenAlex also books and working papers), so when both answered the search counts as
  complete and the note names S2 as covered (`MultiSourceResolver.covered_sources`). Every
  other source must still answer for itself. Rules: `docs/matching-rules.md` §8.

## 5. One unit of work, degrade-not-crash, resumable — [frozen]

The orchestrator (`run_verification`) maps over `(claim, citation)` pairs with
bounded context. A stuck/failed pair degrades to a single `unresolved/inconclusive` row (its
`error` field set) and the run continues. Per-paper artifacts land under
`papers/<paper_id>/`.

## 6. Multi-source resolver; "never from memory"; web as the last resort — [frozen]

`lookup_paper` evolved into a **multi-source resolver** (`grounding/`) with a
`source → dimension` map in `config/sources.yaml`: correctness from Crossref +
arXiv (keyless floor) + optional OpenAlex (DBLP dropped: it answers every request
from the deployment network with a bot-check page); relevance signal (abstract /
citation-intent) from optional Semantic Scholar. Match cascade **DOI > arXiv-id >
title**: the cited title by fixed rules, never a similarity score, with the first author
(one person by the name rules) deciding among records of that title
([`matching-rules.md`](matching-rules.md) §3); the LLM only adjudicates the title tier
against *retrieved* fields. Years are not reported (§6). The cited URL is read, not just
validated (below).

- **[frozen]** The abstain rule: `unresolved/inconclusive` beats guessing; a web hit alone
  never upgrades `unresolved/inconclusive → yes` without a corroborating structured record.
  One exception: a work that lives only on the web (software, a blog post, a model card, a
  leaderboard, a report) exists when its own page is found, its title matches, and the page
  itself names a cited author — in its author tags or the byline beside the title (an
  organisation: the site it owns); a name elsewhere on the page does not count. Its
  authors and year are what the page states, compared with the citation like a record's,
  never copied from it. **[decided 2026-10-27]**
- **[decided 2026-12-07]** *Fixed rules close the audit's loopholes* (all in
  `docs/matching-rules.md`): titles that print different numbers are two works; a record by
  other people needs the whole cited title (a subtitle alone no longer names it, though it
  still does when the people agree); a reference that names nobody is found only by its own
  title, in a year at most two off, and a year never corroborates a candidate on its own; a
  cited name past the end of the record's list is reported (unless the record has 100+
  names), and so is a list cut short without "et al."; a year finding stands unless a
  version that exists has the cited year (each arXiv revision, the DOI's record, the
  venue's year, other indexes) — "a preprint may have been revised later" no longer answers
  it; a printed DOI, arXiv id or URL is checked as what it names (unregistered, another
  work, nonexistent, dead); a page that shows only a name vouches for no subtitle.
- **[decided 2026-12-07]** *A cached answer is the answer of the code that gave it.* Disk
  caches of resolutions and lookups are keyed by a hash of the grounding modules' source
  (`resolve_cache.code_fingerprint()`) and by whether Semantic Scholar is keyed, so a code
  change or a new key retires old entries without anyone bumping a label. A source that
  failed is not cached as "nothing found" within a run either: it is asked again, and its
  failure is recorded, so "searched, not found" is said only after a search that ran.
- **[decided 2026-11-23]** *A citation is held against the version it cites.* An index
  serves one version of a work, and a citation of another was reported as wrong: an
  earlier arXiv revision's author order or title, the preprint's year printed with the
  journal, an index's misspelling of a name that arXiv spells as cited. On a disagreement
  the correctness stage asks the resolver for the other versions — every arXiv revision as
  read off arXiv's own pages, the first arXiv version (by the record's id, or by its title
  and first author), the publisher's record behind its DOI — and a citation that matches
  one is not reported; an evidence note says which version it follows. Notes are evidence,
  not `metadata_issues`, so "clean" still means no finding. Among records alike in title,
  authors and year window, the one at the venue the reference names, then of its exact
  year, is chosen. A dead link counts only when the citation printed it. Rules:
  `docs/matching-rules.md` §3–§6.
- **[decided 2026-11-21]** *The URL a citation prints is read, never trusted for
  answering.* A live address used to make a reference exist, with the citation's own
  title, authors and year copied in as the record — so invented references with
  `example.com`, an IEEE number or another paper's arXiv id passed. Now the work is the
  index record behind an identifier in the URL (held to the resolver's rules), or the page
  when it shows the cited title (fixed rules: `docs/matching-rules.md` §5). Unlike a page
  found by web search, the page at the cited URL need not name a cited author — the
  citation itself points there — but its authors are then only what its tags state, and a
  page that states none leaves the cited authors unchecked, saying so in the evidence.
- **[decided 2026-10-26]** *Web search is the last resort, on by default*
  (`ENABLE_WEB_SEARCH`, `WEB_SEARCH_MAX_LOOKUPS`). Only for a reference no index placed (or
  whose only candidate was rejected), and only in runs that use a model. A model with web
  search (`backends/web_search.py`) names the result URLs that are the work's pages — only
  URLs its searches returned; code (`grounding/web_lookup.py`) reads them: an identifier in
  the URL or the page is fetched from its index and matched by the resolver's gates, else
  the page itself must pass the title + authorship rule above (a listing in the issuing
  institution's report list counts the same way: title, author and date of the entry). Found nowhere, the reference stays
  `unresolved`, with "not found on the web either — likely fabricated, check by hand"
  (only when no source failed); `exists = no` is still never set automatically.

## 7. Two interchangeable backends + per-run cost accounting — [frozen]

Same input, same output schema, two backends behind the `VerificationBackend`
seam: **`agentic`** (explicit staged pipeline) and **`claude_code`**
(skill-driven, grounded, concurrent judge; lazy SDK import). `backends/usage.py` records
`RunUsage` per run and per `ModelTier`, so the two are compared on quality **and
token/cost**.

## 8. Two-tier model routing — [frozen mechanism; [open] which models]

Routing happens at pass boundaries, never mid-loop: a cheap `bulk` tier for
correctness, a strong `judge` tier for relevance, logged per record
(`model_tier`). `MODEL_BULK` / `MODEL_JUDGE` are env-overridable with a per-run
USD ceiling (`COST_CEILING_USD`). Single-model is acceptable for the demo.

- **[decided 2026-12-07]** *The judge's label is its own, and "not found" needs the whole
  text.* No keyword in a justification overrides the label any more ("nothing contradicts
  the claim" once turned `supports` into `does_not`). A `does_not` names its basis —
  `contradicts`, `off_topic` or `not_found_in_full_text` — and the justification is
  prefixed with it; "searched, not found" said of an abstract or excerpts becomes
  `inconclusive`. The judge is told which work a citation is (authors, title, year) and the
  marker the claim prints for it, since one sentence can cite several. `supports` verdicts
  get the full-text reading too, as the others always did (`ESCALATE_SUPPORTS=0` restores the
  cheaper one-sided escalation), and the Messages API path asks for temperature 0 (falling
  back if a model refuses it; the Agent SDK path cannot set it).

## 9. LaTeX-first ingestion — [frozen]

The arXiv LaTeX e-print is the primary path (`.bbl`/`.bib` + each `\cite`
call-site → deterministic `claim_id` + claim text/section); PDF-via-`Read` is the
fallback. Extraction is its own checkpoint emitting record stubs before any
verification — and gives a well-defined eval join key.

## 10. Eval is the scoring boundary — [frozen]

The agent never imports `evals/` and vice versa. `evals/run_eval.py` joins agent
`report.json` to gold on `(paper_id, claim_id, cite_key)`, validates against the
spec, and reports correctness P/R/F1 (positive class = fabricated/wrong-metadata),
relevance macro-F1, priority accuracy + obligatory-F1, and abstention/calibration
(`unresolved/inconclusive` is a first-class scored label). Headline = correctness-F1.

## 11. Anti-circularity for gold — [frozen]

The gold oracle must **not** reuse the agent's resolver (`grounding/`) or the
agent's judge model. Gold is built from a *different* resolver / human
adjudication and records its provenance (`Labels.provenance`). Otherwise
correctness P/R measures self-agreement, not accuracy. Enforced for the smoke
gold by `tests/test_eval.py::test_smoke_gold_has_labels_and_provenance`.

## 12. Two-tier eval data — [frozen]

A small in-repo **smoke** set (`evals/smoke/gold.jsonl`, ≥3 fabricated + ≥3
wrong-metadata) runs in CI for fast contract-regression; the full
CitationHallucinationBench lives off-repo on `/scratch`
(`CHBENCH_DATA_DIR`). Green smoke = schema-valid + non-trivial correctness-F1.

## 13. Dataset mirrors the schema 1:1 — [frozen]

`src/chbench/` builds gold as `CitationRecord`s whose `labels` block carries the
truth — agent output and gold agree by construction. Seeds: the GPTZero natural
hallucination lists (NeurIPS 2025, ICLR 2026) plus collected PDFs/arXiv source.
See [`DATASET.md`](DATASET.md).

## 14. STEP 3 (comparison objectiveness) is reserved — [frozen seam]

`CitationRecord.compared_against` and `stages/comparison.py` exist now (n/a for
the MVP) so comparison-objectiveness lands later without a breaking schema change.

## Open questions still on the table (from the proposal, decide together)

1. Per-pair verification: one SDK sub-agent call or a batch of N? Correctness +
   relevance one call or two? (needs a spike on a ~60-ref paper.)
2. API keys: register shared S2 / OpenAlex keys before forking, or ship the demo
   on the keyless Crossref + arXiv floor and treat keyed sources as a
   post-demo upgrade.
3. Eval scoring constants: the abstention-aware reward/penalty for `unresolved/inconclusive`,
   confidence semantics (per-axis vs per-record), and whether correctness-F1
   splits into fabrication vs perturbed-metadata sub-scores.
4. Relevance gold source for the headline: human adjudication (small, trusted) vs
   a different-model LLM judge (scalable, weaker).
5. Cost ceiling per paper (~$0.50 for the demo?) and the total hackathon budget.

> The `[open]` items above (exact model choices) are for team discussion at merge, not
> unilateral overrides of `SKILL.md`.
