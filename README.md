# RefWarden

> Given an arXiv link or a PDF, **verify the citations in a paper draft** and emit a
> verification table: which references are real, whether their metadata is correct,
> and whether each cited paper actually supports the claim it is attached to.

Built during [Agents4Academia](https://github.com/Agents4Academia-AI), 14–26 June 2026.

---

## What it does

Three checks (the Notion plan), each grounded in **retrieved evidence, never model
memory**. The method and the frozen output table live in
[`SKILL.md`](.claude/skills/verify-citations/SKILL.md).

| Step | Question it answers | Output fields |
|---|---|---|
| **1 — Reality & Accuracy** | Is the citation real? Are authors / venue / year / title right? Does the cited URL resolve? | `exists`, `metadata_issues` |
| **2 — Relevance & Justification** | Does the cited paper actually support the claim? Is it obligatory or just helpful? | `supports_claim`, `priority` + a quoted justification |
| **3 — Objectiveness** *(reserved seam)* | For obligatory baselines, were they actually compared against? | `compared_against` |

## How it works

The unit of work is **one `(claim, citation)` pair** — a reference cited in N
places becomes N rows (it can be obligatory in one spot, background in another).
Each pair flows through a deterministic pipeline:

```
arXiv id/URL · PDF (local file or URL) · LaTeX source .zip/.tar.gz
  → ingest       → PaperSource (paper_id, work_dir, tex_available?)
  → extract      → LaTeX .bbl/.bib + \cite sites (PDF fallback) → record stubs
  → correctness  → resolve DOI > arXiv-id > title (fixed rules); validate URL → exists, metadata_issues
  → relevance    → judge the claim against the retrieved abstract / full text → supports_claim, priority
  → tables       → each ✓/✗ of a related-work comparison table vs. the paper its row cites
  → render       → the SKILL.md table + report.json (+ tables.json) under papers/<paper_id>/
```

**Comparison tables.** A citation inside a table is not a sentence, so the prose
pipeline skips it — and a related-work table ("prior method R has / lacks property
D") is exactly where a paper positions itself against the work it cites. Those cells
are verified as part of every run: the column's meaning is recovered from the paper's
own text, the cited paper is read whole, and each cell gets a verdict (`supported`,
`contradicted`, `may_not_support`, `unverifiable`; the middle two are reported together
as *flagged for review*). Results tables (numbers) are never touched, nor are tables
with no cited rows. The table pass shares the prose pass's references and resolutions,
so a citation is the same paper in a table as in a sentence. Turn it off with
`--tables off` / `ENABLE_TABLE_VERIFICATION=false`, or run it alone with
`--tables only` (see Quickstart).

A stuck pair degrades to one `unresolved` / `inconclusive` row and the run
continues. The full layered design, the `(claim, citation)` data flow, and the
extension seams are in **[`docs/architecture.md`](docs/architecture.md)**.

**Backend.** The default is **`agentic`** — the explicit, deterministic staged
pipeline above, with two-tier model routing (`MODEL_BULK` for correctness,
`MODEL_JUDGE` for relevance). A second backend, `claude_code` (a skill-driven
concurrent judge), lives behind the same `VerificationBackend` seam for a
quality/cost comparison and is opt-in via `--backend claude_code`; both emit the
identical schema.

## The contract (frozen seam)

Everything agrees on one schema: **`CitationRecord`**, keyed by
`(paper_id, claim_id, cite_key)`, 1:1 with the SKILL.md table
([`schema.py`](src/citation_verifier/schema.py)). JSON is the source of truth; the
Markdown table is rendered deterministically from it
([`render.py`](src/citation_verifier/render.py)). The same schema is the
**gold-label format** for the benchmark (`src/chbench/`), so agent output and gold
agree by construction. The canonical JSON Schema is committed at
`spec/v0.1/record.schema.json`; CI checks it never drifts (`make schema`).

Depend only on `schema.py` (records + enums) and `interfaces.py` (the Protocols) —
never another module's internals. Those seams are **frozen**: changing them needs
team sign-off.

## Quickstart

```bash
# 1. Install (core + dev tooling; the offline floor needs no extras / no SDK / no network)
make install                      # uv pip install -e '.[dev]'

# 2. Offline contract tests + smoke eval
make test                         # full pytest suite, offline
make smoke                        # tests + run_eval on the in-repo smoke gold

# 3. Verify a paper (LLM backend; auth = your Claude Code subscription, or an API key)
uv pip install -e '.[llm]'
cverify 1706.03762 --out papers/1706.03762        # 'agentic' is the default backend
cverify https://arxiv.org/abs/2005.14165 --format json
cverify https://some.site/paper.pdf               # any PDF URL — downloaded, then parsed
cverify path/to/source.zip                        # a LaTeX source .zip/.tar.gz — uses the (more accurate) LaTeX path
#    Exit code 3 with "error: MODEL UNAVAILABLE" on stderr = the login / API key was rejected.
#    The report is still written (existence + metadata need no model) but nothing in it was
#    judged, and it says so at the top. Fix: `claude auth login`, or set ANTHROPIC_API_KEY.

# 4. Check one reference against the grounding sources (no LLM, no key)
python -m citation_verifier.grounding.paper_lookup "Vaswani et al. Attention Is All You Need 2017"

# 5. Discord bot (slash command /check <arxiv>) — see docs/DISCORD_BOT.md
uv pip install -e '.[bot]'
cverify-bot                       # reads DISCORD_BOT_TOKEN from .env

# 6. Web UI (upload a PDF or paste an arXiv link; progress bar + report in the browser)
uv pip install -e '.[web]'
cverify-web                       # serves http://127.0.0.1:8000  (see "Web UI" below)
```

The **keyless floor** — schema + render + eval + Crossref/arXiv grounding +
open-access full-text — runs with no API keys, no `claude-agent-sdk`, and degrades
softly offline. Keyed sources and the LLM backends turn on only when their keys are
present.

### Comparison tables on their own

```bash
cverify 2209.13864 --tables only                 # the tables and nothing else -> Markdown
cverify 2209.13864 --tables only --format json   # one TableReport per line
```

Writes `papers/<paper_id>/tables.json` and `tables.md`, and leaves any existing
`report.json` untouched. This is the same code path a normal run uses for its table
pass (`citation_verifier.tables.verify_paper_tables`), so table results are
reproducible from the CLI alone. To score a run against human cell labels:

```bash
python -m evals.table_eval --labels labels.csv papers/*/tables.json
```

### Web UI (`cverify-web`)

A browser front-end: drop a PDF or paste an arXiv link, watch the progress bar
(stage + live citation count + elapsed time), and read the rendered report in the
page. It runs the same `run_verification` pipeline and auth as the CLI (Claude
Code subscription, or `ANTHROPIC_API_KEY`). Host/port: `CVERIFY_WEB_HOST` /
`CVERIFY_WEB_PORT` (default `127.0.0.1:8000`).

**Custom port.** Set `CVERIFY_WEB_PORT` (and `CVERIFY_WEB_HOST`) in the shell.
They're read from the process environment, so use an inline prefix or `export` —
**not** `.env`:

```bash
CVERIFY_WEB_PORT=9000 cverify-web            # → http://127.0.0.1:9000  (this run only)
export CVERIFY_WEB_PORT=9000 && cverify-web  # → for the whole shell session
```

On a **remote server**, the SSH tunnel's *server-side* port must match the one
`cverify-web` listens on (the local side can be anything):
`ssh -L 9000:localhost:9000 <user>@<server>`.

**Viewing it from your laptop when the code runs on a remote server.** The server
listens on `127.0.0.1` only, so reach it over an SSH tunnel rather than exposing
the port:

```bash
# on the server
cverify-web                                   # listens on 127.0.0.1:8000

# on your laptop (a second terminal): forward local 8000 -> the server's 8000
ssh -L 8000:localhost:8000 <user>@<server>
# then open http://localhost:8000 in your local browser
```

- Already connected over SSH? Run the `ssh -L ...` in a second local terminal, or
  add `LocalForward 8000 localhost:8000` to your `~/.ssh/config` host entry.
- VS Code / Cursor Remote-SSH forwards the port automatically (or use the Ports
  panel -> forward `8000`).
- Direct access (only if you control the firewall): `CVERIFY_WEB_HOST=0.0.0.0
  cverify-web`, then `http://<server-ip>:8000` — less secure; prefer the tunnel.

### Where results are stored

Each run writes its artifacts to `papers/<paper_id>/` (`report.json`, `run.json`,
`report.md`, downloaded source) **on whatever machine runs the verification** — so
on the **server** when `cverify` / `cverify-web` runs there (you read the page over
the tunnel, but the files live server-side). The location is configurable:

- `PAPERS_DIR=/path/to/store` — change the base dir for **every** run (export it, or
  put it in `.env`). Applies to the CLI, the web UI, and the bot.
- `cverify <paper> --out /path/to/dir` — override the dir for a **single** run.

`papers/` is gitignored, so results never land in the repo by default.

### Environment variables (keys & contacts)

**Nothing here is required** — the keyless floor runs with no keys at all. Keys
only *raise rate limits* or *unlock extra sources*. Every secret lives **only**
in the process environment or a gitignored `.env` — **never in source, never
committed** (e.g. your own OpenAlex key stays in your shell, not in the repo).

Set them by copying `.env.example → .env`, **or** by `export`-ing in your shell
(a shell `export` wins over `.env`):

```bash
export OPENALEX_API_KEY=…      # your OpenAlex key — polite pool + open-access full-text
export ANTHROPIC_API_KEY=…     # only to use the API instead of the Claude Code subscription
```

| Variable | Enables (absent ⇒ skipped, fail-soft) |
|---|---|
| `ANTHROPIC_API_KEY` | LLM backends via the API instead of your Claude Code subscription. Only the API takes a sampling temperature: the citation judge asks for 0 there, while the subscription transport has no such setting, so repeated runs on it vary more. |
| `S2_API_KEY` | The Semantic Scholar grounding source. |
| `OPENALEX_API_KEY` | OpenAlex grounding **and** open-access full-text PDF lookup. Keyless works, but draws on a small daily budget shared by every client on the same IP — on a shared server it runs out and OpenAlex answers nothing until midnight UTC. A key has its own budget. |
| `UNPAYWALL_EMAIL` | Unpaywall as an open-access full-text source (needs a contact email, no key). |
| `CONTACT_EMAIL` | Polite `User-Agent` / OpenAlex `mailto` for full-text lookups. |
| `CROSSREF_MAILTO` | Crossref's polite pool (higher rate limits, no key). |
| `ENABLE_WEB_SEARCH` / `WEB_SEARCH_MAX_LOOKUPS` / `WEB_SEARCH_MAX_USES` | Last-resort web search for references no index found (on by default; only in runs that use a model; at most 50 lookups per paper, each up to 8 searches, roughly $0.05–0.40 a lookup). The model only finds pages; the code checks them. `false` turns it off. |
| `READ_SCANS` / `SCAN_MAX_PAGES` | When a cited work's PDF is a scan (pages are images, no text layer), the bulk model transcribes it so the relevance judge can read it (on by default; only in runs that use a model; at most 20 pages per scan, about half a cent a page with the default bulk model; read once, then cached). `false` turns it off. |
| `DISCORD_BOT_TOKEN` | Running the Discord bot (`cverify-bot` → `/check`). |

The full template — incl. model routing (`MODEL_BULK`/`MODEL_JUDGE`), the cost
ceiling, and bot options — is in [`.env.example`](.env.example).

## Layout

The full module map lives in [`docs/architecture.md`](docs/architecture.md). The
**contract** files (frozen — team sign-off to change) are the ones to know:

| Path | What |
|---|---|
| [`schema.py`](src/citation_verifier/schema.py) | `CitationRecord` + enums + `derive_severity` + JSON-Schema export |
| [`interfaces.py`](src/citation_verifier/interfaces.py) | Protocols (Extractor / Resolver / VerificationBackend / StageFn) + result/usage dataclasses |
| [`spec/v0.1/record.schema.json`](spec/v0.1/record.schema.json) | the committed JSON Schema for one record (drift-checked by `make schema`) |
| [`SKILL.md`](.claude/skills/verify-citations/SKILL.md) | the verification method + frozen output table + enum vocabularies |

Everything else hangs off those seams — `ingest` · `extract/` · `grounding/` ·
`stages/` · `backends/` · `render` · `bot/` (Discord front-end, see
[`docs/DISCORD_BOT.md`](docs/DISCORD_BOT.md)) · `chbench/` (dataset builder) ·
`evals/` (scoring boundary). Per-paper artifacts land in `papers/<paper_id>/`
(gitignored).

## For contributors / agents

- **Start here:** [`AGENTS.md`](AGENTS.md) (run/test/conventions/off-limits) and
  [`CLAUDE.md`](CLAUDE.md) (Claude Code session guide).
- **Design rationale:** [`docs/architecture.md`](docs/architecture.md) and
  [`docs/DECISIONS.md`](docs/DECISIONS.md).
- **Benchmark dataset** (CitationHallucinationBench): the gold set the agents are
  scored against lives off-repo at the shared
  `/scratch/datasets/citation_verification_benchmark/` (`$CHBENCH_DATA_DIR`
  overrides), built by `src/chbench/` — see [`docs/DATASET.md`](docs/DATASET.md).
- **Team workflow:** work on your own branch and PR to `main` — never push directly
  to `main`, it's the Discord bot's deployment branch and must stay green
  (`make smoke`). Modules communicate **only** via the frozen schema on disk.
- Python 3.11+. Secrets only in a gitignored `.env`.

### Inspecting citation-judge evidence

With `JUDGE_AUDIT=1`, `agentic` runs save `judge-audit/<call-id>/request.json` and
`response.json` inside the run output directory (`JUDGE_AUDIT_DIR` sets another place).
Each request contains the exact application system and user prompts, model, transport,
the temperature asked for, claim IDs, and SHA-256 hashes of the supplied evidence; the
response records the text returned and the temperature actually sent. Each retry and
escalation has a separate call directory. Requests are saved before the model call. A
failed call saves an error type; an unfinished call can have only its request file.
This covers prose citation judging, not table or reference-resolution calls.

The short quotation in `report.json` is a display excerpt, not a complete record of the
evidence sent to the judge; use the audit files to inspect that input. SDK-added
instructions and transport headers are outside this record. Credentials are never
included. The files contain manuscript passages and cited source text, so keep them
with the run's private artifacts (owner-only permissions) and out of shared result
packages. Direct `LLMRelevanceJudge` callers can set `Settings(judge_audit_dir=...)`.

### Full-text retrieval

The cited work's text is fetched by its arXiv id, the record's link and its DOI, then
from publisher APIs, then by searching for its title. A document fetched by the work's
own identifier is taken unless it is plainly something else (slides, a reading list, a
cover sheet, a LaTeX wrapper); one found by searching must also carry the whole title and
every cited author's surname in its opening. A publisher's preview is read but labelled
as the first pages, never as the whole work. For a long PDF (a book), the pages that match
the claim are selected and judged as its text.

Optional `OPENROUTER_API_KEY` enables Parallel and Exa search fallbacks.
`ELSEVIER_API_KEY`, `SPRINGER_API_KEY` and `WILEY_API_KEY` enable the matching
publisher routes. Scanned pages are read by local OCR (Tesseract, or macOS Vision)
when available, and by the model scan reader otherwise (`CITATION_VERIFIER_LOCAL_OCR=0`
turns local OCR off). Successful text and downloaded PDFs stay under
`CITATION_VERIFIER_CACHE`; download errors, document checks and selected page ranges
are recorded there.
