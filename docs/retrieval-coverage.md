# Retrieval coverage and citation judgments

The retriever could not read many cited sources. Those gaps also affected the citation judgments. This change adds alternate source discovery, bounded download recovery, document checks, extraction repair and claim-specific passages for long PDFs.

## Measured results

The cohort contains 39 reference IDs (38 distinct works) from ten AI-Scientist-v2 workshop papers. It was used during debugging, so it is not a held-out benchmark.

| Run | References with substantive source text | Retrieval model/search cost |
|---|---:|---:|
| Original retrieval code, clean baseline | 23/39 | $0 |
| Final clean retrieval run | 39/39 | $1.49 |

The final run started each reference from original bibliographic metadata and an empty cache. It used Haiku 4.5, concurrency two, and bounded Anthropic, Parallel and Exa search. No manually discovered URL or saved source text was supplied. Automatic transport retries were part of the frozen code. No failed reference was rerun into the total. An earlier clean run reached 38/39; Hoeffding failed during download. The final run includes the bounded transport recovery fix.

This is source access, not complete extraction or proof that every claim is supported. Goodfellow's 801-page PDF was downloaded but the clean run extracted only its first 32 pages. Boucheron text was capped at 200,000 characters. A later, separate local test used the saved Goodfellow PDF to extract claim-specific pages, including PDF pages 199–203 for the sigmoid/softmax claim. That test added no model cost. It did not change the clean retrieval run's saved outputs. Draft/edition differences and OCR errors remain possible.

## Judgments changed on unchanged paper text

A separate paired test used the same original claims, Opus 4.8 judge, prompt and settings in both conditions. Only the retrieved evidence changed. It compared 36 claims across the 16 references whose evidence changed. The other 62 claims had identical evidence and were not re-judged. This was one pass per condition, not a repeated-run reliability study or a full staged evaluator rerun.

| Judgment | Original evidence | Improved evidence |
|---|---:|---:|
| Supported | 4 | 21 |
| Partial | 17 | 15 |
| Inconclusive | 15 | 0 |

17 claims became supported; 5 moved from inconclusive to partial; 14 kept their labels. These are changes to the evaluator's judgments, not improvements to the papers. One pass cannot separate all model variation from the effect of better evidence. Original extracted claims include damaged mathematical notation in some cases; this comparison does not establish formula-level correctness.

Examples: Goodfellow's sigmoid/softmax identity and Platt's sigmoid calibration became supported. Liu's general ESS-triggered resampling gained support, while the specific N/2 threshold remained partial.

| Paper ID | Compared claims | Supported: original → improved |
|---|---:|---:|
| W-01 | 6 | 0 → 2 |
| W-02 | 7 | 0 → 5 |
| W-03 | 4 | 1 → 1 |
| W-04 | 5 | 0 → 2 |
| W-05 | 1 | 0 → 1 |
| W-06 | 1 | 0 → 1 |
| W-07 | 7 | 2 → 6 |
| W-08 | 1 | 0 → 0 |
| W-09 | 0 | Not rerun |
| W-10 | 4 | 1 → 3 |

These supported counts cover only compared claims. They are not whole-paper scores.

## Cost and scope

| Component | Original evidence | Improved evidence |
|---|---:|---:|
| Retrieval model/search | $0.00 | $1.4937 |
| One judge pass on compared claims | $0.1475 | $1.6581 |
| Total for this comparison arm | $0.1475 | $3.1517 |

Both judge passes together cost an estimated $1.8055 from recorded token usage and the [Opus 4.8 prices](https://platform.claude.com/docs/en/about-claude/pricing). Prior debugging, local compute and subscription costs are excluded. Original retrieval had no injected model search or scan reader. This compares retrieval functions and saved evidence, not the full original evaluator's billed cost. Source availability may differ because the runs occurred at different times.

The protocol used 8 searches, 12 inspections, 16 model turns and a $1 stop per reference, checked between calls; the worker timeout was 900 seconds. OCR was capped at 32 pages during clean retrieval. Targeted evidence selection uses up to 12 pages per claim. Empty evidence abstains without a judge call. Exact requests and responses were retained locally. One response mistyped a claim ID by one character; a unique request/response match was recorded without a judge rerun.

## Validation

140 focused tests passed, plus installation-patch and SDK-isolation checks. The upstream PR is applied to current main; the Paperena adapter applies the same code to its pinned RefWarden revision. The final 39-reference run predates the subsequent claim-specific book extraction change, which was tested separately on the four original Goodfellow claims and in unit/integration tests.

Paperena installation was also exercised through `feedback setup refwarden` in a fresh clone and environment. Installation, cverify, SDK isolation and retrieval-patch checks passed. The final `feedback check refwarden` authentication probe reached an existing macOS runtime error: `time.CLOCK_BOOTTIME` is unavailable. The full readiness command therefore did not pass on this machine; this PR does not change that shared authentication runtime.
