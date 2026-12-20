# Matching rules: which record a reference is, and who its authors are

Two decisions rest on these rules: **which index record a reference is held against**
(resolution), and **whether the citation names that record's authors correctly**
(metadata). Both are fixed rules, not similarity scores. A score can only say "close";
the rules say "the same", and anything else is a different title or a different person.

Code: `grounding/title_match.py` (titles), `grounding/names.py` (names),
`grounding/resolver.py::_match` / `_first_author_agrees` (which record),
`stages/correctness.py::_reject_bad_fuzzy_match` / `_author_issues` (veto and findings),
and `stages/relevance.py::_same_work` (whether two records are one work).

## 1. Titles: when are two titles one title?

Compared after dropping case, accents, punctuation and maths markup: a LaTeX command
reads as what it prints — ``$\ell_2$`` is "l2", ``$\mathcal{H}$`` is "H", ``$\alpha$`` is
"α", an accent command (``\v{s}``, ``\'c``) its letter — and a symbol a title spells out
in words reads as that word (``$\infty$`` and "∞" are "infinity": "via $\infty$-ESS" =
"via infinity-ESS"). An index's editorial tag at the end of a record's title is no part of
it: "(Corresp.)", "(Correspondence)", "(Invited Paper)", "(Abstr.)" — a fixed list; a tag
naming another item ("Erratum", "Book review") is not on it.

| two titles are the same when | example |
|---|---|
| the words are equal | "Deep Residual Learning…" = "deep residual learning…" |
| the content words are equal, in any order or with other function words; a word and its plural with "s" count as one word (in the cited order only, when the record names another first author: §3) | "Probability inequalities for sum of …" = "… for Sums of …"; "GAN" = "GANs" |
| the same words written another way: a hyphen or space joining or splitting a word, British or American spelling (-ise/-ize, -yse/-yze, -our/-or, -lling/-ling, a fixed list: centre, programme, catalogue, defence, …), a number as a word or a digit (one … ten) | "mis-match" = "mismatch"; "end-to-end" = "end to end"; "normalising" = "normalizing"; "modelling human behaviour" = "modeling human behavior"; "two-stage" = "2-stage" |
| the same words but for one letter added or dropped in one word, both forms six letters or more — a typo, in the citation or in the record | "probabililty" = "probability" (arXiv's record); "fiteen" = "fifteen" (a repository's page) |
| one is the other without its subtitle, set apart by a colon, a spaced dash, an em dash, or a question mark followed by more words | "Llemma" = "Llemma: An open language model for mathematics" |
| one is the other without its main title, set apart the same way | "Toward X" = "I Speak, You Verify: Toward X" |

Not the same: a title that merely begins or ends with the other ("Legal Document Analysis"
is not "Applications of LLMs in legal document analysis"); an unspaced en dash or hyphen
joins words ("Kullback–Leibler") and is no separator.

**Numbers must agree.** The words of a title that carry a digit — version numbers, years —
must be the same on both sides: "Qwen2 technical report" is not "Qwen2.5 technical
report", and "GPT-4 technical report" is not "GPT-3 …". (In the title search, an edition
— "2nd" — and a year the parser glued onto the end of the cited title are allowed for.)

**The whole title.** The third and fourth rows let a dropped main title or subtitle pass,
since a citation often leaves one out ("SafeAgent: A survey of LLMs" cites "A Survey of
LLMs"). That is allowed only when the people agree: a record by other people must have the
whole cited title (§3).

Two exceptions guard against the parser. When a bibliography entry prints no authors, the
parser can take the first words of the title as authors and pass on a shortened title:
if the reference **as printed** contains a record's whole title, and that title is longer
than the parsed one, the two count as the same title. And the parser can run on past the
title's end: a parsed title is the record's title when the part before a **full stop and a
space** ("… decision theory. econ.EM", "… Optimization. now Publishers Inc", "… you
need. In NeurIPS") or before a **comma opening the pages, volume, number or chapter**
("… Reliability, pp. 863–871") is that title, word for word, with at least two content
words. Never a part cut elsewhere, never the title's end.

A **byline run on after the title** — a bibliography scraped from a paper's first page
prints "Adaptive algorithms for online optimization elad hazan ibm" — is no part of what
is searched for: the title ends where a cited author's full name (every word longer than
an initial, two words at least, in order) is printed after at least three content words.
The title as printed is still compared with the record, so the run-on text is reported as
a title mismatch.

There is no "close enough" beyond these rows: a letter changed rather than added or
dropped makes another word as often as a typo ("Tensor networks" / "Sensor networks"), and
so does a letter added to a word under six letters ("Plane" / "Planet"); a title with one
content word more or less ("Deep residual learning …" / "Deep learning …") is another
title.

## 2. Names: when are two names one person?

Every reading the form allows is tried: "Last, Given" (comma), "Last Initials"
(Vancouver, "Zhang T"), "Given … Last" (with a two-word or particle surname), and "Last
Given" (family name first, "Zhang Tianhe"). Two names are one person when some reading of
each gives the same surname and given names that agree.

**Surname** — equal once case, accents, hyphens, spaces and apostrophes are dropped, plus
these written variants of one surname:

| variant | example |
|---|---|
| a leading particle joined, apart or left out | "de Groot" = "DeGroot" = "Groot" |
| a German umlaut spelled out | "Köpken" = "Koepken" |
| a hyphenated (Iberian) double surname cited by its first part | "Artés-Rodríguez" = "Artés" |
| a caron a source failed to decode | "Mrkvsi'c" = "Mrkšić" |

**Given names** — compared in order:

| agree when | example |
|---|---|
| the same name | "Tianhe" = "Tianhe" |
| the same syllables, joined, apart or hyphenated | "Tian-He" = "Tianhe" = "Tian He" |
| an initial and a name it begins | "T." = "Tianhe"; "T.-H." = "T. H." = "Tian-He" |
| initials of the same letters | "J. A." = "JA" |
| an English short form from a fixed table | "Pete" = "Peter", "Chris" = "Christopher", "Jeff" = "Jeffrey" |
| one side gives no given name, or leaves out middle names | "Zhang" = "Zhang Tianhe"; "R. Moore" = "R. C. Moore" |

Two different full given names are two people, however close the letters: "Qing Zhang" ≠
"Qian Zhang", "Gustavo" ≠ "Gustau", "Jing" ≠ "Jingyi". There is no prefix rule: it would
join different Chinese names ("Qian" / "Qiang").

**Printing faults undone first** (each with one fixed reading): a lone capital split from
its word ("V aswani"), initials glued to the surname ("YangZ"), a given name glued to the
surname ("TimBrooks", "ManuelAlvarez", or family name first as an index prints it,
"BergstraJames"), a dotted initial glued to the next word
("N.Kasturi"), a LaTeX accent command left in the name ("Konr\'ad"), footnote marks, a
trailing affiliation letter ("Arnaud Doucet B"), and "Jr."/"III".

## 3. Which record a reference is (resolution)

1. **Identifier.** A record carrying the printed DOI or arXiv id is accepted unless its
   title contradicts the cited one. A reference that prints the record's whole title, word
   for word, does not contradict it, whatever the parser glued onto the title it read
   ("On the performance of particle filters … particles. e-Archivo", "Introduction to
   Online Convex Optimization. now Publishers Inc"). arXiv's own DOI names the arXiv id
   ("doi: 10.48550/arXiv.2605.20515" is arXiv:2605.20515), so arXiv is asked for it
   directly. While a source is down, a record found without the printed identifier is
   used but not cached: by title alone, the same authors' paper with a similar title
   ("Mirror Online Conformal Prediction With Intermittent Feedback" for "Online conformal
   prediction with corrupted feedback") can stand in for the cited one.
2. **Title search.** Each index is asked once, by the cited title alone — no author, no
   year, never the whole reference — in a fixed order: Semantic Scholar, Crossref, arXiv,
   OpenAlex, Open Library (only for a reference that reads as a book), OpenReview; the
   first record that stands ends the search. A title with a colon is asked for by the
   part after the colon when that part is at least three words and no shorter than the
   part before it ("I Speak, You Verify: Toward …" is asked as "Toward …"), except at
   Semantic Scholar, whose match compares whole titles. Whatever was asked, a candidate is
   held against the whole cited title by the rules below.

   A candidate must have **the cited title** by rule 1 — never a title that is merely
   similar: there is no score and no threshold. A title with other numbers is another
   work (rule 1). Which record with that title is the cited one is then decided by the
   **first author**: the reference's first author and the record's first author are one
   person by the name rules (§2). Position counts — the record's first author named
   second or third in the reference is not its first author.
   - **The first author agrees**: the record is the cited work, also when it has only the
     cited title's main title or its subtitle ("SafeAgent: A survey of LLMs" cites "A
     Survey of LLMs").
   - **Another first author**: only a record with **the whole cited title** (rule 1,
     without dropping a main title or subtitle) **with its content words in the cited
     order** is the cited work — a real title under invented authors, reported as an
     author finding (§4). Function words may still differ; the order of the others may
     not ("Deep reinforcement learning for limit order book-based market making" is not
     "Deep Reinforcement Learning-Based Market Making in Limit Order Books" by someone
     else). Not on a short title (two
     content words or fewer: "Deep learning", "Genie 2"), which namesakes share; and a
     part of the cited title by other people is another work ("Fifteen years later" is
     not "A tutorial on particle filtering and smoothing: Fifteen years later"). Such a
     record is held while the rest of the title search is asked for one by the cited
     first author.
   - **The reference names nobody** (or the record does): the whole cited title, and,
     when both years are known, within two of each other. The year here only tells the
     cited work from a namesake; it is never reported (§6).

   The first author is read from the reference as printed, in any of the forms of §2:
   "Vaswani, A., Shazeer, N." (a surname followed by bare initials is one name), "A.
   Vaswani et al.", "Ashish Vaswani and Noam Shazeer"; the reference the correctness
   stage builds separates its people with ";".

   Among candidates alike in title and first author, the one **naming more of the cited
   people** wins (two arXiv submissions of one title, the later adding an author the
   citation lists); then the one **dated nearest** the cited year, the one **at the venue
   the reference names** (the 2007 JASA article, not the 2005 technical report of the
   same paper), the one **of the exact year** it prints, and the one with an abstract.
3. **Veto** (correctness stage), the same rules over the record the resolver returned.
   A title match is dropped when its title is not the cited title (rule 1); when the first
   cited author is not the record's first author — unless every cited author is on the
   record (the same people in another order) — and the record has only part of the cited
   title, or the cited title is short; and, for a citation that names nobody, when the
   record has not the whole cited title or is more than two years from the cited one. A
   wrong year never drops a record with the cited title. A link in the citation is no
   reason to drop a record with the cited title: the link is read for what it shows
   (section 5).

## 4. Author findings (metadata)

The cited list is compared with the record's **in order**, by the name rules:

| finding | when |
|---|---|
| first-author mismatch | the first cited author is not the record's first |
| author order differs | two cited authors stand the other way round on the record |
| the citation leaves out … | a record author falls between names the citation prints, and the citation skips them |
| … not on the canonical author list | a cited name is nowhere on the record — also when it comes after the record's last author (an invented co-author appended to a real list) |
| author list differs substantially | most cited names are nowhere on the record |
| the citation lists the first N of the record's M authors and does not mark the list as shortened | the citation prints the record's first authors, in order, and stops without "et al." / "and others" |

Order is relative order, so one name missing on either side does not shift every later
name into an error. A citation may stop early **when it says so** ("et al."): only what
it prints is compared. A record with 100 or more authors may have been cut by its source
(OpenAlex lists at most 100), so cited names past its end are not reported. Entries of the
record that are no person — ":", an organisation ahead of the people, "OpenAI Josh
Achiam" — are cleaned first; a Crossref contributor given only as a ``name``, with no given
or family name, is an organisation (a report deposited with OSTI lists the laboratory and
its funders among the authors) and is left out. An edited book registered with editors and no authors (as
Crossref does) is compared against its editors.

A reference that **opens with the record's title** names nobody ("Proper scoring rules and
Bregman divergences. arXiv …"): it is reported as "the citation names no authors: it opens
with the title", and the words before the title's end are not compared as names. So is a
reference that prints a note where the names belong — bracketed ("[Author(s) not
resolvable …]") or as a sentence ("Author list not identified in retrieved metadata.").
Both findings end with the record's authors ("…; the record lists Evgeni Y. Ovcharov"), so
the fix can be read off the report.

**Other versions** (§6) answer an author or title finding: arXiv's own page outranks an
index's copy of an arXiv record ("Haiquan Wang" in Semantic Scholar's, "Huan Wang" on
arXiv), a citation that matches an earlier arXiv revision exactly (the first two
authors the other way round, an older title) is right about that revision, and a citation
that matches the work's record in another index exactly (the conference version adding two
authors to the preprint) is right about that version.

**Known limits.** Indexes sometimes leave out an author or list one twice; when no other
version or index has the list as cited, the citation is reported against the record's
mistake.

## 5. The URL a citation prints

A URL that answers proves only that something is there: an invented reference can carry
`example.com`, an IEEE address that serves every number, or the arXiv id of a physics
paper. So the cited URL is read, never taken on trust, and only what it shows counts
(code: `grounding/web_lookup.py::read_cited_url`, called by
`stages/correctness.py::_cited_url_lookup`). It is read when no index placed the
reference, when the record found was vetoed, and when the record's authors share no name
with the citation (a namesake check, as the web gets).

| the URL | is the cited work when | the record it gives |
|---|---|---|
| carries an identifier — arXiv id, DOI, ACL Anthology id, OpenReview id, ISBN — or its page's citation tags do | the index record behind the identifier passes rule 3.1, the identifier counted as printed | that index record |
| a page | one of its titles (citation tags, `og:title`, `<title>`, `<h1>`) is the cited title by rule 1, once a site name set off by "\|", "·" or a spaced dash, a "Title:" label or a bracketed id is removed ("Genie 2: … — Google DeepMind") | the page: its title, and the authors, year and venue its citation tags state |
| a PDF | its first page prints the cited title word for word (the words may run together or apart where a line broke: "trans- formers"), and the title has at least three content words | the PDF: its title; no authors |
| a repository or model (GitHub, GitLab, Bitbucket, Codeberg, Hugging Face) | its name is the name the cited title begins with, before a colon, comma, bracket or spaced dash, **and** either that name (with at most a date: "Langchain, October 2022") is the whole cited title, or the page shows the rest of it too ("EasyR1" for "EasyR1: An efficient … framework", with the description saying so) | the repository: its name; no authors |

A page that shows only the cited title's main part — a name — vouches for no subtitle: an
invented "LangChain: Verified long-horizon memory for autonomous agents" is not the
LangChain repository. The page must show the subtitle as well (in a title, a heading or its
description).

The citation's own authors, year and venue are never copied into the record. When the work
is found only as such a page and the page states no authors or no year, the cited ones are
reported as **unchecked**: "the cited authors and year could not be checked: the work was
found only as the cited page, which states none".

Anything else is reported and verifies nothing: "the cited URL leads to another work: …"
(an identifier whose record is another work — left to the arXiv-id finding when the URL is
an arXiv address), or "the cited URL answers, but its page does not show the cited title
(the page reads …)", or "… no title could be read from its page" (a page drawn by script).
An address that refuses to be read (401/403/429) is reported as blocked, with what would
recover it, and the web search runs all the same: a blocked page says nothing about the
work.

A dead link is a finding only when the citation printed it — its URL, DOI or arXiv id. The
record's own link (an index's placeholder DOI such as ACM's `10.5555/…`, which doi.org
does not serve) is no part of the citation. A printed URL that is no identifier (a
repository, a project page, a forum) is fetched once even when the work was found
elsewhere: one that no longer exists (404/410) is reported as "the cited URL does not
resolve"; a blocked one is not.

**Printed identifiers** are checked as what they name:

| the citation prints | reported when |
|---|---|
| a DOI that is not the record's | doi.org does not know it ("DOI … is not registered"), or Crossref / DataCite register it as another work, by rule 1 ("DOI … names another work: …"). A DOI of another version of the cited work (the journal article of a conference paper) is no finding; a registry that does not answer is none either. |
| an arXiv id | its record is another work ("arXiv id … names another paper"), a paper by the cited first author under another title, or arXiv has no paper with that id (its page answers 404: "arXiv id … does not exist"). A first author "by the cited name" is the same person by §2, or the same surname with a second cited person also on the record. A paper by the cited first author whose **earlier arXiv version** had the cited title is the cited paper, retitled after it was cited — no finding. |

**Known limits.** A page drawn by script (Notion, IEEE Xplore, Semantic Scholar) and a
bot check (OpenReview, whose API now also demands one) show no title, so a real work there
stays unresolved until the web search finds it elsewhere. A repository or a blog post
without author tags confirms the work, not its authors.

## 6. Versions and years

A record is one version of a work — the latest arXiv revision, an index's copy of it, the
journal article — and a citation may be of another. A finding stands only if no version
answers it (code: `stages/correctness.py::_against_other_versions`, with
`grounding/resolver.py::arxiv_versions` / `other_records`; asked only on a disagreement,
cached on disk). The work's records in other indexes include its arXiv preprint whenever
the record is not arXiv's own.

| finding | answered by | example |
|---|---|---|
| authors, title | any arXiv version, read off arXiv's own pages (`/abs/<id>v<k>`), compared by the same rules; then the work's records in the other indexes; for a title, last, records found **under the cited title** — by the record's own people, in every index and on arXiv | the citation lists Xu before Zhang, as v1 does; v2 swapped them. The journal printed "Normalising Constants for SMC Samplers", the arXiv preprint the citation copied has "Normalizing Constants for SMC" |

**Years are not compared.** A work's versions — the preprint, its revisions, the
published article, a reprint — carry different years, and a citation of any of them is
right; no year is reported, whichever it is — except a year after the current one, which
is no version's ("the cited year 2031 is in the future"). The year only helps pick, among records of
one title, the one dated as cited (§3), and tells a citation that names nobody from a
namesake.

An answered finding leaves an evidence note instead ("the author list is as cited in
arXiv v1; v2, the current version, changed it"). Notes are evidence, not findings.

## 7. Reading the printed reference

The parsed fields are only as good as the parse; these entry shapes are read by fixed
rules (code: `extract/pdf.py`):

- an **editors mark** — "(eds.)", "(Ed.)", ", editors" — ends the list of names;
- a **particle surname** ("P. Del Moral", "Luc de Montella") does not end the list;
- a name **printed partly or wholly in lower case** after the first name ("Yun chen Chen",
  "Oded teht sun", "yelong shen") does not end the list; the first name and the last
  stay capitalised, which is what tells a list of people from an entry that opens with its
  title;
- an **organisation as the author** — one sentence of capitalised words before the title,
  a single word ("Anthropic.") or a name with an acronym in it or ending in a word
  organisations are called by ("MIT Climate Group.", "BigScience Workshop.") — is the
  author, and the next sentence the title;
- a title ending in **"?" or "!"** loses the venue that runs on after it when that opens as
  a venue ("Advances in …", "Proceedings …", "Journal …") and the venue table knows it;
- an entry that **opens with its title** names nobody: text before the title boundary that
  reads as a sentence-case phrase ("Proper scoring rules and") or ends at a title's colon
  ("Beyond Tsybakov:") is not a list of names;
- an entry where a **hyperlink destination** (hyperref's `cite.<key>`) begins mid-entry, after
  a full stop, is two entries — an entry with no authors starts a few points right of the
  margin and was read as the previous entry's continuation.

And in LaTeX sources and in the text around a citation (code: `extract/latex.py`,
`extract/sentences.py`):

- a `.bbl` line BibTeX broke with a comment (`…/Easy%` + newline + `R1}`) is joined
  first, so a long URL or word is read whole;
- a `.bib` entry without a `url` field gives its URL in `howpublished` or `note`
  (`\url{…}` or bare) — where repositories and blog posts usually put it;
- a citation marker right after a full stop ("… NLP. [12] We …", "… NLP.[12] We …")
  belongs to the sentence before it, not the next one;
- an author–year citation read off the page ("(Wang et al., 2024)") binds only to an entry
  of that very year: a printed citation whose year no entry has is one the list lacks, and
  is not bound to "Wang, 2021". (A LaTeX bibkey — someone's label — may still carry
  another version's year.)

## 8. When is a search complete?

"Not found" is a claim about the indexes that answered. An unresolved reference whose
search saw a source fail reads "lookup incomplete — … did not respond", counts as no hint
of invention (severity stays `low`), and should be re-run. One exception: **Semantic
Scholar** builds its index from the publishers' records and arXiv, which Crossref and
OpenAlex hold too (OpenAlex also the books, theses and working papers Crossref lacks).
Without a key it is rate-limited most of the time, and its silence alone turned every
unfound reference into "lookup incomplete" — the verdict, and the severity resting on it,
changed with the rate limit from run to run. When **Crossref and OpenAlex both answered**,
Semantic Scholar's silence leaves nothing unsearched: the search counts as complete, and
the note says so ("… (Semantic Scholar did not respond; Crossref and OpenAlex, which hold
its records, did)"). Every other source must answer for itself (code:
`grounding/resolver.py::failed_sources` / `covered_sources`).
