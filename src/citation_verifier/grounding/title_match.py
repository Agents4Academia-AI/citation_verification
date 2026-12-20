"""When are two titles one title?

A fuzzy title match decides which record a reference is held against, so the rule for
"same title" is a precision rule. Similar is not same: "Applications of LLMs in legal
document analysis" ends with "legal document analysis", and a paper titled "Legal
Document Analysis" by other people is a different work. Two titles are one title when

- they read the same once case, accents, punctuation and maths markup are ignored (a
  symbol a title spells out reads as its word — "$\\infty$-ESS" is "infinity-ESS" — and an
  index's editorial tag such as "(Corresp.)" is no part of the title);
- they use the same content words in another order or with other function words — a
  word and its plural with an "s" counting as one ("sum" and "Sums", "GAN" and "GANs").
  Where the order must hold (``ordered=True``: the record names another first author),
  the content words must come in the same order — "Deep reinforcement learning for limit
  order book-based market making" is not "Deep Reinforcement Learning-Based Market Making
  in Limit Order Books" by someone else; or
- they are the same words written another way: a hyphen or a space joining or
  splitting a word ("mis-match" / "mismatch", "end-to-end" / "end to end"), British or
  American spelling ("normalising" / "normalizing", "modelling" / "modeling",
  "behaviour" / "behavior", "centre" / "center"), a number as a word or a digit
  ("two-stage" / "2-stage"), a plural "s";
- they are the same words but for one letter added or dropped in one word of six
  letters or more ("probabililty" / "probability") — a typo, whichever side has it; or
- one is the other without its subtitle — or without its main title — where the two
  parts are separated the way titles separate them (a colon, a dash between spaces, a
  question mark followed by more words). Sources do drop a subtitle ("Llemma" for
  "Llemma: An open language model for mathematics"); none drops a leading phrase that
  no separator sets apart.

Numbers are part of a title's identity in every case: "GPT-3 Technical Report" and
"GPT-4 Technical Report", "Qwen2" and "Qwen2.5", "Llama" and "Llama 2" are different
works, though their words are the same once the one-letter tokens are set aside.

Shared by the resolver (which record to take) and the correctness stage (whether the
record taken is the cited work), which may not depend on each other.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "norm_title", "content_tokens", "numerals", "same_title", "split_title", "printed_reference_carries",
    "carries_title", "same_title_as_parsed", "title_without_byline",
]

# Function words a title can gain or lose without becoming another title.
_STOP = frozenset("the a an and or of to in for on with by as at from via".split())

# Where a title's main part ends and its subtitle begins: a colon, a dash with spaces
# around it, an em dash, or a question mark followed by more words. An unspaced en dash
# or hyphen joins words ("Kullback–Leibler") and is no separator.
_SUBTITLE_SEP = re.compile(r"\s*:\s+|\s+[-–—]{1,2}\s+|\s*—\s*|\?\s+(?=\S)")


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


# LaTeX symbols a title spells out in words when it is written without maths: "via
# $\infty$-ESS" is printed "via infinity-ESS". The symbol itself (∞) reads the same.
_LATEX_WORDS = {"infty": "infinity"}
_SYMBOL_WORDS = {"∞": "infinity"}

# Tags an index appends to a record's title that are no part of the title: IEEE
# Transactions files a correspondence item as "… error estimate (Corresp.)". A fixed list;
# a tag that names another item ("Erratum", "Book review") is not on it.
_EDITORIAL_TAG_RE = re.compile(
    r"\s*[(\[](?:corresp\.?|correspondence|invited paper|abstr\.)[)\]]\s*$", re.IGNORECASE
)


def _latex_command(m: re.Match[str]) -> str:
    """What a LaTeX command in a title reads as: ``\\ell`` the letter l (as ``ℓ`` folds
    to "l"), a Greek letter's name that letter, a dotless or slashed letter itself
    (``\\o``, ``\\i``), and anything else — ``\\mathcal``, ``\\mathbb``, an accent
    command — nothing, leaving its argument: "$\\mathcal{H}$-Consistency" is
    "H-Consistency", "\\v{s}" is "s"."""
    name = m.group(1)
    if name == "ell":
        return "l"
    if name in _LATEX_WORDS:
        return _LATEX_WORDS[name]
    if name in ("o", "l", "i", "j", "ss", "ae", "oe", "aa"):
        return name
    try:
        return unicodedata.lookup(f"GREEK SMALL LETTER {name.upper()}")
    except KeyError:
        return ""


def norm_title(title: str | None) -> str:
    """Lowercase, accents folded, maths markup and punctuation dropped, spaces collapsed.

    A LaTeX command reads as described in :func:`_latex_command` ("$\\ell_2$" is "l2",
    "$\\mathcal{H}$" is "h", "$\\infty$" is "infinity"); an index's editorial tag at the
    end ("(Corresp.)") is dropped.
    """
    s = _EDITORIAL_TAG_RE.sub("", title or "")
    for symbol, word in _SYMBOL_WORDS.items():
        s = s.replace(symbol, f" {word} ")
    s = re.sub(r"\\([a-z]+)", _latex_command, _fold(s))
    s = re.sub(r"\\['`^\"~=.]", "", s)  # an accent written as a symbol command: "\'c" is "c"
    s = re.sub(r"[_$\\{}]", "", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def content_tokens(title: str | None) -> set[str]:
    """The words of a title that carry its subject (no function words, no 1-letter tokens)."""
    return {t for t in norm_title(title).split() if len(t) > 1 and t not in _STOP}


def _singular(token: str) -> str:
    """A word without the plural "s" a citation adds or drops: "sums" is "sum". Only a
    final single "s" on a word of four letters or more ("class" and "gas" keep theirs);
    both titles are cut alike, so cutting a word that is no plural ("bias") changes
    nothing."""
    return token[:-1] if len(token) >= 4 and token.endswith("s") and not token.endswith("ss") else token


def numerals(title: str | None) -> list[str]:
    """The tokens of a title that carry a digit, sorted: its version numbers and years
    ("Qwen2.5 Technical Report" -> ``["5", "qwen2"]``, "GPT-3" -> ``["3"]``)."""
    return sorted(t for t in norm_title(title).split() if any(ch.isdigit() for ch in t))


def split_title(title: str | None) -> tuple[str, str]:
    """``(main, subtitle)`` of a raw title as printed; ``("", "")`` when it has none."""
    pieces = _SUBTITLE_SEP.split(title or "", maxsplit=1)
    if len(pieces) != 2 or not norm_title(pieces[0]) or not norm_title(pieces[1]):
        return "", ""
    return pieces[0].strip(), pieces[1].strip()


def _parts(title: str) -> tuple[str, str]:
    """``(main, subtitle)`` of a raw title, normalised; ``("", "")`` when it has no subtitle."""
    pieces = _SUBTITLE_SEP.split(title or "", maxsplit=1)
    if len(pieces) != 2:
        return "", ""
    main, sub = norm_title(pieces[0]), norm_title(pieces[1])
    return (main, sub) if main and sub else ("", "")


def same_title(a: str | None, b: str | None, *, parts: bool = True, ordered: bool = False) -> bool:
    """True when ``a`` and ``b`` are one title (see the module docstring).

    ``parts=False``: the whole titles only — one without its subtitle or its main title
    does not count. Used where a part is not enough: a record whose title is only the
    cited subtitle ("Fifteen years later") by other people is another work.

    ``ordered=True``: the content words in the same order — function words may still
    differ. Used where the people do not identify the work either.

    Returns True when either side is empty: there is nothing to tell apart.
    """
    na, nb = norm_title(a), norm_title(b)
    if not na or not nb:
        return True
    if _same_words(na, nb):
        return True
    if ordered:
        ka, kb = _content_sequence(na), _content_sequence(nb)
        if ka and ka == kb:
            return True
    else:
        ca, cb = content_tokens(a), content_tokens(b)
        if ca and {_word_key(t) for t in ca} == {_word_key(t) for t in cb} and numerals(a) == numerals(b):
            return True
    if not parts:
        return False
    for longer, shorter in ((a, nb), (b, na)):
        main, sub = _parts(longer or "")
        if any(part and _same_words(shorter, part) for part in (main, sub)):
            return True
    return False


def _content_sequence(normalised: str) -> list[str]:
    """The content words of a normalised title, in order and in one spelling."""
    return [_word_key(t) for t in normalised.split() if len(t) > 1 and t not in _STOP]


def _same_words(na: str, nb: str) -> bool:
    """Two normalised titles are the same words, spelled the same way by
    :func:`_word_key`: equal, equal once spaces are dropped (a hyphen or space joining or
    splitting a word: "mis-match" / "mismatch", "end-to-end" / "end to end"), or one
    letter apart in one word (:func:`_one_letter_typo`)."""
    if na == nb or na.replace(" ", "") == nb.replace(" ", ""):
        return True
    ka, kb = " ".join(map(_word_key, na.split())), " ".join(map(_word_key, nb.split()))
    if ka == kb or ka.replace(" ", "") == kb.replace(" ", ""):
        return True
    wa, wb = ka.split(), kb.split()
    if len(wa) != len(wb):
        return False
    diff = [(x, y) for x, y in zip(wa, wb, strict=True) if x != y]
    return len(diff) == 1 and _one_letter_typo(*diff[0])


# One spelling for the words written two ways: British and American spelling, and a
# number written as a word. Applied to both titles alike, so a word that merely looks like
# one of these ("noise", "detour") is changed on both sides and still compares as itself.
_SPELLING_WORDS = {
    "centre": "center", "centres": "centers", "metre": "meter", "metres": "meters",
    "fibre": "fiber", "fibres": "fibers", "litre": "liter", "theatre": "theater",
    "programme": "program", "programmes": "programs", "catalogue": "catalog", "analogue": "analog",
    "dialogue": "dialog", "dialogues": "dialogs", "grey": "gray", "defence": "defense",
    "licence": "license", "offence": "offense", "aluminium": "aluminum", "artefact": "artifact",
    "artefacts": "artifacts", "judgement": "judgment", "acknowledgement": "acknowledgment",
    "ageing": "aging", "sceptical": "skeptical", "manoeuvre": "maneuver",
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10",
}
_SPELLING_SUFFIXES = (
    # normalise / normalising / normalisation -> normaliz…
    (re.compile(r"^(\w{2,})is(e|es|ed|ing|ation|ations|er|ers)$"), r"\1iz\2"),
    # analyse / analysed -> analyz…
    (re.compile(r"^(\w{2,})ys(e|es|ed|ing|er|ers)$"), r"\1yz\2"),
    # behaviour / colours / favoured -> behavior / colors / favored
    (re.compile(r"^(\w{3,})our(s|ed|ing|ite|ites|able|ful)?$"), r"\1or\2"),
    # modelling / labelled / traveller -> modeling / labeled / traveler
    (re.compile(r"^(\w{3,}[aeiou])ll(ing|ed|er|ers)$"), r"\1l\2"),
)


def _word_key(word: str) -> str:
    """A word in one spelling (see ``_SPELLING_WORDS``), without a plural "s"."""
    w = _SPELLING_WORDS.get(word, word)
    for rx, repl in _SPELLING_SUFFIXES:
        w = rx.sub(repl, w)
    return _singular(w)


def _one_letter_typo(x: str, y: str) -> bool:
    """``x`` and ``y`` are one word with a letter added or dropped — a typo, in the
    citation or in an index record: "probabililty" / "probability" (arXiv's record),
    "fiteen" / "fifteen" (a repository's page). Both words have six letters or more and
    no digit. A letter CHANGED is not a typo by this rule: it makes another word as often
    ("Tensor networks" / "Sensor networks"), and so does a letter added to a shorter word
    ("Plane" / "Planet")."""
    if len(x) < 6 or len(y) < 6 or abs(len(x) - len(y)) != 1 or not (x.isalpha() and y.isalpha()):
        return False
    long_, short = (x, y) if len(x) > len(y) else (y, x)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def printed_reference_carries(title: str | None, printed: str | None, cited_title: str | None) -> bool:
    """Does the reference AS PRINTED carry the whole of ``title``, of which the parsed
    ``cited_title`` is only a part?

    A bibliography entry that prints no authors ("Risk bounds for CART classifiers under a
    margin condition. 2009.") can be cut by the parser at a word that looks like a name,
    so its title reaches the comparison shortened. The printed reference still holds the
    whole title. A title that is SHORTER than the parsed one is never vouched for this
    way: that is a different work whose title happens to be part of the cited one.
    """
    nt, raw = norm_title(title), norm_title(printed)
    if not nt or not raw or nt not in raw:
        return False
    return len(content_tokens(title)) > len(content_tokens(cited_title))


def carries_title(text: str | None, title: str | None) -> bool:
    """Does ``text`` (a reference) contain the whole of ``title``, word for word?

    The test for a record found by an identifier the reference prints: the identifier
    names one work, and a reference that also prints that work's whole title cites it —
    whatever else the parser glued onto the title it read ("… particles. e-Archivo",
    "… Optimization. now Publishers Inc").
    """
    nt, nx = norm_title(title), norm_title(text)
    return bool(nt) and f" {nt} " in f" {nx} "


# Where text the parser glued on after a title begins: a full stop and a space (whatever
# follows: "econ.EM", "now Publishers Inc", "In NeurIPS"), or a comma opening the pages,
# the volume, the number or the chapter.
_GLUE_RE = re.compile(
    r"(?<=[^\W_])\.\s+|,\s*(?=(?:pp?|vol|volume|no|chapter|ch)\b\.?)", re.IGNORECASE
)


def title_heads(title: str) -> list[str]:
    """Each part of a parsed title that ends where glued text could begin, shortest first."""
    return [title[: m.start()].strip() for m in _GLUE_RE.finditer(title or "")]


def same_title_as_parsed(
    parsed: str | None, title: str | None, *, parts: bool = True, ordered: bool = False
) -> bool:
    """Is ``title`` (a record's) the title a parser read as ``parsed``?

    :func:`same_title`, or the parser ran on past the title's end: the part of ``parsed``
    before a full stop and a space ("… you need. In NeurIPS", "… minimal width.
    preprint") or before a comma opening the pages or the volume ("… Reliability, pp.
    863–871") is ``title``, word for word, with at least two content words — never a
    part cut elsewhere, never the title's end.
    """
    if same_title(parsed, title, parts=parts, ordered=ordered):
        return True
    return any(
        len(content_tokens(head)) >= 2 and same_title(head, title, parts=parts, ordered=ordered)
        for head in title_heads(parsed or "")
    )


def title_without_byline(title: str | None, authors: list[str] | None) -> str:
    """``title`` without a byline run on after it, as a bibliography scraped from a
    paper's first page prints it: "Adaptive algorithms for online optimization elad hazan
    ibm" (Hazan and Seshadhri) is the title, then its first author's name and employer.

    A fixed rule: the title ends where a cited author's full name — every word of it
    longer than an initial, two words at least, in order — is printed, provided at least
    three content words precede it. A title naming a person who is not its author ("…
    Turing's test") is untouched. ``title`` is returned unchanged when the rule does not
    apply.
    """
    t = title or ""
    for name in authors or []:
        words = [w for w in re.findall(r"[^\W\d_]+", name or "") if len(w) > 1]
        if len(words) < 2:
            continue
        m = re.search(r"(?i)\b" + r"\W+".join(map(re.escape, words)) + r"\b", t)
        if m and len(content_tokens(t[: m.start()])) >= 3:
            return t[: m.start()].strip(" .,;:-")
    return t

