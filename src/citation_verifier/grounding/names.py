"""Is this the same person? Fixed rules for the forms a name takes in a bibliography.

Two names are one person when some reading of each gives the same surname and given
names that agree. Nothing here is a similarity score: every equivalence is one of the
rules below, so "Qian Zhang" and "Qing Zhang" are two people, as are "Gustau" and
"Gustavo", however close the letters.

Surname — equal once case, accents, hyphens, spaces and apostrophes are dropped
("El-Yaniv" = "El Yaniv", "Müller" = "Muller", "O'Neill" = "ONeill"), with three written
variants of one surname: a leading particle joined, apart or left out ("de Groot",
"DeGroot", "Groot"); a German umlaut spelled out ("Köpken" = "Koepken"); and a caron
accent a source failed to decode ("Mrkvsi'c" for "Mrkšić").

Given names — compared in order. Two full names agree when they are the same word, or
the same syllables written joined, apart or hyphenated ("Tianhe" = "Tian-He" = "Tian
He"). An initial agrees with a name that starts with it, and initials with initials of
the same letters ("T.-H." = "T. H." = "TH" for "Tian-He"). A side may leave out middle
names or give no given name at all ("Zhang" agrees with any Zhang).

Readings — a name is read in every order its form allows: "Last, Given" (comma),
"Last Initials" (Vancouver, "Zhang T"), "Given … Last" (with a two-word or particle
surname: "Pierre Del Moral", "Diego Perez Liebana"), and "Last Given" (family name
first, "Zhang Tianhe"). Printing faults with one fixed reading are undone first: a lone
capital split from its word ("V aswani" -> "Vaswani"), initials glued to the surname
("YangZ"), a given name glued to the surname ("TimBrooks", or family name first as an
index prints it, "BergstraJames"), a LaTeX accent command left in the name
("Konr\\'ad"), footnote marks and a "Jr."/"III" suffix.

Shared by the resolver and the correctness stage, which may not depend on each other.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

__all__ = ["same_person", "surname_keys", "is_initials"]

_PARTICLES = frozenset(
    "van von de der den del della dei di da das dos du le la les ten ter bin ben al el st".split()
)
_SUFFIX_RE = re.compile(r"[\s,]+(?:jr|sr|ii|iii|iv)\.?\s*$", re.IGNORECASE)
_MARKS_RE = re.compile(r"[†‡*§¶#\d]+")
# Letters NFKD leaves alone, and stray accent glyphs a PDF sets beside a letter.
_LETTER_FOLD = str.maketrans({
    "ß": "ss", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "œ": "oe",
    "Œ": "OE", "đ": "d", "Đ": "D", "ı": "i", "þ": "th", "Þ": "Th", "ð": "d",
    "‐": "-", "‑": "-", "–": "-", "—": "-",
})
_SPACING_ACCENTS = "ˇ˘˙˚˛˜˝´`¨^~"
_APOSTROPHES = "'’‘\"“”"
# An initial token: one to four capitals, each optionally dotted, hyphen-joined or not
# ("J.", "JA", "C-F", "C.-F.", "M.L.").
# A LaTeX accent command left in a name ("Konr\\'ad", "J\\"org", "Ond\\v{r}ej").
_LATEX_ACCENT_RE = re.compile(r"\\[`'^\"~=.uvHtcdbkr]\s*\{?\s*([A-Za-z])\s*\}?")
_UMLAUT_SPELLED = (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"))


def _fold(text: str) -> str:
    s = "".join(c for c in (text or "").translate(_LETTER_FOLD) if c not in _SPACING_ACCENTS)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _key(text: str) -> str:
    """A surname or given name as compared: folded, no spaces, hyphens or apostrophes."""
    return re.sub(r"[\s\-.'’‘\"“”]", "", _fold(text))


def is_initials(token: str) -> bool:
    """``token`` is one or more initials: up to four capitals, dotted or not ("J.", "JA",
    "C-F", "Ł"), or dotted letters of either case ("J.-w.", "j.-h.")."""
    t = token or ""
    letters = [c for c in t if c.isalpha()]
    if not letters or len(letters) > 4 or not re.fullmatch(r"(?:[^\W\d_]\.?-?)+", t):
        return False
    if all(c.isupper() for c in letters):
        return True
    return bool(re.fullmatch(r"(?:[^\W\d_]\.-?)+", t))


@dataclass(frozen=True)
class _Reading:
    surname: tuple[str, ...]  # the surname's words as printed
    given: tuple[str, ...]  # the given names / initials as printed, in order


def _clean(name: str) -> str:
    s = _LATEX_ACCENT_RE.sub(r"\1", (name or "").strip()).replace("{", "").replace("}", "")
    s = _SUFFIX_RE.sub("", s)
    s = re.sub(r"(?<![^\W\d_])([^\W\d_])\.(?=[^\W\d_]{2})", r"\1. ", s)  # "N.Kasturi" -> "N. Kasturi"
    s = _MARKS_RE.sub(" ", s)
    s = re.sub(r"-\s+", "-", s)  # "Pérez- Cruz": a line break inside the name
    s = re.sub(r"^and\s+", "", s.strip(), flags=re.IGNORECASE)
    # "V aswani", "Ł ukasz": a capital the PDF set apart from the rest of its word.
    s = re.sub(r"(^|\s)([^\W\d_]) (?=[a-z])", lambda m: m.group(1) + m.group(2) if m.group(2).isupper() else m.group(0), s)
    return re.sub(r"\s+", " ", s).strip(" .,;:")


def _readings(name: str) -> list[_Reading]:
    s = _clean(name)
    split = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", s)  # "ManuelAlvarez" -> "Manuel Alvarez"
    out = _readings_of(s)
    if split != s and " " in s:
        out += [r for r in _readings_of(split) if r not in out]
    return out


def _readings_of(s: str) -> list[_Reading]:
    if not s:
        return []
    if "," in s:
        last, rest = (p.strip() for p in s.split(",", 1))
        return [_Reading(tuple(last.split()), tuple(rest.replace(",", " ").split()))] if last else []
    toks = s.split()
    if len(toks) == 1:
        return _single_token_readings(toks[0])
    initials = [is_initials(t) and not _caps_word(t, toks) for t in toks]
    out: list[_Reading] = []
    if all(initials[1:]) and not initials[0]:
        out.append(_Reading((toks[0],), tuple(toks[1:])))  # "Zhang T", "Ferrucci DA"
    # "Del Moral P", "Van Den Berg JA": a surname of several words before the initials.
    k = next((i for i, flag in enumerate(initials) if flag), None)
    if k and k > 1 and all(initials[k:]):
        out.append(_Reading(tuple(toks[:k]), tuple(toks[k:])))
    if not initials[-1]:
        # Given names first; the surname is the last word, with any particles before it,
        # or the last two words ("Perez Liebana").
        j = len(toks) - 1
        while j > 1 and toks[j - 1].lower() in _PARTICLES:
            j -= 1
        out.append(_Reading(tuple(toks[j:]), tuple(toks[:j])))
        if len(toks) >= 3 and j == len(toks) - 1 and not initials[-2]:
            out.append(_Reading(tuple(toks[-2:]), tuple(toks[:-2])))
    if not initials[0] and not any(initials[1:]):
        out.append(_Reading((toks[0],), tuple(toks[1:])))  # family name first: "Zhang Tianhe"
    if len(toks) >= 3 and re.fullmatch(r"[A-Z]", toks[-1]) and not any(initials[:-1]):
        # "Arnaud Doucet B": a lone capital after a full name is an affiliation mark
        out += [r for r in _readings_of(" ".join(toks[:-1])) if r not in out]
    return out


def _caps_word(token: str, toks: list[str]) -> bool:
    """An undotted run of capitals that is a surname in capitals, not initials: it stands
    beside dotted initials ("I. J. GOOD") or is longer than initials run."""
    if "." in token or "-" in token:
        return False
    return len(token) >= 4 or (any("." in t for t in toks if t is not token) and token is toks[-1])


def _single_token_readings(tok: str) -> list[_Reading]:
    out = [_Reading((tok,), ())]
    m = re.match(r"^(.*[a-z])([A-Z]{1,3})$", tok)  # "YangZ": initials glued to the surname
    if m:
        out.append(_Reading((m.group(1),), (m.group(2),)))
    m = re.match(r"^([A-Z][a-z]+)([A-Z][a-z]+)$", tok)
    if m:
        out.append(_Reading((m.group(2),), (m.group(1),)))  # "TimBrooks": given name glued on
        out.append(_Reading((m.group(1),), (m.group(2),)))  # "BergstraJames": family name first
    return out


def surname_keys(words: tuple[str, ...] | list[str]) -> set[str]:
    """The written variants of one surname (see the module docstring)."""
    words = [w for w in words if w]
    if not words:
        return set()
    raw = " ".join(words)
    variants = {raw}
    stripped = [w for w in words if w.lower() not in _PARTICLES]
    if stripped and len(stripped) < len(words):
        variants.add(" ".join(stripped))
    for a, b in _UMLAUT_SPELLED:
        if a in raw:
            variants.add(raw.replace(a, b))
    if len(words) == 1 and "-" in raw.strip("-"):
        variants.add(raw.split("-")[0])  # "Artés-Rodríguez" cited as "Artés"
    if any(c in raw for c in _APOSTROPHES):
        # an undecoded caron: "\v{s}" printed as "vs"
        variants.add(re.sub(r"v(?=[szcrndt])", "", raw))
    return {_key(v) for v in variants if _key(v)}


def _syllables(given: str) -> list[str]:
    return [p for p in re.split(r"[-\s]+", _fold(given).strip(".")) if p]


def _initial_letters(given: tuple[str, ...]) -> str:
    """The given names as initials: one letter per name, or per syllable of a joined one."""
    out = ""
    for g in given:
        if is_initials(g):
            out += "".join(c for c in g.lower() if c.isalpha())
        else:
            out += "".join(p[0] for p in _syllables(g) if p)
    return out


def _full_names(given: tuple[str, ...]) -> list[str]:
    return [_key(g) for g in given if not is_initials(g) and _key(g)]


# The short forms of English given names, a fixed table ("Pete Florence" = "Peter
# Florence"). A prefix rule would also join Chinese names that are different names
# ("Qian" / "Qiang", "Jing" / "Jingyi"), so only these pairs count.
_SHORT_FORMS = {
    "abby": "abigail", "alex": "alexander alexandra alexandre alexey alexei", "andy": "andrew",
    "ben": "benjamin", "beth": "elizabeth", "bill": "william", "billy": "william",
    "bob": "robert", "bobby": "robert", "charlie": "charles", "chris": "christopher christian christina christine",
    "chuck": "charles", "dan": "daniel", "danny": "daniel", "dave": "david", "dick": "richard",
    "drew": "andrew", "ed": "edward edwin", "eddie": "edward", "fred": "frederick frederic",
    "greg": "gregory", "jamie": "james", "jeff": "jeffrey jeffery", "jen": "jennifer",
    "jenny": "jennifer", "jim": "james", "jimmy": "james", "joe": "joseph", "jon": "jonathan",
    "josh": "joshua", "kate": "katherine kathryn catherine", "katie": "katherine", "ken": "kenneth",
    "larry": "lawrence", "liz": "elizabeth", "matt": "matthew", "mike": "michael",
    "nate": "nathan nathaniel", "nick": "nicholas nicolas nikolaos", "pat": "patrick patricia",
    "pete": "peter", "phil": "philip phillip", "rich": "richard", "rick": "richard", "rob": "robert",
    "ron": "ronald", "sam": "samuel samantha", "steve": "steven stephen", "ted": "edward theodore",
    "tim": "timothy", "tom": "thomas", "tony": "anthony", "will": "william", "zach": "zachary",
}
_SHORT = {k: set(v.split()) for k, v in _SHORT_FORMS.items()}


def _one_given_name(x: str, y: str) -> bool:
    return x == y or y in _SHORT.get(x, ()) or x in _SHORT.get(y, ())


def _given_agree(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    if not a or not b:
        return True  # one side gives no given name
    fa, fb = _full_names(a), _full_names(b)
    if fa and fb and not is_initials(a[0]) and not is_initials(b[0]):
        # Both spell the first given name out: the same word, or the same syllables.
        if not _one_given_name(fa[0], fb[0]):
            # one name written as two words or one ("Kwok-Leung" / "Kwok Leung")
            return "".join(fa) == "".join(fb) or fa[0] == "".join(fb) or fb[0] == "".join(fa)
        if len(fa) > 1 and len(fb) > 1 and not _one_given_name(fa[1], fb[1]):
            return False
        return True
    # One side abbreviates: initials must agree, as far as both go.
    ia, ib = _initial_letters(a), _initial_letters(b)
    # A joined name ("Tianhe") may stand for two initials ("T. H.") — compare per name too.
    ia_names = "".join(_key(g)[:1] for g in a)
    ib_names = "".join(_key(g)[:1] for g in b)
    for x in {ia, ia_names}:
        for y in {ib, ib_names}:
            short, long_ = sorted((x, y), key=len)
            if short and long_.startswith(short):
                return True
    return False


def same_person(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` name one person by the rules of the module docstring."""
    ra, rb = _readings(a), _readings(b)
    for x in ra:
        kx = surname_keys(x.surname)
        for y in rb:
            if kx & surname_keys(y.surname) and _given_agree(x.given, y.given):
                return True
    return False


def surname_printed(name: str, text: str) -> bool:
    """Is a surname ``name`` can be read with printed in ``text`` (a document's opening)?

    Every reading of the name is tried (:func:`_readings`), with the written variants of
    its surname (:func:`surname_keys`). The surname must stand as a whole word, ignoring
    case, accents, hyphens and spaces inside it ("Van den Berg", "Pérez-Cruz"). A surname
    of four letters or more may also run on into the letters around it — a PDF that
    letter-spaces ("B o u c h e r o n") or glues ("andCharlesElkan") its byline; a
    shorter one may not ("Li" is inside half the words of any text).
    """
    folded = _fold(text)
    words = re.findall(r"[^\W\d_]+", folded)
    joined = " " + " ".join(words) + " "
    letters = "".join(words)
    for reading in _readings(name):
        for key in surname_keys(reading.surname):
            if not key:
                continue
            spaced = r"\s*".join(map(re.escape, key))
            if re.search(rf" {spaced} ", joined) or (len(key) >= 4 and key in letters):
                return True
    return False
