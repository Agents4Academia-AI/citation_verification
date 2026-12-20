"""A note a bibliography prints where the authors belong.

Square brackets in a reference mark what the work itself does not carry, supplied by
whoever compiled the list: "[Anonymous]", "[Author unknown]", or a generator's
"[Author(s) not resolvable from retrieved metadata]" — or, unbracketed, a sentence such as
"Author list not identified in retrieved metadata.". In the author position such a note
names nobody. Read as a name, it was compared with the record's first author and reported
as a mismatch; read as the title, it made the resolver reject the record of the cited work.

Shared by the extractors, the resolver and the correctness stage, which may not depend on
one another.
"""

from __future__ import annotations

import re

__all__ = ["author_note", "without_author_note"]

# A bracketed run with a letter in it that closes the author sentence ("[…]." or the end
# of an author block). A label printed before the names ("[ABC+20] A. Author, …",
# "[12] …") is followed by the names instead, so it is no note.
_LEADING_NOTE_RE = re.compile(r"^\s*(\[[^\[\]]*[^\W\d_][^\[\]]*\])\s*(?:[.,;:](?:\s+|$)|$)")

# The same note as a plain sentence: "Author list not identified in retrieved metadata.",
# "Authors unknown.", "Anonymous." It names the authors only to say they are not given,
# and is short — a title that happens to open with "Authors" goes on to say something.
_SENTENCE_NOTE_RE = re.compile(
    r"^\s*((?:anonymous|unknown(?:\s+authors?(?:\(s\))?)?|n/a"
    r"|(?:the\s+)?(?:authors?(?:\(s\))?|author\s+list|author\s+names?)\s+"
    r"(?:(?!\b(?:and|for|with)\b)[^.\[\]:;]){0,60}?"
    r"\b(?:not\s+(?:identified|resolvable|resolved|available|found|known|provided|listed|given)"
    r"|unknown|unavailable|unidentified|unresolved|missing|withheld|n/a)\b"
    r"[^.\[\]:;]{0,60}?))\s*\.(?:\s+|$)",
    re.IGNORECASE,
)


def _note_match(text: str | None) -> re.Match[str] | None:
    return _LEADING_NOTE_RE.match(text or "") or _SENTENCE_NOTE_RE.match(text or "")


def author_note(text: str | None) -> str:
    """The note that opens ``text`` in place of its authors, or ``""``."""
    m = _note_match(text)
    return m.group(1) if m else ""


def without_author_note(text: str | None) -> str:
    """``text`` with an opening author note taken out (unchanged when it has none)."""
    m = _note_match(text)
    return (text or "")[m.end():] if m else (text or "")
