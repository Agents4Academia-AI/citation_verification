"""On-disk cache for reference resolution.

Resolving one reference costs 2–19 seconds: the cascade tries DOI/arXiv ids, then S2,
arXiv and Crossref title matches, then a broad search, and a rate-limited source is
retried with backoff. Bibliographic records do not change, so paying that once per
reference — rather than once per reference *per run* — is free correctness-preserving
speed. Measured on the comparison-table corpus: the same forty-odd references were
re-resolved on every one of nine runs.

Only SUCCESSES are cached. A miss is very often a rate limit rather than a fact about the
world — the same key failed back-to-back and resolved once spaced out — so caching it
would freeze a transient failure into a permanent one.

Location: ``$CITATION_VERIFIER_CACHE`` if set, else ``$XDG_CACHE_HOME/citation-verifier``,
else ``~/.cache/citation-verifier``. Every operation fails soft: an unwritable or corrupt
cache degrades to no cache, never to an error.

Entries are keyed on the code that made them as well as the reference: the version label
is followed by a fingerprint of the grounding modules (:func:`code_fingerprint`), so a
change to how a record is chosen or read retires the entries the old code chose, without
anyone remembering to bump the label. A variant names the settings that change what the
sources answer (a Semantic Scholar key does: with it, S2 answers).
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import Any

from ..diskcache import clear as _clear
from ..diskcache import key_for, namespace_dir, read_json, write_json

__all__ = ["cache_dir", "clear", "code_fingerprint", "read", "versioned", "write"]

_VERSION = "v16"  # bump when the parsing — or the choice among records — that produces a Resolved changes

# The modules whose code decides which record a reference resolves to and what it says.
_GROUNDING_SOURCES = (
    "resolver.py", "paper_lookup.py", "title_match.py", "names.py", "resolve_cache.py",
    "../venues.py", "../bibnotes.py",
)


@functools.lru_cache(maxsize=1)
def code_fingerprint() -> str:
    """A short hash of the grounding modules' source (see the module docstring)."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for name in _GROUNDING_SOURCES:
        try:
            h.update((here / name).read_bytes())
        except OSError:
            h.update(name.encode())
    return h.hexdigest()[:12]


def versioned(label: str, variant: str = "") -> str:
    """A cache version: ``label``, the code fingerprint, and the settings variant."""
    return f"{label}-{code_fingerprint()}" + (f"-{variant}" if variant else "")


def cache_dir(variant: str = "") -> Path | None:
    """Where entries are stored, or ``None`` when caching is off."""
    return namespace_dir("resolve", versioned(_VERSION, variant))


def _key(ident: str) -> str:
    """A stable key for this identifier."""
    return key_for(ident)


def read(reference: str, model: Any, variant: str = "") -> Any | None:
    """A previously cached ``Resolved`` for this reference, or ``None``."""
    data = read_json(cache_dir(variant), _key(reference)) if (reference or "").strip() else None
    if not isinstance(data, dict):
        return None
    try:
        return model(**data)
    except Exception:  # noqa: BLE001 — a stale shape is a miss, not a failure
        return None



def write(reference: str, resolved: Any, variant: str = "") -> None:
    """Store a successful resolution. Never raises."""
    if resolved is None or not (reference or "").strip():
        return
    try:
        payload = resolved.model_dump(mode="json")
    except AttributeError:
        return
    write_json(cache_dir(variant), _key(reference), payload)



def clear() -> int:
    """Delete every entry; returns how many were removed."""
    return _clear(cache_dir())
