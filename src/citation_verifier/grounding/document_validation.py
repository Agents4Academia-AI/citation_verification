"""Document identity and content checks, separate from scientific claim judging."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re

from ..diskcache import key_for, namespace_dir, write_json


@dataclasses.dataclass(frozen=True)
class DocumentCheck:
    status: str
    reason: str
    limitations: tuple[str, ...] = ()


def assess_document(text: str, *, title: str = '', authors=None, source: str = '',
                    url: str = '', year=None, doi: str = '') -> DocumentCheck:
    """Reject clear substitutes; ambiguous evidence never counts as success."""
    from .fulltext import _authors_in_text, _text_matches_paper

    opening = text[:3000]
    limits = []
    if len(text) >= 200_000:
        limits.append('Extracted text is capped; this is not complete-document coverage.')
    if 'scan' in source or '[page 1]' in opening:
        limits.append('OCR may contain errors, particularly in equations.')
    years = re.findall(r'\b(?:19|20)\d{2}\b', opening[:1800])
    if year and years and str(year) not in years:
        limits.append('Opening dates differ from the citation year; edition/version needs review.')
    if re.search(r'(?i)\b(?:draft|preprint|working paper)\b', opening):
        limits.append('Document identifies itself as a draft, preprint or working paper.')
    low = opening.lower()
    # A work that is itself lecture notes, slides or a review is not rejected for being one.
    own_kind = (title or '').lower()
    reason = ''
    if not text.strip():
        reason = 'No source text.'
    elif (re.search(r'(?im)^\s*(?:presenter|presented by|paper authors|slides (?:by|for)|lecture notes|journal club)\s*[:\-]?', opening)
          and not re.search(r'\b(?:lecture|slides|notes|tutorial|presentation)\b', own_kind)):
        reason = 'Presentation or teaching material, not the cited article/book.'
    elif (re.search(r'(?im)^\s*Reading\s*:', opening)
          and re.search(r'\b[A-Z]{2,5}\s*\d{3,4}\b', opening)):
        reason = 'Course material that lists the cited paper as assigned reading.'
    elif (re.search(r'(?i)\A\s*(?:book review|review of the book|bibliography|references)\s*[:\n]', opening[:500])
          and not re.search(r'\b(?:review|bibliography)\b', own_kind)):
        reason = 'Review or bibliography, not the cited work.'
    elif r'\includepdf' in text and len(text) < 3000:
        reason = 'LaTeX wrapper without the embedded paper body.'
    elif ('your use of the jstor archive' in low or 'share your story' in low) and len(text) < 3000:
        reason = 'Repository or licensing cover sheet without the paper body.'
    # A publisher's preview is not rejected: it is read and labelled as the first pages
    # (fulltext.PREVIEW_LABEL), and is then never taken for the whole work.
    if reason:
        check = DocumentCheck('rejected', reason, tuple(limits))
    elif doi and (found := re.search(r'(?i)\bdoi\s*:\s*(10\.\d{4,9}/[^\s<>]+)', opening[:1800])) and found[1].rstrip('.,;').lower() != doi.lower():
        check = DocumentCheck('unverified', 'Opening DOI differs from the requested DOI; version or identity needs review.', tuple(limits))
    elif title and not _text_matches_paper(text, title):
        check = DocumentCheck('unverified', 'Requested title not established in document opening.', tuple(limits))
    elif authors and not _authors_in_text(text[:12000], authors):
        check = DocumentCheck('unverified', 'Requested author identity not established in document opening.', tuple(limits))
    else:
        words = len(text.split())
        # Short genuine notes are possible: do not label them wrong, but require review.
        bullet_lines = len(re.findall(r'(?m)^\s*[•●▪–]\s*', text[:5000]))
        if bullet_lines >= 8:
            check = DocumentCheck('unverified', 'Bullet-dominated opening may be slides or a summary; document type needs review.', tuple(limits))
        elif words < 300:
            check = DocumentCheck('unverified', 'Too little body text to distinguish an abstract or metadata from the work.', tuple(limits))
        else:
            check = DocumentCheck('accepted', 'Title/authors and substantive document text found; no clear substitute detected.', tuple(limits))
    identity = dict(title=title, authors=authors or [], year=year, url=url,
                    sha256=hashlib.sha256(text.encode()).hexdigest())
    write_json(namespace_dir('document-validation', 'v1'), key_for(json.dumps(identity, sort_keys=True)),
               {**identity, **dataclasses.asdict(check)})
    return check
