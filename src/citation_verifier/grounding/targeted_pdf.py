"""Locate evidence inside long PDFs; selection is not a support judgment."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter


def select_pages(texts: list[str], claim: str, *, max_pages: int = 12) -> tuple[list[int], str]:
    """Prefer explicit printed-page/chapter/section locators, else rank actual page text."""
    from .fulltext import _tokens

    navigation = [bool(re.match(r'\s*(?:CONTENTS|INDEX|BIBLIOGRAPHY|REFERENCES)\b', t, re.I)) for t in texts]
    locator = re.search(r'\b(?:pp?\.|pages?)\s*(\d+)(?:\s*[-–]\s*(\d+))?', claim, re.I)
    if locator:
        start, end = int(locator[1]), int(locator[2] or locator[1])
        wanted = set(range(start, min(end, start + max_pages - 1) + 1))
        # Printed page numbers differ from physical PDF pages. Never assume an offset.
        found = {}
        for i, text in enumerate(texts):
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if lines and lines[-1].isdigit() and int(lines[-1]) in wanted:
                found.setdefault(int(lines[-1]), []).append(i)
        if any(len(found.get(n, [])) != 1 for n in wanted):
            return [], 'Explicit printed-page locator could not be mapped uniquely.'
        return [found[n][0] for n in sorted(wanted)], 'Explicit printed-page locator; range bounded by page budget.'
    locator = re.search(r'\b(chapter|section|§)\s*(\d+(?:\.\d+)*)', claim, re.I)
    if locator:
        number = re.escape(locator[2])
        pattern = (rf'(?im)^\s*CHAPTER\s+{number}\b' if locator[1].lower() == 'chapter'
                   else rf'(?m)^\s*{number}(?![\d.])\s+[A-Za-z]')
        starts = [i for i, text in enumerate(texts) if not navigation[i] and re.search(pattern, text)]
        if not starts:
            return [], 'Explicit chapter/section locator not found in searchable page text.'
        # Chapter running headers recur; use their pages. For a section, include neighbors.
        pages = starts if locator[1].lower() == 'chapter' else [p for i in starts for p in range(i, min(i + 3, len(texts)))]
        return list(dict.fromkeys(pages))[:max_pages], 'Explicit chapter/section locator; bounded excerpt, not necessarily the whole chapter.'
    query = {w for w in _tokens(claim) if not w.isdigit()}
    tokens = [_tokens(t) for t in texts]
    counts = Counter(w for ts in tokens for w in ts & query)
    headings = [_tokens(' '.join(re.findall(
        r'(?m)^[ \t]*\d+(?:\.\d+)+[ \t]*\n([A-Z][^\n]{2,100})', text)))
        if not navigation[i] else set() for i, text in enumerate(texts)]
    scores = [sum(math.log(1 + len(texts) / counts[w]) for w in ts & query)
              / max(1, len(ts)) ** .15 for ts in tokens]
    for i, heading in enumerate(headings):
        scores[i] += 4 * sum(math.log(1 + len(texts) / counts[w]) for w in heading & query if w in counts)
        if navigation[i]:
            scores[i] = 0
    ranked = sorted(range(len(texts)), key=lambda i: (-scores[i], i))
    pages = []
    for i in ranked:
        if scores[i] <= 0 or len(pages) >= max_pages:
            break
        # Preserve neighboring context rather than return isolated matching sentences.
        context = (i, i + 1, i + 2, i + 3, i - 1) if headings[i] & query else (i, i - 1, i + 1)
        for p in context:
            if 0 <= p < len(texts) and not navigation[p] and p not in pages and len(pages) < max_pages:
                pages.append(p)
    return sorted(pages), 'Claim-term search over page text with neighboring context; selected excerpts only.'


def evidence_for_claim(url: str, claim: str, *, max_pages: int = 12) -> dict | None:
    """Use this evaluator's saved PDF. No network, model, or preselected source hints."""
    from .fulltext_cache import read_document

    data = read_document(url)
    if not data:
        return None
    try:
        return _extract(data, url, claim, max_pages)
    except Exception:  # Optional reader must not crash verification.
        return {'text': '', 'pages': [], 'reason': 'Targeted PDF extraction failed.', 'partial': True}


def _extract(data: bytes, url: str, claim: str, max_pages: int) -> dict | None:
    import fitz

    from ..diskcache import key_for, namespace_dir, read_json, write_json
    from .fulltext import _damaged_text_layer
    from .local_ocr import read_scan

    with fitz.open(stream=data, filetype='pdf') as doc:
        if len(doc) <= 64:
            return None
        digest = hashlib.sha256(data).hexdigest()
        root = namespace_dir('targeted-pdf', 'v4')
        key = key_for(digest, claim, str(max_pages))
        cached = read_json(root, key)
        if isinstance(cached, dict):
            return cached
        index_key = key_for(digest, 'page-text-index')
        index = read_json(root, index_key)
        texts = index['texts'] if isinstance(index, dict) else [page.get_text() for page in doc]
        if not isinstance(index, dict):
            write_json(root, index_key, {'texts': texts, 'sha256': digest})
        pages, reason = select_pages(texts, claim, max_pages=max_pages)
        chunks = []
        for i in pages:
            page_key = key_for(digest, str(i), 'page-evidence')
            saved = read_json(root, page_key)
            if isinstance(saved, dict):
                text = saved['text']
            else:
                text = texts[i]
                if len(text.strip()) < 100 or _damaged_text_layer(text):
                    text = read_scan(data, pages=[i], max_pages=1)
                if text:
                    write_json(root, page_key, {'text': text})
            if text.strip():
                chunks.append((i + 1, text))
        result = {'url': url, 'sha256': digest, 'pages': [n for n, _ in chunks],
                  'total_pages': len(doc), 'partial': True, 'reason': reason,
                  'text': '\n\n'.join(f'[PDF page {n}; selected excerpt]\n{text}' for n, text in chunks)}
        write_json(root, key, result)
        return result
