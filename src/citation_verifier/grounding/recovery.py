"""Recovery routes derived from document metadata and discovered URLs, never paper IDs."""
from __future__ import annotations

import hashlib
import re
import urllib.parse


def transient_retry_delay(error: Exception | None) -> float | None:
    """One short retry for transient failures; do not retry missing files or TLS errors."""
    import errno
    import http.client
    import socket
    import ssl
    import urllib.error

    if error is None:
        return None
    cause = getattr(error, 'reason', error)
    if isinstance(cause, ssl.SSLError):
        return None
    if isinstance(error, urllib.error.HTTPError):
        if error.code not in {408, 429, 500, 502, 503, 504}:
            return None
        retry_after = (error.headers or {}).get('Retry-After')
        if retry_after is not None:
            try:
                delay = float(retry_after)
            except ValueError:
                return None  # Do not ignore an HTTP-date or malformed rate-limit instruction.
            return max(0.25, delay) if 0 <= delay <= 2 else None
        return 0.25
    if isinstance(cause, TimeoutError | ConnectionError | http.client.RemoteDisconnected
                          | http.client.IncompleteRead):
        return 0.25
    if isinstance(cause, OSError) and cause.errno in {errno.ECONNRESET, errno.ETIMEDOUT,
                                                   errno.ECONNREFUSED, socket.EAI_AGAIN}:
        return 0.25
    return None


def legacy_pdf_urls(doi: str) -> list[str]:
    from .oa_fulltext import _norm_doi

    doi = _norm_doi(doi)
    if doi.lower().startswith('10.1007/'):
        # Legacy Springer file paths preserve the uppercase BF accession prefix.
        doi = re.sub(r'(?i)^10\.1007/bf(?=\d+$)', '10.1007/BF', doi)
        return ['https://link.springer.com/content/pdf/' + urllib.parse.quote(doi, safe='/') + '.pdf']
    return []


def archived_url(url: str, *, timeout: int = 10) -> str:
    """Resolve one public, credential-free URL to its available archive snapshot."""
    from .oa_fulltext import _http_get_json

    parts = urllib.parse.urlsplit(url)
    if (parts.scheme not in {'http', 'https'} or not parts.hostname
            or parts.username or parts.password or parts.query
            or parts.hostname in {'web.archive.org', 'archive.org'}):
        return ''
    from ..diskcache import namespace_dir, read_json, write_json

    root = namespace_dir('archive-locations', 'v1')
    key = hashlib.sha256(url.encode()).hexdigest()  # URL paths are case-sensitive.
    data = read_json(root, key)
    if not isinstance(data, dict):
        api_url = 'https://archive.org/wayback/available?' + urllib.parse.urlencode({'url': url})
        data = _http_get_json(api_url, timeout)
        if not isinstance(data, dict) or 'archived_snapshots' not in data:
            # A timeout/invalid response is not evidence that no snapshot exists.
            data = _http_get_json(api_url, timeout)
        if not isinstance(data, dict):
            return ''
    snapshot = data.get('archived_snapshots', {}).get('closest', {})
    target = snapshot.get('url', '')
    # The API may not return arbitrary hosts or a different original document.
    parsed = urllib.parse.urlsplit(target)
    if (snapshot.get('available') and str(snapshot.get('status')) == '200'
            and parsed.hostname == 'web.archive.org' and '/web/' in parsed.path):
        embedded = parsed.path.split('/', 3)[-1]
        original = urllib.parse.urlsplit(embedded)
        if (original.hostname == parts.hostname
                and urllib.parse.unquote(original.path) == urllib.parse.unquote(parts.path)):
            write_json(root, key, data)
            return target.replace('http://web.archive.org/', 'https://web.archive.org/', 1)
    return ''


def listing_links(page: str, url: str) -> list[str]:
    """At most three sibling report-index pages, not an unrestricted crawl."""
    from .fulltext import _ANCHOR_RE, _href, _plain

    origin = urllib.parse.urlsplit(url)
    if not re.search(r'(?i)report|publication|bibliograph', origin.path):
        return []
    links = []
    for match in _ANCHOR_RE.finditer(page):
        href = _href(match.group(1))
        target = urllib.parse.urljoin(url, href).split('#')[0]
        parts = urllib.parse.urlsplit(target)
        label = _plain(match.group(2))
        if (parts.scheme in {'http', 'https'} and parts.netloc == origin.netloc
                and parts.path.rsplit('/', 2)[0] == origin.path.rsplit('/', 2)[0]
                and target != url and not parts.query
                and re.search(r'(?i)report|publication|bibliograph', parts.path)
                and re.search(r'(?i)report|publication|\d+\s*[-–]\s*\d+', label)
                and target not in links):
            links.append(target)
    return links[:3]


def pdf_transport_fallback(url: str, *, timeout: int) -> bytes:
    """Some legacy PDF servers return HTML to urllib but work with requests."""
    import time

    from .download_log import record

    started = time.monotonic()
    response = None
    try:
        import requests

        with requests.get(url, timeout=timeout, stream=True) as response:
            response.raise_for_status()
            data = response.raw.read(25_000_001, decode_content=True)
            record(url, 'requests_pdf_fallback', started, response=response, size=len(data),
                   outcome='downloaded' if len(data) <= 25_000_000 and data.startswith(b'%PDF-')
                   else 'size_limit' if len(data) > 25_000_000 else 'not_pdf')
            return data if len(data) <= 25_000_000 and data.startswith(b"%PDF-") else b""
    except Exception as exc:
        record(url, 'requests_pdf_fallback', started, response=response, error=exc)
        return b""
