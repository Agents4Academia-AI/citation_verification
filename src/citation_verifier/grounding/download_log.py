"""Download diagnostics, independent of success caches and safe to fail offline."""
from __future__ import annotations

import time
import urllib.parse
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

_collector: ContextVar[list | None] = ContextVar('download_attempts', default=None)


@contextmanager
def collect():
    attempts: list[dict] = []
    parent = _collector.get()
    token = _collector.set(attempts)
    try:
        yield attempts
    finally:
        _collector.reset(token)
        if parent is not None:
            parent.extend(attempts)


def safe_url(url: str) -> str:
    """Keep source identity but never credentials, fragments or query values."""
    p = urllib.parse.urlsplit(str(url))
    host = p.netloc.rsplit('@', 1)[-1]
    query = urllib.parse.urlencode([(k, '[redacted]') for k, _ in urllib.parse.parse_qsl(p.query)])
    return urllib.parse.urlunsplit((p.scheme, host, p.path, query, ''))


def record(url: str, transport: str, started: float, *, response=None,
           error: Exception | None = None, size: int = 0, outcome: str = '') -> dict:
    from ..diskcache import namespace_dir, write_json

    status = getattr(response, 'status', None) or getattr(response, 'status_code', None)
    final_url = getattr(response, 'url', '') or url
    headers = getattr(response, 'headers', {}) or {}
    reason = getattr(error, 'reason', error)
    # Exception text can contain credentials/URLs. Preserve type + errno instead.
    entry = {'url': safe_url(url), 'final_url': safe_url(final_url),
             'transport': transport, 'timestamp_unix': time.time(),
             'elapsed_seconds': round(time.monotonic() - started, 3),
             'http_status': status or getattr(error, 'code', None),
             'exception_type': type(error).__name__ if error else None,
             'cause_type': type(reason).__name__ if error else None,
             'errno': getattr(reason, 'errno', None),
             'content_type': headers.get('Content-Type', ''), 'bytes_received': size,
             'outcome': outcome or ('error' if error else 'downloaded' if size else 'empty_body')}
    active = _collector.get()
    if active is not None:
        active.append(entry)
    write_json(namespace_dir('download-attempts', 'v1'), uuid.uuid4().hex, entry)
    return entry


def failure_summary(attempts: list[dict]) -> str:
    failures = [a for a in attempts if a.get('outcome') in {'error', 'empty_body'}]
    if not failures:
        return 'no response (transport supplied no diagnostics)'
    a = failures[-1]
    cause = f"HTTP {a['http_status']}" if a['http_status'] else a['cause_type'] or a['outcome']
    return f"{cause} via {a['transport']} after {a['elapsed_seconds']:.1f}s"
