import ssl
import urllib.error

import pytest

from citation_verifier.grounding import fulltext as ft
from citation_verifier.grounding import recovery


def test_transient_failure_then_success_stops_without_fallback(monkeypatch):
    calls = []
    def attempt(url, timeout):
        calls.append(url)
        return (b'', TimeoutError()) if len(calls) == 1 else (b'%PDF-ok', None)
    monkeypatch.setattr(ft, '_http_get_bytes_once', attempt)
    monkeypatch.setattr(recovery, 'pdf_transport_fallback', lambda *a, **k: pytest.fail('unneeded fallback'))
    assert ft._http_get_bytes('https://example.org/p.pdf', 1) == b'%PDF-ok'
    assert len(calls) == 2


def test_exhausted_transient_retries_use_alternate_transport(monkeypatch):
    calls = []
    def attempt(url, timeout):
        calls.append('urllib')
        return b'', urllib.error.URLError(TimeoutError())
    def fallback(url, **kwargs):
        calls.append('requests')
        return b'%PDF-ok'
    monkeypatch.setattr(ft, '_http_get_bytes_once', attempt)
    monkeypatch.setattr(recovery, 'pdf_transport_fallback', fallback)
    assert ft._http_get_bytes('https://example.org/p.pdf', 1) == b'%PDF-ok'
    assert calls == ['urllib', 'urllib', 'requests']


@pytest.mark.parametrize('code', [404, 410, 429])
def test_missing_file_and_long_rate_limit_do_not_retry_or_fallback(monkeypatch, code):
    calls = []
    def attempt(url, timeout):
        calls.append(url)
        return b'', urllib.error.HTTPError(url, code, 'failure', {'Retry-After': '120'}, None)
    monkeypatch.setattr(ft, '_http_get_bytes_once', attempt)
    monkeypatch.setattr(recovery, 'pdf_transport_fallback', lambda *a, **k: pytest.fail('unneeded fallback'))
    assert ft._http_get_bytes('https://example.org/p.pdf', 1) == b''
    assert len(calls) == 1


def test_bounded_http_retries_and_tls_errors():
    assert recovery.transient_retry_delay(urllib.error.HTTPError('https://x', 503, '', {}, None)) == .25
    assert recovery.transient_retry_delay(urllib.error.HTTPError('https://x', 429, '', {'Retry-After': '1'}, None)) == 1
    assert recovery.transient_retry_delay(urllib.error.URLError(ssl.SSLCertVerificationError())) is None


def test_all_downloads_fail_with_finite_attempts(monkeypatch):
    calls = []
    def attempt(url, timeout):
        calls.append(url)
        return b'', TimeoutError()
    monkeypatch.setattr(ft, '_http_get_bytes_once', attempt)
    monkeypatch.setattr(recovery, 'pdf_transport_fallback', lambda *a, **k: b'')
    assert ft._http_get_bytes('https://example.org/p.pdf', 1) == b''
    assert len(calls) == 2
