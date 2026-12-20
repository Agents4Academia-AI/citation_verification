import json
import urllib.error
import urllib.request
from email.message import Message

from citation_verifier.grounding import download_log
from citation_verifier.grounding import fulltext as ft


def test_http_failure_is_distinct_from_timeout_and_persisted(monkeypatch, tmp_path):
    from citation_verifier.grounding import recovery
    monkeypatch.setattr(recovery, 'pdf_transport_fallback', lambda *a, **k: b'')
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    def fail(request, **kwargs):
        if request.full_url.startswith('http:'):
            raise urllib.error.HTTPError(request.full_url, 403, 'Forbidden', {}, None)
        raise urllib.error.URLError(TimeoutError('timed out'))
    monkeypatch.setattr(urllib.request, 'urlopen', fail)
    with download_log.collect() as attempts:
        assert ft._http_get_bytes('http://example.org/p.pdf?key=secret', 1) == b''
    assert [a['transport'] for a in attempts] == ['urllib', 'urllib', 'urllib']
    assert attempts[0]['http_status'] == 403
    assert attempts[1]['cause_type'] == 'TimeoutError'
    assert all(a['elapsed_seconds'] >= 0 for a in attempts)
    assert 'TimeoutError' in download_log.failure_summary(attempts)
    files = list((tmp_path / 'download-attempts/v1').glob('*.json'))
    assert len(files) == 3
    assert 'secret' not in ''.join(f.read_text() for f in files)


def test_inspection_keeps_both_failed_download_attempts(monkeypatch):
    from citation_verifier.backends.retrieval_agent import RetrievalAgent
    def fail(*args, **kwargs):
        raise urllib.error.HTTPError('https://example.org/p', 503, 'Unavailable', {}, None)
    monkeypatch.setattr(urllib.request, 'urlopen', fail)
    report, found = RetrievalAgent.inspect('https://example.org/p', 'Paper', ['Author'])
    assert not found.text
    assert 'HTTP 503' in report['error']
    assert len(report['download_attempts']) == 4
    assert all(a['http_status'] == 503 for a in report['download_attempts'])


def test_success_records_redirect_destination_and_response_metadata(monkeypatch):
    class Response:
        status = 200
        url = 'https://cdn.example.org/p?token=secret'
        headers = Message()
        headers['Content-Type'] = 'application/pdf'
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'%PDF-test'
    monkeypatch.setattr(urllib.request, 'urlopen', lambda *a, **k: Response())
    with download_log.collect() as attempts:
        assert ft._http_get_bytes('https://example.org/p', 1) == b'%PDF-test'
    assert attempts[0]['http_status'] == 200
    assert attempts[0]['bytes_received'] == 9
    assert attempts[0]['content_type'] == 'application/pdf'
    assert 'cdn.example.org' in attempts[0]['final_url']
    assert 'secret' not in json.dumps(attempts)
