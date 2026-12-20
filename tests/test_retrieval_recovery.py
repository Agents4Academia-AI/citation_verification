from types import SimpleNamespace

from citation_verifier.backends.web_search import FullTextSearcher, WebSearcher
from citation_verifier.grounding import fulltext as ft
from citation_verifier.grounding import fulltext_cache, oa_fulltext, recovery


def test_legacy_route_is_derived_from_doi():
    assert recovery.legacy_pdf_urls('https://doi.org/10.1007/example') == ['https://link.springer.com/content/pdf/10.1007/example.pdf']
    assert recovery.legacy_pdf_urls('10.5555/example') == []


def test_archive_requires_same_document_and_no_credentials(monkeypatch):
    calls = []
    target = 'http://web.archive.org/web/123/http://author.example/p.pdf'
    def get(*args):
        calls.append(args)
        return {'archived_snapshots': {'closest': {'available': True, 'status': '200', 'url': target}}}
    monkeypatch.setattr(oa_fulltext, '_http_get_json', get)
    assert recovery.archived_url('https://author.example/p.pdf') == target.replace('http://web.archive', 'https://web.archive')
    assert recovery.archived_url('https://author.example/other.pdf') == ''
    assert recovery.archived_url('https://author.example/p.pdf?token=secret') == ''
    assert recovery.archived_url('https://user:secret@author.example/p.pdf') == ''
    assert len(calls) == 2


def test_retry_has_separate_bounded_budget_and_reuses_result(monkeypatch):
    calls = []
    def search(self, query):
        calls.append(query)
        return ['https://author.example/p.pdf'], []
    monkeypatch.setattr(WebSearcher, '__call__', search)
    finder = FullTextSearcher(max_papers=1)
    finder('"Paper title" filetype:pdf')
    finder.retry('"Paper title" filetype:pdf', ['old host failed'])
    finder.retry('"Paper title" filetype:pdf', ['old host failed'])
    assert finder('another paper') == []
    assert len(calls) == 2
    assert 'old host failed' in calls[1]
    assert 'without filetype or year' in calls[1]


def test_retry_only_after_unusable_download(monkeypatch):
    class Search:
        retries = 0
        def __call__(self, *args, **kwargs): return ['https://wrong.example/page']
        def retry(self, query, failures, **kwargs):
            self.retries += 1
            assert failures
            return ['https://right.example/page']
    search = Search()
    monkeypatch.setattr(ft, 'fetch_full_text_from_url', lambda url, **kw: ('Paper title\nA. Author\nIntroduction\n' + 'The article develops the method and provides experimental evidence. '*40) if 'right.' in url else '')
    got = ft.fetch_full_text_via_search_with_source('Paper title', authors=['A. Author'], search=search)
    assert got.url == 'https://right.example/page'
    assert search.retries == 1


def test_reference_cache_avoids_all_retrieval(monkeypatch, tmp_path):
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    calls = []
    def retrieve(*args, **kwargs):
        calls.append(1)
        return ft.FullTextResult('body', 'web_search', 'https://author.example/p.pdf')
    monkeypatch.setattr(ft, '_retrieve_full_text', retrieve)
    paper = SimpleNamespace(title='Paper title', authors=['Author'], year=1990)
    assert ft.full_text_with_trail(paper) == ft.full_text_with_trail(paper)
    assert len(calls) == 1


def test_pdf_bytes_retained_with_hash(monkeypatch, tmp_path):
    import hashlib
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    data = b'%PDF-test-content'
    fulltext_cache.write_document('https://author.example/p.pdf', data)
    digest = hashlib.sha256(data).hexdigest()
    assert (fulltext_cache.cache_dir() / (digest + '.pdf')).read_bytes() == data


def test_local_ocr_precedes_paid_reader(monkeypatch):
    from citation_verifier.grounding import local_ocr
    monkeypatch.setattr(local_ocr, 'read_scan', lambda *a, **k: 'Recovered scan text')
    monkeypatch.setattr(ft, '_looks_scanned', lambda *a, **k: True)
    text, how, _ = ft._pdf_text(b'%PDF-invalid', 'Paper title')
    assert text == 'Recovered scan text'
    assert how == 'local_ocr'


def test_index_traversal_is_bounded_and_same_site():
    html = ''.join(f'<a href="/library/technical-reports-{n}/">Reports {n}</a>' for n in range(5))
    html += '<a href="https://other.example/library/reports/">Reports 12</a>'
    got = recovery.listing_links(html, 'https://author.example/library/technical-reports/')
    assert len(got) == 3
    assert all(url.startswith('https://author.example/library/') for url in got)
    assert recovery.listing_links(html, 'https://author.example/news/') == []


def test_github_pdf_uses_raw_content(monkeypatch):
    calls = []
    monkeypatch.setattr(ft, '_http_get_bytes', lambda url, timeout: calls.append(url) or b'%PDF-example')
    monkeypatch.setattr(ft, '_pdf_text', lambda *a: ('Paper title', '', ''))
    assert ft.fetch_full_text_from_url('https://github.com/org/repo/blob/main/p.pdf') == 'Paper title'
    assert calls == ['https://raw.githubusercontent.com/org/repo/main/p.pdf']


def test_archive_recovers_pdf_linked_from_bibliography(monkeypatch):
    archive = 'https://web.archive.org/web/123/http://old.example/p.pdf'
    def get(url, timeout):
        if url == 'https://author.example/bibliography':
            return b'<a href="http://old.example/p.pdf">Paper title</a>'
        if url == archive:
            return b'%PDF-example'
        return b''
    monkeypatch.setattr(ft, '_http_get_bytes', get)
    monkeypatch.setattr(recovery, 'archived_url', lambda url: archive if url == 'http://old.example/p.pdf' else '')
    monkeypatch.setattr(ft, '_pdf_text', lambda *a: ('Paper title\nA. Author', '', ''))
    report = {}
    assert ft.fetch_full_text_from_url('https://author.example/bibliography', title='Paper title', report=report)
    assert report['url'] == archive


def test_legacy_bf_accession_case():
    assert recovery.legacy_pdf_urls('10.1007/bf01234567') == ['https://link.springer.com/content/pdf/10.1007/BF01234567.pdf']


def test_archive_retries_transient_failure_and_caches_success(monkeypatch, tmp_path):
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    calls = []
    snapshot = {'archived_snapshots': {'closest': {'available': True, 'status': '200',
                'url': 'http://web.archive.org/web/123/http://author.example/Paper.pdf'}}}
    def get(*args):
        calls.append(args)
        return {} if len(calls) == 1 else snapshot
    monkeypatch.setattr(oa_fulltext, '_http_get_json', get)
    assert recovery.archived_url('https://author.example/Paper.pdf').startswith('https://web.archive.org/')
    assert recovery.archived_url('https://author.example/Paper.pdf').startswith('https://web.archive.org/')
    assert len(calls) == 2
    assert recovery.archived_url('https://author.example/paper.pdf') == ''
    assert len(calls) == 3


def test_archive_does_not_cache_failure_or_retry_valid_empty_result(monkeypatch, tmp_path):
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    calls = []
    monkeypatch.setattr(oa_fulltext, '_http_get_json', lambda *a: calls.append(a) or {'archived_snapshots': {}})
    assert recovery.archived_url('https://author.example/p.pdf') == ''
    assert recovery.archived_url('https://author.example/p.pdf') == ''
    assert len(calls) == 2
