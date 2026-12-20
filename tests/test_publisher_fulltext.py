from citation_verifier.grounding import fulltext as ft
from citation_verifier.grounding import oa_fulltext as oa
from citation_verifier.grounding import publisher_fulltext as pub


def test_missing_credentials_skip_network(monkeypatch):
    monkeypatch.delenv('ELSEVIER_API_KEY', raising=False)
    monkeypatch.setattr(pub, '_get', lambda *a: (_ for _ in ()).throw(AssertionError()))
    assert not pub.publisher_fulltext('10.1006/example').text


def test_xml_requires_body_and_matching_doi():
    assert not pub._xml_body(b'<article><doi>10.1006/x</doi><abstract>' + b'x'*5000 + b'</abstract></article>', '10.1006/x')
    xml = b'<article><doi>10.1006/x</doi><body>' + b'Article paragraph. '*100 + b'</body></article>'
    assert pub._xml_body(xml, '10.1006/x')
    assert not pub._xml_body(xml, '10.1006/y')


def test_springer_credentials_never_in_provenance(monkeypatch):
    monkeypatch.setenv('SPRINGER_API_KEY', 'private-test-value')
    def get(url, headers, timeout):
        assert 'private-test-value' in url
        return b'<article><article-title>Example article</article-title><doi>10.1007/x</doi><body>' + b'Paragraph. '*200 + b'</body></article>'
    monkeypatch.setattr(pub, '_get', get)
    got = pub.publisher_fulltext('10.1007/x', title='Example article')
    assert got.text and got.source == 'springer_oa_api'
    assert 'private-test-value' not in str(got)


def test_dated_book_prefix_accepts_exact_chapter_heading():
    title = 'Surveys in Combinatorics, 1989: On the method of bounded differences'
    assert ft._text_matches_paper('ON THE METHOD OF BOUNDED DIFFERENCES\nColin McDiarmid', title)
    assert not ft._text_matches_paper('We cite on the method of bounded differences.', title)
    assert not ft._text_matches_paper('Statistical techniques\nSome unrelated article', title)
    assert not ft._text_matches_paper('Principles and algorithms', 'Deep Learning: Principles and algorithms')


def _openalex(monkeypatch, payload):
    import json

    from citation_verifier.grounding import paper_lookup

    monkeypatch.setattr(paper_lookup, '_get', lambda *a, **kw: json.dumps(payload).encode())


def test_catalogue_discovery_filters_and_bounds(monkeypatch):
    _openalex(monkeypatch, {'results': [
        {'title': 'Unrelated work', 'locations': [{'pdf_url': 'https://wrong/x.pdf'}]},
        {'title': 'Example distinctive title', 'locations': [
            {'pdf_url': 'https://right/x.pdf', 'landing_page_url': 'https://right/page'},
            {'pdf_url': 'https://right/x.pdf'}]}]})
    assert ft._default_web_search('"Example distinctive title" filetype:pdf', max_results=1) == ['https://right/x.pdf']


def test_search_follows_landing_page_and_records_document(monkeypatch):
    def fetch(url, **kwargs):
        assert kwargs['title'] == 'Example distinctive title'
        kwargs['report'].update(url='https://repo/file.pdf', source='linked_pdf')
        return 'Example distinctive title\n' + 'The article develops the method and provides experimental evidence. '*40
    monkeypatch.setattr(ft, 'fetch_full_text_from_url', fetch)
    got = ft.fetch_full_text_via_search_with_source('Example distinctive title', search=lambda *a, **k: ['https://repo/page'])
    assert got.url == 'https://repo/file.pdf'


def test_catalogue_same_title_wrong_authors_rejected(monkeypatch):
    _openalex(monkeypatch, {'results': [{
        'title': 'Deep learning', 'authorships': [
            {'author': {'display_name': name}} for name in ['Yann LeCun', 'Yoshua Bengio', 'Geoffrey Hinton']],
        'locations': [{'pdf_url': 'https://wrong/review.pdf'}]}]})
    assert ft._default_web_search('"Deep Learning" filetype:pdf', authors=['Ian Goodfellow', 'Yoshua Bengio', 'Aaron Courville']) == []


def test_alternate_openalex_locations_include_landing_pages(monkeypatch):
    monkeypatch.setattr(oa, '_http_get_json', lambda *a, **kw: {
        'best_oa_location': {'pdf_url': 'https://repo/first.pdf'},
        'locations': [{'pdf_url': 'https://repo/first.pdf'},
                      {'landing_page_url': 'https://repo/alternate'}]})
    assert oa._openalex_pdf_url('10.1234/x', 1) == ['https://repo/first.pdf', 'https://repo/alternate']


def test_publisher_attempted_after_oa_failure(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(oa, 'fulltext_by_doi_with_source', lambda *a, **k: ft.FullTextResult(''))
    monkeypatch.setattr(pub, 'publisher_fulltext', lambda *a, **k: ft.FullTextResult('Example article\nIntroduction\n' + 'The article develops the method and provides experimental evidence. '*40, 'elsevier_api', 'https://api.elsevier.com/article'))
    got = ft.full_text_with_trail(SimpleNamespace(doi='10.1006/x', title='Example article'))
    assert got.source == 'elsevier_api'
