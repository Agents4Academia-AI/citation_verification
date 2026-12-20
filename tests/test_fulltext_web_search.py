from types import SimpleNamespace

from citation_verifier.backends.web_search import FullTextSearcher, WebSearcher
from citation_verifier.grounding import fulltext as ft
from citation_verifier.grounding import oa_fulltext as oa
from citation_verifier.grounding import publisher_fulltext as pub


def test_search_budget_and_dedup(monkeypatch):
    calls = []
    def search(self, query):
        calls.append(query)
        return ['https://repo/work.pdf'], ['https://repo/work.pdf']
    monkeypatch.setattr(WebSearcher, '__call__', search)
    finder = FullTextSearcher(max_papers=1)
    assert finder('first') == ['https://repo/work.pdf']
    assert finder('first') == ['https://repo/work.pdf']
    assert finder('second') == []
    assert calls == ['first']
    assert finder.searcher.max_uses == 2


def test_cascade_reaches_web_fallback(monkeypatch):
    monkeypatch.setattr(ft, 'fetch_full_text_from_url', lambda *a, **k: '')
    monkeypatch.setattr(oa, 'fulltext_by_doi_with_source', lambda *a, **k: ft.FullTextResult(''))
    monkeypatch.setattr(pub, 'publisher_fulltext', lambda *a, **k: ft.FullTextResult(''))
    finder = object()
    calls = []
    def fetch(title, **options):
        calls.append(options.get('search'))
        return ft.FullTextResult('Example\n1 Introduction\n' + 'The paper describes the method and evaluates its predictions. ' * 40, 'web_search', 'https://repo/work.pdf') if options.get('search') is finder else ft.FullTextResult('')
    monkeypatch.setattr(ft, 'fetch_full_text_via_search_with_source', fetch)
    got = ft.full_text_with_trail(SimpleNamespace(title='Example', doi='10.1234/x'), search=finder)
    assert got.source == 'web_search'
    # with a DOI, its copies were already asked of OpenAlex: no OpenAlex title search
    assert calls == [finder]
    calls.clear()
    got = ft.full_text_with_trail(SimpleNamespace(title='Example', doi='', url=''), search=finder)
    assert got.source == 'web_search'
    assert calls == [None, finder]


def test_web_document_wrong_authors_rejected(monkeypatch):
    monkeypatch.setattr(ft, 'fetch_full_text_from_url', lambda *a, **k: 'Deep Learning\nYann LeCun and Geoffrey Hinton')
    got = ft.fetch_full_text_via_search_with_source('Deep Learning', authors=['Ian Goodfellow'], search=lambda *a, **k: ['https://wrong/p.pdf'])
    assert not got.text
    assert 'identity' in got.tried[0]


def test_author_check_handles_diacritics_and_pdf_spacing():
    assert ft._authors_in_text('S t e p h a n e B o u c h e r o n\nGabor Lugosi', ['Stéphane Boucheron', 'Gábor Lugosi'])


def test_search_error_is_reported():
    def unavailable(*a, **k):
        raise TimeoutError()
    got = ft.fetch_full_text_via_search_with_source('Example title', search=unavailable)
    assert got.tried == ('full-text search failed (TimeoutError)',)


def test_search_continues_past_front_matter(monkeypatch):
    def fetch(url, **options):
        options['report'].update(url=url, source='resolved_url' + (ft.PREVIEW_LABEL if 'front_matter' in url else ''))
        return 'Deep Learning Ian Goodfellow\n1 Introduction\n' + 'This chapter develops learning algorithms and their mathematical foundations. ' * 40
    monkeypatch.setattr(ft, 'fetch_full_text_from_url', fetch)
    got = ft.fetch_full_text_via_search_with_source('Deep Learning', authors=['Ian Goodfellow'], search=lambda *a, **k: ['https://book/front_matter.pdf', 'https://book/complete.pdf'])
    assert got.url == 'https://book/complete.pdf'
    assert ft._is_preview('https://book/front_matter.pdf')


def test_paper_mentioned_only_in_references_is_not_the_paper():
    title = 'Note on the sampling error of the difference between correlated proportions or percentages'
    text = "McNemar's test\nFrom Wikipedia, the free encyclopedia\n" + 'Explanatory material. '*150 + '\nReferences\nQ. McNemar. ' + title
    assert not ft._search_document_matches(text, title, ['Q. McNemar'])
    assert ft._search_document_matches(title + '\nQ. McNemar\nActual article body', title, ['Q. McNemar'])
