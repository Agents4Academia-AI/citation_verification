from types import SimpleNamespace

from citation_verifier.backends.retrieval_agent import RetrievalAgent
from citation_verifier.backends.web_search import FullTextSearcher, WebSearcher
from citation_verifier.grounding.fulltext import FullTextResult


class Block(dict):
    def model_dump(self, **kwargs):
        return dict(self)


def response(blocks, stop='tool_use', searches=0):
    return SimpleNamespace(content=[Block(b) for b in blocks], stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=10, output_tokens=10,
                                                 server_tool_use=SimpleNamespace(web_search_requests=searches)))


def test_agent_reads_failure_then_follows_page_link(monkeypatch, tmp_path):
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    finder = WebSearcher(model='claude-haiku-4-5-20251001', fulltext=True)
    calls = []
    results = [response([
        {'type': 'web_search_tool_result', 'content': [{'url': 'https://author.example/list'}]},
        {'type': 'tool_use', 'id': 'a', 'name': 'inspect_url', 'input': {'url': 'https://author.example/list'}},
    ], searches=1), response([
        {'type': 'tool_use', 'id': 'b', 'name': 'inspect_url', 'input': {'url': 'https://author.example/p.pdf'}},
    ])]
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            assert 'linked source' in kwargs['messages'][-1]['content'][0]['content']
        return results.pop(0)
    monkeypatch.setattr(finder, '_anthropic_client', lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    agent = RetrievalAgent(finder)
    def inspect(url, *args):
        if url.endswith('/list'):
            return {'download_note': 'No PDF here; linked source available', 'links': [{'url': 'https://author.example/p.pdf'}]}, FullTextResult('')
        return {'matched_document': True}, FullTextResult('actual text', 'interactive_search', url)
    monkeypatch.setattr(agent, 'inspect', inspect)
    got = agent.retrieve('Paper title', ['Author'], 1990)
    assert got.url == 'https://author.example/p.pdf'
    assert len(calls) == 2
    assert all(c['model'] == 'claude-haiku-4-5-20251001' for c in calls)
    assert finder.usage.tool_calls == 3


def test_agent_does_not_fetch_local_url(monkeypatch, tmp_path):
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    finder = WebSearcher(fulltext=True)
    fake = response([{'type': 'tool_use', 'id': 'a', 'name': 'inspect_url', 'input': {'url': 'http://127.0.0.1/p.pdf'}}])
    monkeypatch.setattr(finder, '_anthropic_client', lambda: SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: fake)))
    agent = RetrievalAgent(finder, max_turns=1)
    monkeypatch.setattr(agent, 'inspect', lambda *a: (_ for _ in ()).throw(AssertionError('must not fetch')))
    assert not agent.retrieve('Paper title').text


def test_interactive_reference_budget_and_cache(monkeypatch):
    finder = FullTextSearcher(max_papers=1)
    finder.searcher.mode = 'messages'
    calls = []
    def retrieve(self, *args):
        calls.append(args)
        return FullTextResult('text')
    monkeypatch.setattr(RetrievalAgent, 'retrieve', retrieve)
    assert finder.retrieve('First paper').text == 'text'
    assert finder.retrieve('First paper').text == 'text'
    assert not finder.retrieve('Second paper').text
    assert len(calls) == 1


def test_metadata_summary_does_not_end_retrieval(monkeypatch, tmp_path):
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    finder = WebSearcher(fulltext=True)
    results = [response([{'type': 'text', 'text': 'Here are the bibliographic details.'}], stop='end_turn'),
               response([{'type': 'web_search_tool_result', 'content': [{'url': 'https://author.example/p.pdf'}]},
                         {'type': 'tool_use', 'id': 'a', 'name': 'inspect_url', 'input': {'url': 'https://author.example/p.pdf'}}], searches=1)]
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            assert 'No matching full text' in kwargs['messages'][-1]['content']
        return results.pop(0)
    monkeypatch.setattr(finder, '_anthropic_client', lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    agent = RetrievalAgent(finder)
    monkeypatch.setattr(agent, 'inspect', lambda *a: ({'matched_document': True}, FullTextResult('paper text')))
    assert agent.retrieve('Paper title').text == 'paper text'
    assert len(calls) == 2


def test_model_proposed_public_url_can_be_inspected(monkeypatch, tmp_path):
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    finder = WebSearcher(fulltext=True)
    fake = response([{'type': 'tool_use', 'id': 'a', 'name': 'inspect_url', 'input': {'url': 'https://author.example/p.pdf'}}])
    monkeypatch.setattr(finder, '_anthropic_client', lambda: SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: fake)))
    agent = RetrievalAgent(finder, max_turns=1)
    inspected = []
    def inspect(url, *args):
        inspected.append(url)
        return {'matched_document': True}, FullTextResult('verified document')
    monkeypatch.setattr(agent, 'inspect', inspect)
    assert agent.retrieve('Paper title').text == 'verified document'
    assert inspected == ['https://author.example/p.pdf']


def test_search_limit_does_not_shrink_during_tool_continuations(monkeypatch, tmp_path):
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    finder = WebSearcher(fulltext=True)
    responses = [response([
        {'type': 'web_search_tool_result', 'content': [{'url': 'https://author.example/list'}]},
        {'type': 'tool_use', 'id': 'a', 'name': 'inspect_url', 'input': {'url': 'https://author.example/list'}},
    ], searches=3), response([{'type': 'text', 'text': 'No download yet.'}], stop='end_turn'),
        response([{'type': 'text', 'text': 'No other leads.'}], stop='end_turn')]
    limits = []
    def create(**kwargs):
        limits.append(next(t['max_uses'] for t in kwargs['tools'] if t['name'] == 'web_search'))
        return responses.pop(0)
    monkeypatch.setattr(finder, '_anthropic_client', lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    agent = RetrievalAgent(finder, max_turns=3, max_searches=8)
    monkeypatch.setattr(agent, 'inspect', lambda *a: ({'error': 'No PDF here'}, FullTextResult('')))
    agent.retrieve('Paper title')
    assert limits == [8, 8, 5]


def test_long_bibliography_keeps_matching_download_link(monkeypatch):
    from citation_verifier.grounding import fulltext as ft
    title = 'Example paper on sequential reconstruction'
    navigation = ''.join(f'<a href="/nav/{n}">Menu {n}</a>' for n in range(150))
    page = navigation + '<!--' + 'x' * 650000 + '-->' + '<ul><li><a href="https://author.example/p.pdf">' + title + '</a></li></ul>'
    monkeypatch.setattr(ft, 'fetch_full_text_from_url', lambda *a, **k: '')
    monkeypatch.setattr(ft, '_http_get_bytes', lambda *a: page.encode())
    report, found = RetrievalAgent.inspect('https://example.org/bibliography', title, ['Author'])
    assert not found.text
    assert report['links'][0]['url'] == 'https://author.example/p.pdf'
