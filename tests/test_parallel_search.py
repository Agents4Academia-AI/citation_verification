import io
import json

from citation_verifier.backends import parallel_search


def test_parallel_retains_rewritten_query_results_and_records_actual_query(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    captured = []

    def reply(request, timeout):
        captured.append(json.loads(request.data))
        return io.BytesIO(json.dumps({'output': [{'type': 'openrouter:web_search',
            'action': {'query': 'Exact title A. Author 1995', 'sources': [{'url': 'https://example.org/paper.pdf'}]}}],
            'usage': {'cost': 0.03}}).encode())

    monkeypatch.setattr(parallel_search.urllib.request, 'urlopen', reply)
    result = parallel_search.search('Exact title A. Author 1995')
    assert result['sources'] == [{'url': 'https://example.org/paper.pdf'}]
    assert result['cost_usd'] == 0.03
    assert captured[0]['tools'][0]['parameters']['engine'] == 'parallel'
    assert captured[0]['tools'][0]['parameters']['max_uses'] == 1
    mismatch = parallel_search.search('Different query')
    assert mismatch['sources'] == result['sources']
    assert not mismatch['query_matches']
    assert mismatch['executed_queries'] == ['Exact title A. Author 1995']
    assert 'error' not in mismatch
    assert mismatch['cost_usd'] == 0.03


def test_parallel_without_key_does_not_call_network(monkeypatch):
    monkeypatch.delenv('OPENROUTER_API_KEY', raising=False)
    assert parallel_search.search('title')['cost_usd'] == 0


def test_exa_is_explicit_and_uses_same_result_limits(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    def reply(request, timeout):
        parameters = json.loads(request.data)['tools'][0]['parameters']
        assert parameters == {'engine': 'exa', 'mode': 'auto', 'max_uses': 1,
                              'max_results': 20, 'max_total_results': 20, 'max_characters': 1000}
        return io.BytesIO(json.dumps({'output': [{'type': 'openrouter:web_search',
            'action': {'query': 'title', 'sources': [{'url': 'https://example.org/paper.pdf'}]}}]}).encode())
    monkeypatch.setattr(parallel_search.urllib.request, 'urlopen', reply)
    assert parallel_search.search('title', engine='exa')['provider'] == 'exa'
