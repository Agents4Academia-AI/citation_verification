import pytest

from citation_verifier.backends.retrieval_agent import (
    _append_fallback_context,
    _pending_server_tools,
)


def test_fallback_preserves_mixed_server_client_continuation():
    messages = [{'role': 'assistant', 'content': [
        {'type': 'tool_use', 'id': 'inspect1'},
        {'type': 'server_tool_use', 'id': 'search1'}]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'inspect1', 'content': 'download failed'}]}]
    assert _pending_server_tools(messages) == {'search1'}
    assert _append_fallback_context(messages, 'Parallel results') is False
    assert len(messages) == 2
    assert [b['type'] for b in messages[-1]['content']] == ['tool_result']
    assert 'Parallel results' in messages[-1]['content'][0]['content']
    messages.append({'role': 'assistant', 'content': [{'type': 'web_search_tool_result', 'tool_use_id': 'search1'}]})
    assert not _pending_server_tools(messages)
    assert _append_fallback_context(messages, 'Exa results') is True


def test_paused_server_search_cannot_be_interrupted():
    messages = [{'role': 'assistant', 'content': [{'type': 'server_tool_use', 'id': 'search1'}]}]
    with pytest.raises(ValueError):
        _append_fallback_context(messages, 'new results')
    assert len(messages) == 1
