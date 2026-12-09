"""Optional Parallel discovery through OpenRouter; retain the actual search evidence."""
from __future__ import annotations

import json
import os
import urllib.request


def search(query: str, *, engine: str = 'parallel') -> dict:
    if engine not in {'parallel', 'exa'}:
        raise ValueError('Unsupported fallback search provider')
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key:
        return {'error': 'OPENROUTER_API_KEY is not configured', 'cost_usd': 0, 'sources': []}
    body = {
        'model': 'anthropic/claude-haiku-4.5',
        'input': [{'role': 'system', 'content': 'Search exactly once. Copy the query verbatim, including punctuation and initials. Do not rewrite it.'},
                  {'role': 'user', 'content': query}],
        'tools': [{'type': 'openrouter:web_search', 'parameters': {
            'engine': engine, 'mode': 'basic' if engine == 'parallel' else 'auto', 'max_uses': 1,
            'max_results': 20, 'max_total_results': 20, 'max_characters': 1000}}],
        'max_output_tokens': 300,
    }
    request = urllib.request.Request('https://openrouter.ai/api/v1/responses',
        data=json.dumps(body).encode(), headers={
            'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=60) as response:
        raw = json.load(response)
    return parse_response(query, raw, engine=engine)


def parse_response(query: str, raw: dict, *, engine: str = 'parallel') -> dict:
    """Preserve provider results and expose query changes for separate benchmark checks."""
    actions = [x.get('action', {}) for x in raw.get('output', [])
               if x.get('type') == 'openrouter:web_search']
    actual = [a.get('query') for a in actions]
    report = {'provider': engine, 'query': query, 'executed_queries': actual,
              'query_matches': actual == [query], 'raw_response': raw,
              'cost_usd': raw.get('usage', {}).get('cost', 0) or 0, 'sources': []}
    if len(actions) != 1:
        report['error'] = 'Expected exactly one search action'
        return report
    report['sources'] = actions[0].get('sources', [])
    return report
