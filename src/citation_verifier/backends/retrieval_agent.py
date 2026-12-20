"""Bounded search/read/follow loop for full-text discovery, independent of judging."""
from __future__ import annotations

import dataclasses
import html
import ipaddress
import json
import os
import re
import time
import urllib.parse

from ..diskcache import key_for, namespace_dir, read_json, write_json
from ..grounding import fulltext as ft
from .usage import usage_from_message

_SYSTEM = """Locate and retrieve this reference's full text. You can search the web and
inspect pages, follow their links, and download PDFs with local OCR and archive recovery.
Use inspect_url to test candidates: search snippets alone are not a retrieved paper.
Read failures and adapt: try exact-title, author-publication, teaching-copy, bibliography,
or filename searches. Bibliographies can link the source even when they are not themselves
the source. Follow useful links. Do not invent URLs or judge scientific claims.
Stop when inspect_url confirms a matching document, or when your budget is exhausted."""
_TOOL = {
    'name': 'inspect_url',
    'description': 'Read a discovered page or PDF. Returns links, page text, or download/identity failure. PDFs use local OCR and dead PDF links can use archive recovery.',
    'input_schema': {'type': 'object', 'properties': {'url': {'type': 'string'}},
                     'required': ['url'], 'additionalProperties': False},
}


def _public_url(url):
    """Allow public navigation, including model-proposed URLs; identity is checked later."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ''
        if parts.scheme not in {'http', 'https'} or not host or parts.username or parts.password:
            return False
        if host == 'localhost' or host.endswith(('.local', '.internal', '.localhost')) or '.' not in host:
            return False
        try:
            return ipaddress.ip_address(host).is_global
        except ValueError:
            return True
    except ValueError:
        return False


def _pending_server_tools(messages):
    pending = set()
    for message in messages:
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get('type') == 'server_tool_use':
                pending.add(block['id'])
            elif block.get('type', '').endswith('_tool_result'):
                pending.discard(block.get('tool_use_id'))
    return pending


def _append_fallback_context(messages, text):
    """Keep client results as the only user blocks while a server tool continues."""
    last = messages[-1]
    content = last.get('content')
    if (last['role'] == 'user' and isinstance(content, list) and content
            and all(b.get('type') == 'tool_result' for b in content)):
        payload = content[-1].get('content', '')
        if isinstance(payload, str):
            content[-1]['content'] = payload + '\n\n' + text
        else:
            content[-1]['content'] = [*payload, {'type': 'text', 'text': text}]
        return False
    if _pending_server_tools(messages):
        raise ValueError('Cannot start a new user turn while a server tool is pending')
    messages.append({'role': 'user', 'content': text})
    return True


class RetrievalAgent:
    def __init__(self, searcher, *, max_searches=8, max_inspections=12, max_turns=16,
                 max_cost_usd=1.0):
        self.searcher = searcher
        self.max_searches = max_searches
        self.max_inspections = max_inspections
        self.max_turns = max_turns
        self.max_cost_usd = max_cost_usd

    def retrieve(self, title, authors=None, year=None, *, resume=False):
        from .web_search import web_search_tool

        query = {'title': title, 'authors': authors or [], 'year': year}
        messages = [{'role': 'user', 'content': json.dumps(query)}]
        allowed = set()
        events = []
        searches = inspections = turn_searches = 0
        cost = 0.0
        result = ft.FullTextResult('')
        root = namespace_dir('retrieval-attempts', 'v1')
        key = key_for(json.dumps(query, sort_keys=True))
        prior = read_json(root, key) if resume else None
        if prior and not prior.get('success') and prior.get('messages'):
            messages = prior['messages']
            events = prior['events']
            allowed = set(prior['allowed'])
            searches, inspections = prior['searches'], prior['inspections']
            cost = prior['cost_usd']
            turn_searches = prior.get('turn_searches', 0)
            if messages[-1]['role'] == 'assistant' and not _pending_server_tools(messages):
                turn_searches = 0
                messages.append({'role': 'user', 'content': 'No matching full text has been retrieved. Continue inspecting untried leads within the remaining budget; metadata is not completion.'})
        parallel_used = any("parallel_search" in e for e in events)
        exa_used = any("exa_search" in e for e in events)
        parallel_inspections = inspections if parallel_used else None
        idle_turns = 0
        started = time.monotonic()
        try:
            for _ in range(max(0, self.max_turns - sum("response" in e for e in events))):
                if cost >= self.max_cost_usd or time.monotonic() - started > 300:
                    break
                # Try a second provider while the agent can still inspect its leads.
                engine = ('parallel' if not parallel_used and (searches >= 2 or idle_turns)
                          else 'exa' if parallel_used and not exa_used
                          and (inspections >= parallel_inspections + 2 or idle_turns) else None)
                if (engine and not (messages[-1]['role'] == 'assistant' and _pending_server_tools(messages))
                        and os.environ.get('OPENROUTER_API_KEY')
                        and searches < self.max_searches
                        and inspections < self.max_inspections):
                    from .parallel_search import search
                    if engine == 'parallel':
                        parallel_used = True
                        parallel_inspections = inspections
                    else:
                        exa_used = True
                    fallback_query = ' '.join([title, *(authors or []), str(year or '')]).strip()
                    try:
                        report = search(fallback_query, engine=engine)
                    except Exception as exc:
                        report = {'error': type(exc).__name__, 'cost_usd': 0, 'sources': []}
                    searches += 1
                    cost += report['cost_usd']
                    self.searcher.usage.cost_usd += report['cost_usd']
                    self.searcher.usage.tool_calls += 1
                    events.append({engine + '_search': report})
                    allowed.update(x['url'] for x in report['sources'] if x.get('url'))
                    new_turn = _append_fallback_context(messages, 'Fallback search results. Inspect promising links with inspect_url: ' + json.dumps({k: v for k, v in report.items() if k != 'raw_response'}))
                    if new_turn:
                        turn_searches = 0
                    if cost >= self.max_cost_usd:
                        break
                tools = [_TOOL] if inspections < self.max_inspections else []
                if searches < self.max_searches or _pending_server_tools(messages):
                    # Server limits count searches in the continuing assistant turn.
                    # Tool-result continuations must not subtract those uses twice.
                    tools.append(web_search_tool(self.searcher.model, max(1, turn_searches + self.max_searches - searches)))
                if not tools:
                    break
                response = self.searcher._anthropic_client().messages.create(
                    model=self.searcher.model, system=_SYSTEM, messages=messages,
                    max_tokens=1600, tools=tools,
                )
                usage = usage_from_message(response, self.searcher.model, 'agentic')
                count = int(getattr(getattr(response.usage, 'server_tool_use', None), 'web_search_requests', 0) or 0)
                usage.cost_usd += count * 0.01
                usage.tool_calls = count
                searches += count
                turn_searches += count
                cost += usage.cost_usd
                self.searcher.usage.add(usage)
                blocks = [block.model_dump(exclude_none=True) for block in response.content]
                messages.append({'role': 'assistant', 'content': blocks})
                events.append({'response': blocks, 'stop_reason': response.stop_reason, 'tools': tools, 'usage': dataclasses.asdict(usage)})
                for block in blocks:
                    if block['type'] == 'web_search_tool_result' and isinstance(block.get('content'), list):
                        allowed.update(item['url'] for item in block['content'] if item.get('url'))
                replies = []
                for block in blocks:
                    if block['type'] != 'tool_use':
                        continue
                    url = block.get('input', {}).get('url', '')
                    if block.get('name') != 'inspect_url' or not _public_url(url):
                        report = {'error': 'Only public HTTP(S) URLs without embedded credentials are accepted.'}
                    elif inspections >= self.max_inspections:
                        report = {'error': 'Inspection budget exhausted.'}
                    else:
                        inspections += 1
                        self.searcher.usage.tool_calls += 1
                        report, found = self.inspect(url, title, authors)
                        allowed.update(link['url'] for link in report.get('links', []))
                        if found.text:
                            result = found
                    events.append({'inspect_url': url, 'discovered_url': url in allowed, 'result': report})
                    replies.append({'type': 'tool_result', 'tool_use_id': block['id'], 'content': json.dumps(report)})
                if result.text:
                    break
                if replies:
                    messages.append({'role': 'user', 'content': replies})
                elif response.stop_reason != 'pause_turn' and not _pending_server_tools(messages):
                    idle_turns += 1
                    turn_searches = 0
                    if idle_turns > 2:
                        break
                    messages.append({'role': 'user', 'content':
                        f'No matching full text has been retrieved. Remaining budget: '
                        f'{self.max_searches-searches} searches and '
                        f'{self.max_inspections-inspections} page inspections. '
                        'Continue inspecting untried leads; bibliographic metadata does not complete retrieval.'})
        except Exception as exc:
            events.append({'error': type(exc).__name__, 'message': str(exc)[:4000],
                           'status_code': getattr(exc, 'status_code', None)})
        finally:
            write_json(root, key,
                       {'reference': query, 'model': self.searcher.model, 'events': events,
                        'searches': searches, 'inspections': inspections, 'cost_usd': cost,
                        'success': bool(result.text), 'messages': messages, 'allowed': sorted(allowed),
                        'turn_searches': turn_searches})
        return result if result.text else ft.FullTextResult('', tried=(
            f'Interactive retrieval found no matching text ({searches} searches, {inspections} inspections)',
        ))

    @staticmethod
    def inspect(url, title, authors):
        from ..grounding.download_log import collect

        with collect() as attempts:
            report, found = RetrievalAgent._inspect(url, title, authors)
        report['download_attempts'] = attempts
        return report, found

    @staticmethod
    def _inspect(url, title, authors):
        report = {}
        text = ft.fetch_full_text_from_url(url, title=title, timeout=15, report=report)
        from ..grounding.document_validation import assess_document

        check = assess_document(text, title=title, authors=authors,
                                source=report.get('source', ''), url=url)
        if text and check.status != 'accepted':
            return {'matched_document': False, 'document_validation': dataclasses.asdict(check),
                    'reason': check.reason, 'opening': text[:2000]}, ft.FullTextResult('')
        if text and ft._search_document_matches(text, title, authors):
            if ft.PREVIEW_LABEL not in report.get('source', ''):
                found = ft.FullTextResult(text, 'interactive_search' + ft.source_notes(report.get('source')), report.get('url') or url)
                return {'matched_document': True, 'url': found.url, 'characters': len(text)}, found
        if text:
            return {'matched_document': False, 'reason': 'Wrong document or partial preview', 'opening': text[:2000]}, ft.FullTextResult('')
        data = ft._http_get_bytes(url, 15)
        if not data or data.startswith(b'%PDF-'):
            return {'error': report.get('note', 'Download or extraction failed')}, ft.FullTextResult('')
        page = data[:ft._MAX_PAGE_BYTES].decode('utf-8', errors='replace')
        links = []
        seen = set()
        for match in ft._ANCHOR_RE.finditer(page):
            href = html.unescape(ft._href(match.group(1)))
            target = urllib.parse.urljoin(url, href).split('#')[0]
            if not href or target in seen or not target.startswith(('http://', 'https://')):
                continue
            seen.add(target)
            links.append({'url': target, 'label': ft._plain(match.group(2))[:200]})
        wanted = ft._tokens(title)
        preferred = set(ft._pdf_links_for(page, url, title))
        links.sort(key=lambda link: (link['url'] not in preferred, -len(wanted & ft._tokens(link['label'] + ' ' + link['url']))))
        clean = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1>", " ", page)
        plain = ft._plain(clean)
        return {'url': url, 'download_note': report.get('note'), 'text': plain[:10000],
                'links': links[:100], 'links_omitted': max(0, len(links)-100)}, ft.FullTextResult('')
