from citation_verifier.grounding import fulltext_cache
from citation_verifier.grounding.targeted_pdf import evidence_for_claim, select_pages


def test_explicit_page_uses_printed_number_not_pdf_offset():
    pages, reason = select_pages(['cover', 'contents', 'softmax\n17', 'other\n18'], 'See p. 17')
    assert pages == [2]
    assert 'printed' in reason


def test_unmapped_locator_does_not_silently_search_other_pages():
    assert select_pages(['softmax\n1'], 'softmax on p. 99')[0] == []


def test_chapter_locator_precedes_keyword_search():
    texts = ['CHAPTER 1. INTRODUCTION\nsoftmax', 'CHAPTER 6. NETWORKS\nbody', 'CHAPTER 6. NETWORKS\nmore']
    assert select_pages(texts, 'softmax (Chapter 6)')[0] == [1, 2]


def test_targeted_search_reads_beyond_opening_with_neighbors():
    texts = ['generic introduction'] * 100
    texts[70] = 'Softmax converts logits to a normalized probability distribution.'
    pages, _ = select_pages(texts, 'softmax probability', max_pages=3)
    assert pages == [69, 70, 71]


def test_section_heading_beats_scattered_keyword_hits():
    texts = ['softmax temperature probability logits identity'] * 80
    texts[60] = '6.2.2.3\nSoftmax Units\nDefinition of the normalized exponential.'
    pages, _ = select_pages(texts, 'softmax temperature probability identity', max_pages=5)
    assert pages == [59, 60, 61, 62, 63]


def test_contents_are_navigation_not_evidence():
    texts = ['Contents\n1.2\nSoftmax Temperature Probability'] + ['ordinary material'] * 69
    texts[60] = '6.2.2.3\nSoftmax Units\nDefinition of the normalized exponential.'
    pages, _ = select_pages(texts, 'softmax temperature probability', max_pages=5)
    assert 0 not in pages
    assert 60 in pages


def test_saved_long_pdf_is_indexed_and_selected_pages_are_cached(monkeypatch, tmp_path):
    import fitz
    monkeypatch.setenv('CITATION_VERIFIER_CACHE', str(tmp_path))
    with fitz.open() as doc:
        for i in range(80):
            page = doc.new_page()
            text = 'softmax probabilities and normalization ' if i == 70 else 'ordinary generic material '
            page.insert_text((50, 50), text * 8)
        data = doc.tobytes()
    url = 'https://example.org/book.pdf'
    fulltext_cache.write_document(url, data)
    result = evidence_for_claim(url, 'softmax probabilities', max_pages=3)
    assert result['pages'] == [70, 71, 72]
    assert 'softmax' in result['text']
    assert result['partial']
    assert evidence_for_claim(url, 'softmax probabilities', max_pages=3) == result


def test_fulltext_stage_supplies_targeted_pages_to_judge(monkeypatch):
    from citation_verifier.grounding import fulltext, targeted_pdf
    from citation_verifier.schema import CitationRecord, CitedAs, Claim, Resolved, SupportsClaim
    from citation_verifier.stages.relevance import RelevanceVerdict, _escalate_to_full_text
    record = CitationRecord(paper_id='p', claim_id='c', cite_key='book',
        claim=Claim(claim_id='c', text='softmax'), cited_as=CitedAs(raw='book'),
        resolved=Resolved(source='s2', title='Book', url='https://example.org/book.pdf'))
    monkeypatch.setattr(fulltext, 'full_text_with_trail', lambda *a, **k: fulltext.FullTextResult('opening', 'pdf', record.resolved.url))
    monkeypatch.setattr(targeted_pdf, 'evidence_for_claim', lambda *a, **k: {'text':'softmax normalizes the probabilities', 'pages':[195], 'reason':'page search'})
    requests = []
    def judge(items):
        requests.extend(items)
        return [RelevanceVerdict(SupportsClaim.SUPPORTS, evidence_quote='softmax normalizes the probabilities')]
    _escalate_to_full_text([record], [RelevanceVerdict()], judge)
    assert 'softmax normalizes the probabilities' in requests[0]['abstract']
    # the pages selected from a long book count as its full text for this claim
    assert 'selected for this claim' in requests[0]['abstract']
    assert requests[0]['full_text'] is True
    assert '195' in record.evidence[0].source
