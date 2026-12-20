from types import SimpleNamespace

from citation_verifier.grounding import fulltext as ft
from citation_verifier.grounding.document_validation import assess_document

TITLE = 'Transforming Classifier Scores into Accurate Multiclass Probability Estimates'
AUTHORS = ['Bianca Zadrozny', 'Charles Elkan']
BODY = ('We estimate class probabilities from calibrated classifier scores and compare the resulting predictions on held-out observations. ' * 40)
PAPER = TITLE + '\nBianca Zadrozny and Charles Elkan\nAbstract\nWe study calibration.\n1 Introduction\n' + BODY


def test_slides_with_correct_title_and_authors_are_rejected():
    text = TITLE + '\nBianca Zadrozny & Charles Elkan\nPresenter: Myle Ott\n' + BODY
    assert assess_document(text, title=TITLE, authors=AUTHORS).status == 'rejected'
    assert assess_document(PAPER, title=TITLE, authors=AUTHORS).status == 'accepted'


def test_cover_wrapper_review_and_abstract_are_not_full_text():
    for text in ['Your use of the JSTOR archive indicates your acceptance.\n' + TITLE,
                 r'\documentclass{article}\includepdf{article.pdf}',
                 'Book review\n' + TITLE + BODY]:
        assert assess_document(text).status == 'rejected'
    assert assess_document(TITLE + '\nBianca Zadrozny Charles Elkan\nAbstract\nA short abstract.', title=TITLE, authors=AUTHORS).status == 'unverified'


def test_missing_identity_is_unverified_not_accepted():
    assert assess_document(PAPER, title='Unrelated Work Entirely', authors=AUTHORS).status == 'unverified'
    assert assess_document(PAPER, title=TITLE, authors=['Other Author']).status == 'unverified'


def test_version_and_truncation_are_reported():
    check = assess_document(PAPER + '\n2012\n' + BODY * 50, title=TITLE, authors=AUTHORS, year=2013)
    assert check.status == 'accepted'
    assert any('capped' in note for note in check.limitations)


def test_cascade_continues_after_substitute_document(monkeypatch):
    monkeypatch.setattr(ft, 'fetch_full_text_from_url', lambda *a, **kw: TITLE+'\nBianca Zadrozny Charles Elkan\nPresenter: Someone\n'+BODY)
    monkeypatch.setattr(ft, 'fetch_full_text_via_search_with_source', lambda *a, **kw: ft.FullTextResult(PAPER, 'web_search', 'https://example.org/article.pdf'))
    got = ft._retrieve_full_text(SimpleNamespace(title=TITLE, authors=AUTHORS, year=2002, url='https://example.org/slides.pdf'))
    assert got.text == PAPER
    assert got.url.endswith('/article.pdf')


def test_table_of_contents_references_does_not_reject_paper():
    text = TITLE + '\nContents\nReferences\nBianca Zadrozny Charles Elkan\n1 Introduction\n' + BODY
    assert assess_document(text, title=TITLE, authors=AUTHORS).status == 'accepted'


def test_course_reading_list_and_paper_summary_are_rejected():
    lecture = 'Empirical Risk Minimization\nCS6780 – Advanced Machine Learning\nReading:\n' + PAPER
    summary = TITLE + '\nPaper Authors: Bianca Zadrozny and Charles Elkan\nOverview\n' + BODY
    assert assess_document(lecture, title=TITLE, authors=AUTHORS).status == 'rejected'
    assert assess_document(summary, title=TITLE, authors=AUTHORS).status == 'rejected'


def test_bullet_heavy_ambiguous_document_is_not_accepted():
    text = TITLE + '\nBianca Zadrozny Charles Elkan\n' + ('• We discuss the paper and summarize its methods.\n' * 50)
    assert assess_document(text, title=TITLE, authors=AUTHORS).status == 'unverified'


def test_a_work_that_is_itself_lecture_notes_is_not_rejected_as_teaching_material():
    title = 'Lecture notes on online convex optimization'
    text = title + '\nLecture notes\nAda Roe\n1 Introduction\n' + BODY
    assert assess_document(text, title=title).status != 'rejected'
    assert assess_document(text, title=TITLE).status == 'rejected'


def test_a_document_fetched_by_its_identifier_needs_no_identity_proof(monkeypatch):
    # the record's own link: a short document without the title is still the work ...
    monkeypatch.setattr(ft, 'fetch_full_text_from_url', lambda *a, **kw: 'A short note body without its title.')
    got = ft._retrieve_full_text(SimpleNamespace(title=TITLE, authors=AUTHORS, year=2002, url='https://example.org/own.pdf'))
    assert got.text == 'A short note body without its title.'
    # ... but a document found by searching must show the title and the authors
    monkeypatch.setattr(ft, 'fetch_full_text_from_url', lambda *a, **kw: '')
    monkeypatch.setattr(ft, 'fetch_full_text_via_search_with_source',
                        lambda *a, **kw: ft.FullTextResult('A short note body without its title.', 'web_search', 'https://x/y.pdf'))
    got = ft._retrieve_full_text(SimpleNamespace(title=TITLE, authors=AUTHORS, year=2002, url='https://example.org/own.pdf'))
    assert not got.text


def test_a_preview_is_labelled_not_rejected():
    assert assess_document(PAPER, title=TITLE, authors=AUTHORS, source='linked_pdf' + ft.PREVIEW_LABEL).status == 'accepted'
