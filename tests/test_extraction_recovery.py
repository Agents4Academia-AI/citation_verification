import io
import tarfile

import fitz

from citation_verifier.grounding import fulltext as ft


def test_readable_cover_does_not_hide_scanned_body(monkeypatch):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((40, 40), 'Readable cover and licensing information ' * 20)
    image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 100, 100), False)
    image.clear_with(255)
    doc.new_page().insert_image(fitz.Rect(0, 0, 400, 600), pixmap=image)
    data = doc.tobytes()
    assert ft._looks_scanned(data, 'Cover text ' * 200)
    from citation_verifier.grounding import local_ocr
    monkeypatch.setattr(local_ocr, 'read_scan', lambda data: 'Actual scanned article body')
    assert ft._pdf_text(data)[:2] == ('Actual scanned article body', 'local_ocr')


def test_eprint_pdf_wrapper_extracts_embedded_document(monkeypatch):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode='w:gz') as archive:
        for name, body in [('main.tex', br'\documentclass{article}\includepdf[pages=1-last]{body.pdf}'),
                           ('body.pdf', b'%PDF-test')]:
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    monkeypatch.setattr(ft, '_pdf_text', lambda data: ('Actual paper body', '', ''))
    assert ft._extract_tex_from_eprint(out.getvalue()) == 'Actual paper body'


def test_corrupt_font_encoding_triggers_ocr_without_images(monkeypatch):
    from citation_verifier.grounding import local_ocr
    monkeypatch.setattr(ft, '_pdf_bytes_to_text', lambda data: ('Broken\x01font\x02mapping\x03 ' * 200))
    monkeypatch.setattr(ft, '_looks_scanned', lambda data, text: False)
    monkeypatch.setattr(local_ocr, 'read_scan', lambda data: 'Recovered article body')
    assert ft._pdf_text(b'pdf')[:2] == ('Recovered article body', 'local_ocr')


def test_math_symbols_do_not_automatically_trigger_ocr():
    text = 'Ordinary readable prose with an equation. ' * 100
    assert not ft._damaged_text_layer(text + '\x01' * 5)
    assert not ft._damaged_text_layer(text + '\n\t\f' * 100)
    assert ft._damaged_text_layer(text + '\x01' * 200)


def test_failed_ocr_does_not_return_corrupt_text(monkeypatch):
    from citation_verifier.grounding import local_ocr
    monkeypatch.setattr(ft, '_pdf_bytes_to_text', lambda data: '\x01\x02garbled ' * 100)
    monkeypatch.setattr(ft, '_looks_scanned', lambda data, text: False)
    monkeypatch.setattr(local_ocr, 'read_scan', lambda data: '')
    monkeypatch.setattr(ft, '_SCAN_READER', None)
    text, _, why = ft._pdf_text(b'pdf')
    assert not text
    assert 'damaged text' in why
