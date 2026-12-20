"""Optional bounded local OCR. Tesseract on any OS, Apple Vision on macOS.

No model, title, or citation claim is supplied to OCR. Keep the PDF for equations.
If a local reader is unavailable or fails, the existing model reader can take over.
"""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

_LOCK = threading.Lock()
_VISION = r'''
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
int main(int argc,const char **argv) {
 @autoreleasepool {
  if(argc != 2) return 2;
  NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
  VNRecognizeTextRequest *request=[[VNRecognizeTextRequest alloc] init];
  request.recognitionLevel=VNRequestTextRecognitionLevelAccurate;
  VNImageRequestHandler *handler=[[VNImageRequestHandler alloc] initWithURL:url options:@{}];
  NSError *error=nil;
  if(![handler performRequests:@[request] error:&error]) return 1;
  for(VNRecognizedTextObservation *obs in request.results)
   printf("%s\n",[[obs topCandidates:1].firstObject.string UTF8String]);
 }
 return 0;
}
'''


def _vision_binary() -> str:
    if platform.system() != 'Darwin' or not shutil.which('clang'):
        return ''
    from ..diskcache import namespace_dir

    root = namespace_dir('ocr-program', 'v1')
    if root is None:
        return ''
    binary = root / hashlib.sha256(_VISION.encode()).hexdigest()
    with _LOCK:
        if not binary.exists():
            result = subprocess.run(['clang', '-x', 'objective-c', '-', '-framework',
                                     'Foundation', '-framework', 'Vision', '-o', str(binary)],
                                    input=_VISION, text=True, capture_output=True, timeout=30)
            if result.returncode:
                return ''
    return str(binary)


def read_scan(data: bytes, *, max_pages: int = 32, pages: list[int] | None = None) -> str:
    if os.environ.get('CITATION_VERIFIER_LOCAL_OCR', '1') == '0':
        return ''
    try:
        import fitz

        tesseract = shutil.which('tesseract')
        vision = '' if tesseract else _vision_binary()
        if not tesseract and not vision:
            return ''
        doc = fitz.open(stream=data, filetype='pdf')
        selected = (list(range(min(len(doc), max_pages))) if pages is None
                    else list(dict.fromkeys(p for p in pages if 0 <= p < len(doc)))[:max_pages])
        output = []
        with tempfile.TemporaryDirectory(prefix='refwarden-ocr-') as tmp:
            for number in selected:
                path = Path(tmp) / 'page.png'
                doc[number].get_pixmap(dpi=180).save(path)
                command = ([tesseract, str(path), 'stdout'] if tesseract else [vision, str(path)])
                done = subprocess.run(command, capture_output=True, text=True, timeout=15)
                if done.returncode:
                    return ''
                if done.stdout.strip():  # a blank page reads as nothing; it is no failure
                    output.append(f'[page {number + 1}]\n{done.stdout.strip()}')
        if not output:
            return ''
        if pages is not None:
            output.append(f'[Selected PDF pages only; {len(selected)} of {len(doc)} pages read]')
        elif len(doc) > max_pages:
            output.append(f'[pages {max_pages + 1}–{len(doc)} were not read]')
        return '\n\n'.join(output)
    except Exception:
        return ''
