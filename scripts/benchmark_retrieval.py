"""One retrieval pass from a fixed manifest and empty, per-reference caches.

Run with the installed package: python scripts/benchmark_retrieval.py
  --manifest tests/fixtures/retrieval_cohort.json --out /path/outside/repo
Credentials are read from the environment. No judge or paper revision is run.
"""
import argparse
import concurrent.futures
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def save(path, value):
    path.write_text(json.dumps(value, indent=2))


def worker(args):
    from citation_verifier.grounding.fulltext import full_text_with_trail
    from citation_verifier.grounding.document_validation import assess_document
    from citation_verifier.backends.web_search import FullTextSearcher

    entry = next(x for x in json.loads(args.manifest.read_text()) if x['reference_id'] == args.worker)
    folder = args.out / args.worker
    os.environ['CITATION_VERIFIER_CACHE'] = str(folder / 'cache')
    metadata = entry['metadata']
    finder = None if args.no_model_search else FullTextSearcher({'model_bulk': 'claude-haiku-4-5-20251001'}, max_papers=1)
    start = time.monotonic()
    result = full_text_with_trail(SimpleNamespace(**metadata), search=finder)
    check = assess_document(result.text, title=metadata['title'], authors=metadata.get('authors'),
                            year=metadata.get('year'), doi=metadata.get('doi') or '', source=result.source, url=result.url)
    save(folder / 'result.json', {'retrieval': dataclasses.asdict(result),
        'validation': dataclasses.asdict(check), 'seconds': time.monotonic() - start,
        'usage': dataclasses.asdict(finder.drain_usage()) if finder else {'cost_usd': 0}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--no-model-search', action='store_true')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.manifest = args.manifest.resolve(); args.out = args.out.resolve()
    if args.worker:
        worker(args); return
    if args.out.exists():
        parser.error('Output directory already exists; use an empty run directory')
    entries = json.loads(args.manifest.read_text())
    args.out.mkdir(parents=True)
    save(args.out / 'manifest.json', entries)
    save(args.out / 'protocol.json', {'no_model_search': args.no_model_search, 'concurrency': 2,
        'worker_timeout_seconds': 900, 'manual_hints': False, 'cache': 'empty per reference',
        'scope': 'retrieval only; nonempty text is not proof of complete extraction or claim support'})
    def run(entry):
        key = entry['reference_id']; folder = args.out / key; folder.mkdir()
        command = [sys.executable, __file__, '--manifest', str(args.manifest), '--out', str(args.out), '--worker', key]
        if args.no_model_search: command.append('--no-model-search')
        with (folder / 'process.log').open('w') as log:
            try:
                done = subprocess.run(command, stdout=log, stderr=log, timeout=900)
                if done.returncode: save(folder / 'failure.json', {'exit_code': done.returncode})
            except subprocess.TimeoutExpired:
                save(folder / 'failure.json', {'error': 'worker_timeout'})
        print(key, 'finished', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, entries))


if __name__ == '__main__':
    main()
