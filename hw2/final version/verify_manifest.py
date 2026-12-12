#!/usr/bin/env python3
"""Check every file listed in a run's manifest.json against its sha256.

Usage: python3 verify_manifest.py <run_folder>   (folder containing manifest.json)

manifest.json was written inside the Kaggle run, at the end of the notebook.
Three entries are expected not to match and are reported separately:
  run_log.txt, metrics/section_times.json  -> appended to by the final cell after hashing
  __notebook__.ipynb                        -> Kaggle's own copy, not part of the downloadable output
"""
import hashlib, json, sys
from pathlib import Path

EXPECTED = {'run_log.txt', 'metrics/section_times.json', '__notebook__.ipynb'}

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

root = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
man = json.load(open(root / 'manifest.json'))
rows = man['files'] if isinstance(man, dict) and 'files' in man else man
# Optional EXCLUDED.txt: files deliberately left out of this copy (kept only in the Kaggle dataset).
excl_file = root / 'EXCLUDED.txt'
excluded = set(l.strip() for l in open(excl_file) if l.strip() and not l.startswith('#')) if excl_file.exists() else set()
ok, bad, expected, dataset_only = 0, [], [], []
for r in rows:
    p = root / r['path']
    status = 'ok' if p.exists() and sha256(p) == r['sha256'] else ('missing' if not p.exists() else 'DIFF')
    if status == 'ok':
        ok += 1
    elif r['path'] in excluded and status == 'missing':
        dataset_only.append(r['path'])
    elif r['path'] in EXPECTED:
        expected.append((r['path'], status))
    else:
        bad.append((r['path'], status))
print(f'{root}: {ok}/{len(rows)} manifest files present and matching sha256')
for p in dataset_only:
    print(f'  not in this folder (kept in the Kaggle dataset, see EXCLUDED.txt): {p}')
for p, s in expected:
    print(f'  expected mismatch ({s}): {p}')
for p, s in bad:
    print(f'  UNEXPECTED {s}: {p}')
sys.exit(1 if bad else 0)
