"""Paths and provenance shared by the isolated correction experiments."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

CODE = Path(__file__).resolve().parent
CORRECTIONS = CODE.parent
REVISION = CORRECTIONS.parent
ROOT = REVISION.parent.parent
LEGACY_RUNS = REVISION / 'runs'
RUNS = Path(os.environ.get('REVISION_CORRECTED_RUNS', CORRECTIONS / 'runs'))
HF_SNAPSHOT = 'de8488bca37bb1d4fb190f612c516126d739ce3b'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def code_provenance():
    return dict(code_sha256={p.name: sha256(p) for p in CODE.glob('*.py')},
                git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)
