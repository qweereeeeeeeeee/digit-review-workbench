"""Fetch missing upstream weights and verify every file against the tested model digest."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

PROJECT = Path(__file__).resolve().parents[1]
RELEASE = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/'


def verify(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected != actual:
        raise ValueError(f'SHA256 mismatch: {path.name}. Expected {expected}, got {actual}')


def main():
    models = PROJECT / 'models'
    models.mkdir(exist_ok=True)
    hashes = json.loads((PROJECT / 'config/model-sha256.json').read_text())
    for name, expected in hashes.items():
        path = models / name
        if path.is_file():
            verify(path, expected)
        else:
            with NamedTemporaryFile(dir=models, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                urlretrieve(RELEASE + name, temporary)
                verify(temporary, expected)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        print(f'{name}  {expected}')


if __name__ == '__main__':
    main()
