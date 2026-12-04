"""Build a non-video handoff from committed source, verified weights, and measured results."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED



ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def build(target):
    if git('status', '--porcelain').strip():
        raise RuntimeError('Commit the working tree before building the handoff.')
    commit = git('rev-parse', 'HEAD').decode().strip()
    hashes = json.loads((ROOT/'config/model-sha256.json').read_text())
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        dest = Path(temp)/'delivery.zip'
        with ZipFile(dest,'w',ZIP_DEFLATED) as z:
            with ZipFile(io.BytesIO(git('archive','--format=zip',commit))) as source:
                for info in source.infolist():
                    name = info.filename
                    if info.is_dir() or name == 'scripts/film_demo.py':
                        continue
                    if name.startswith('docs/') and name[5:7] in {'00','06','07','08','09','10','11','13'}:
                        continue
                    z.writestr('DeskLens/'+name, source.read(info))
            for name,expected in hashes.items():
                data=(ROOT/'models'/name).read_bytes()
                if hashlib.sha256(data).hexdigest()!=expected:
                    raise ValueError(f'Model hash mismatch: {name}')
                z.writestr('DeskLens/models/'+name,data)
        dest.replace(target)
    print(target,hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    build(parser.parse_args().output)
