"""Build a non-video handoff from committed source, verified weights, and full Git ancestry."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from desklens.lost_found_report import render

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def build(target):
    if git('status', '--porcelain').strip():
        raise RuntimeError('Commit the working tree before building the handoff.')
    commit = git('rev-parse', 'HEAD').decode().strip()
    branch = git('branch', '--show-current').decode().strip()
    if branch != 'main':
        raise RuntimeError('Build the delivery bundle on main.')
    hashes = json.loads((ROOT/'config/model-sha256.json').read_text())
    benchmark = json.loads((ROOT/'results/lost-found-audit.json').read_text())
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        bundle = Path(temp)/'history.bundle'
        git('bundle', 'create', str(bundle), branch)
        dest = Path(temp)/'delivery.zip'
        manifest = {}
        with ZipFile(dest,'w',ZIP_DEFLATED) as z:
            def add(name, data):
                z.writestr(name,data)
                manifest[name]=hashlib.sha256(data).hexdigest()

            with ZipFile(io.BytesIO(git('archive','--format=zip',commit))) as source:
                for info in source.infolist():
                    if not info.is_dir():
                        add('source/'+info.filename,source.read(info))
            for name,expected in hashes.items():
                data=(ROOT/'models'/name).read_bytes()
                if hashlib.sha256(data).hexdigest()!=expected:
                    raise ValueError(f'Model hash mismatch: {name}')
                add('source/models/'+name,data)
            add('history.bundle',bundle.read_bytes())
            add('双方案实测.html',render(benchmark).encode())
            add('从这里开始.txt',('拾物台 · 校园失物招领照片检索\n\n互动识别入口：http://127.0.0.1:8769/ 。启动下方服务后，上传照片并点击“提交并识别”。\n'
                '阅读 source/README.md 安装环境。进入 source 目录运行 python -m scripts.serve_reports --port 8769 。\n'
                '技术方案、实现、项目总结、演示步骤、验证记录在 source/docs/01 至 05。\n'
                '运行 git clone -b main history.bundle restored 可恢复完整提交历史。\n'
                f'源码提交 {commit}\n').encode())
            z.writestr('SHA256SUMS.txt',''.join(f'{digest}  {p}\n' for p,digest in sorted(manifest.items())))
        dest.replace(target)
    print(target,hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    build(parser.parse_args().output)
