"""Execute the same independent branches for CLI and browser submissions."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from .config import load_config
from .perception import normalize
from .runtime import InferenceError, Runtime


def run_photo(photo, branch, cloud, output, name=None, runtime=None):
    if branch not in ('A', 'B', 'both'):
        raise ValueError('INVALID_BRANCH')
    if branch != 'A' and not cloud:
        raise ValueError('CLOUD_AUTHORIZATION_REQUIRED')
    image = normalize(photo)
    runtime = runtime or Runtime(load_config())
    cfg = runtime.config
    directory = Path(output) / uuid4().hex
    directory.mkdir(parents=True)
    path = directory / 'input.jpg'
    image.save(path)
    record = dict(sample=name or Path(photo).stem, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  config=cfg.model_dump(exclude={'runtime': {'api_extra_body'}}), branches={})
    for key, engine in [('A', 'A_pixels'), ('B', 'B_recount')]:
        if branch not in ('both', key):
            continue
        folder = directory / key
        folder.mkdir()
        timeout = cfg.multiview.budget_seconds + 30 if key == 'B' else cfg.runtime.timeout_seconds
        try:
            result = runtime.run(engine, str(path), str(folder), timeout_seconds=timeout)
            record['branches'][key] = dict(status='succeeded', **result)
        except InferenceError as error:
            record['branches'][key] = dict(status='failed', error=error.code)
        tmp = directory / 'record.tmp'
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(directory / 'record.json')
    return directory, record
