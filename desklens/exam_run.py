"""Execute the same independent branches for CLI and browser submissions."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from .config import load_config
from .perception import normalize
from .runtime import InferenceError, Runtime


def run_photo(photo, branch, cloud, output, name=None, runtime=None, expected=None):
    if branch not in ('A', 'B', 'both'):
        raise ValueError('INVALID_BRANCH')
    if branch != 'A' and not cloud:
        raise ValueError('CLOUD_AUTHORIZATION_REQUIRED')
    from .bottle_receipt import reconciliation
    if expected is not None:
        reconciliation({},expected)
    image = normalize(photo)
    runtime = runtime or Runtime(load_config())
    cfg = runtime.config
    directory = Path(output) / uuid4().hex
    directory.mkdir(parents=True)
    path = directory / 'input.jpg'
    image.save(path)
    record = dict(sample=name or Path(photo).stem, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  config=cfg.model_dump(exclude={'runtime': {'api_extra_body'}}), branches={})
    engines=[('A','A_pixels'),('B','B_recount')] if expected is None else [('A','A_bottle'),('B','B_bottle')]
    for key, engine in engines:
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
        if expected is not None:
            record['receipt']=reconciliation(record['branches'],expected)
        tmp = directory / 'record.tmp'
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(directory / 'record.json')
    return directory, record
