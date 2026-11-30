"""Serve private comparison reports and region inference on one local origin."""
import os
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from .exam_page import homepage
from .api import app

report_root = Path(os.getenv('DESKLENS_REPORT_ROOT', 'data/recognition-upgrade'))
report_root.mkdir(parents=True, exist_ok=True)
@app.get('/archive/inventory',response_class=HTMLResponse)
def exam_home():
    return homepage(report_root)

app.mount('/reports', StaticFiles(directory=report_root, html=True), name='private-reports')

from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import UUID

from fastapi import File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from PIL import UnidentifiedImageError, Image

from .config import load_config
from .exam_page import single_result
from .exam_run import run_photo
from .runtime import Runtime

upload_runtime = Runtime(load_config(os.getenv('DESKLENS_CONFIG','config/default.yaml')))


@app.post('/api/exam/uploads')
async def submit_photo(file: UploadFile = File(...), branch: Literal['A','B','both'] = Form('A'),
                       cloud: bool = Form(False), expected: int = Form(None,ge=0,le=100)):
    if branch != 'A' and not cloud:
        raise ValueError('CLOUD_AUTHORIZATION_REQUIRED')
    name = Path((file.filename or '新照片').replace('\\','/')).stem[:120]
    with NamedTemporaryFile(delete=False) as tmp:
        source = Path(tmp.name)
    try:
        total = 0
        with source.open('wb') as handle:
            while chunk := await file.read(256 * 1024):
                total += len(chunk)
                if total > 10 * 1024 * 1024:
                    raise ValueError('IMAGE_SIZE_LIMIT')
                handle.write(chunk)
        try:
            directory, record = await run_in_threadpool(run_photo,source,branch,cloud,
                                         report_root/'uploads',name,upload_runtime,expected)
        except (UnidentifiedImageError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning):
            raise ValueError('IMAGE_DECODE_FAILED')
        return JSONResponse({'url':'/inventory/'+directory.name,
                             'branches':{k:v['status'] for k,v in record['branches'].items()}})
    finally:
        source.unlink(missing_ok=True)
        await file.close()


@app.get('/inventory/{key}',response_class=HTMLResponse)
def uploaded_result(key: UUID):
    path=report_root/'uploads'/key.hex/'record.json'
    if not path.is_file():
        raise HTTPException(404,'RUN_NOT_FOUND')
    return single_result(path)


@app.post('/inventory/{key}/confirmation')
def confirm_receipt(key: UUID, actual: int = Form(...,ge=0,le=100)):
    """Seal the first physical recount and preserve both model observations."""
    from datetime import datetime, timezone
    import json
    from fastapi.responses import RedirectResponse
    folder=report_root/'uploads'/key.hex
    path=folder/'record.json'
    if not path.exists():
        raise HTTPException(404,'RUN_NOT_FOUND')
    receipt=json.loads(path.read_text()).get('receipt')
    if receipt is None:
        raise HTTPException(409,'NOT_A_RECEIPT')
    confirmation=dict(actual=actual,delta=actual-receipt['expected'],at=datetime.now(timezone.utc).isoformat())
    with NamedTemporaryFile(dir=folder,delete=False,mode='w',encoding='utf-8') as tmp:
        json.dump(confirmation,tmp)
    target=folder/'confirmation.json'
    try:
        os.link(tmp.name,target)
    except FileExistsError:
        if json.loads(target.read_text())['actual']!=actual:
            raise HTTPException(409,'RECOUNT_ALREADY_CONFIRMED')
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return RedirectResponse('/inventory/'+key.hex,status_code=303)


from .lost_found_web import router_for
app.include_router(router_for(report_root,upload_runtime))
