"""V2 entrypoint. The original app remains available for baseline demos."""
import logging
import tempfile
import os
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from .config import load_config
from .service import Service

app=FastAPI(title='DeskLens asset verification',version='2.0')
service=Service(load_config(os.getenv('DESKLENS_CONFIG','config/default.yaml')))
log=logging.getLogger(__name__)

@app.exception_handler(ValueError)
async def bad_input(request,error):
    detail = str(error)
    known = {'IMAGE_SIZE_LIMIT','IMAGE_FORMAT_OR_PIXELS','IMAGE_DECODE_FAILED',
             'CAPTURE_TIME_REQUIRES_TIMEZONE','QUESTION_INVALID','REGION_INVALID',
             'REGION_TOO_SMALL','IMAGE_HASH_MISMATCH','CLOUD_AUTHORIZATION_REQUIRED'}
    reason = detail if detail in known else 'VALIDATION_FAILED'
    log.warning('request_invalid',extra={'error_code':reason})
    return JSONResponse({'error':{'code':'INVALID_INPUT','reason':reason,
                                 'message':detail if detail in known else 'Input constraints violated'}},
                        status_code=413 if reason=='IMAGE_SIZE_LIMIT' else 400)

@app.exception_handler(RequestValidationError)
async def bad_schema(request,error):
    return JSONResponse({'error':{'code':'INVALID_SCHEMA','message':'Request schema validation failed'}},status_code=422)

@app.exception_handler(FileNotFoundError)
async def missing(request,error):
    return JSONResponse({'error':{'code':'NOT_FOUND','message':'Record not found'}},status_code=404)

@app.exception_handler(Exception)
async def unexpected(request,error):
    log.error('request_failed (%s)', type(error).__name__)
    return JSONResponse({'error':{'code':'INTERNAL_ERROR','message':'Check server logs'}},status_code=500)

@app.get('/api/health')
def health():
    return {'status':'ok','version':2}

@app.post('/api/scans')
async def scan(file:UploadFile=File(...),station:str=Form('desk'),allow_cloud:bool=Form(False),captured_at:Optional[str]=Form(None),enhanced:bool=Form(False)):
    if enhanced and not allow_cloud:
        return JSONResponse({'error':{'code':'CLOUD_AUTHORIZATION_REQUIRED',
                                     'message':'Enhanced views require allow_cloud=true'}}, status_code=400)
    content=await file.read(10*1024*1024+1)
    await file.close()
    if len(content)>10*1024*1024:
        raise ValueError('IMAGE_SIZE_LIMIT')
    # Closed before worker reads it: portable to Windows.
    with tempfile.NamedTemporaryFile(delete=False,suffix='.image') as handle:
        handle.write(content)
        path=Path(handle.name)
    try:
        active_service = service
        if enhanced:
            config = service.config.model_copy(deep=True)
            config.multiview.enabled = True
            config.runtime.timeout_seconds = max(config.runtime.timeout_seconds, config.multiview.budget_seconds+30)
            active_service = Service(config, service.root)
        result=await run_in_threadpool(active_service.scan,path,station,captured_at,allow_cloud)
        return JSONResponse(result,status_code=503 if result['status']=='failed' else 201)
    finally:
        path.unlink(missing_ok=True)

@app.get('/api/scans/{key}')
def record(key:str):
    return service.get(key)


@app.post('/api/regions')
async def region(file: UploadFile = File(...), selection: str = Form(...)):
    from .regions import RegionRequest, recognize_region
    from pydantic import ValidationError
    try:
        body = RegionRequest.model_validate_json(selection)
    except ValidationError:
        await file.close()
        return JSONResponse({'error':{'code':'INVALID_REGION','message':'框坐标或推理参数无效'}},status_code=422)
    if body.backend == 'cloud' and not body.allow_cloud:
        await file.close()
        raise ValueError('CLOUD_AUTHORIZATION_REQUIRED')
    content = await file.read(10*1024*1024+1)
    await file.close()
    if len(content)>10*1024*1024:
        raise ValueError('IMAGE_SIZE_LIMIT')
    with tempfile.NamedTemporaryFile(delete=False,suffix='.image') as handle:
        handle.write(content)
        path=Path(handle.name)
    try:
        result = await run_in_threadpool(recognize_region,path,body,service.runtime,service.root/'regions')
        return JSONResponse(result,status_code=503 if result['status']=='failed' else 200)
    finally:
        path.unlink(missing_ok=True)

@app.get('/api/scans/{key}/report')
def report(key:str):
    return JSONResponse(service.get(key),headers={'Content-Disposition':f'attachment; filename="{key}.json"'})

@app.get('/api/audit')
def asset_audit(before:str,after:str):
    return service.audit(before,after)

@app.post('/api/scans/{key}/chat')
def chat(key:str,body:dict):
    from app.chat import answer
    from collections import Counter
    record=service.get(key)
    question=body.get('question','')
    if not isinstance(question,str) or not 1<=len(question)<=1000:
        raise ValueError('QUESTION_INVALID')
    items=record.get('A',record.get('B',{})).get('instances',[])
    return answer({'mode':'real','counts':dict(Counter(i['label'] for i in items)),'items':items},question,[])


class AuditRequest(BaseModel):
    before: str
    after: str
    confirmed_added: list[str] = Field(default_factory=list)
    confirmed_removed: list[str] = Field(default_factory=list)


@app.post('/api/audit')
def reviewed_audit(body: AuditRequest):
    return service.audit(body.before,body.after,body.confirmed_added,body.confirmed_removed)


@app.get('/api/audits/{key}')
def read_audit(key: str):
    return service.get_audit(key)


@app.get('/api/audits/{key}/graph')
def graph(key: str, edge_type: Optional[str] = None):
    result = service.get_audit(key)['graph']
    if edge_type is not None:
        result['edges'] = [edge for edge in result['edges'] if edge['type'] == edge_type]
    return result
