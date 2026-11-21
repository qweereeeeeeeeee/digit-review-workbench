"""V2 entrypoint. The original app remains available for baseline demos."""
import logging
import tempfile
import os
from pathlib import Path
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
    log.warning('request_invalid',extra={'error_code':'INVALID_INPUT'})
    return JSONResponse({'error':{'code':'INVALID_INPUT','message':str(error)}},status_code=400)

@app.exception_handler(RequestValidationError)
async def bad_schema(request,error):
    return JSONResponse({'error':{'code':'INVALID_SCHEMA','message':'Request schema validation failed'}},status_code=422)

@app.exception_handler(FileNotFoundError)
async def missing(request,error):
    return JSONResponse({'error':{'code':'NOT_FOUND','message':'Record not found'}},status_code=404)

@app.exception_handler(Exception)
async def unexpected(request,error):
    log.exception('request_failed',exc_info=error)
    return JSONResponse({'error':{'code':'INTERNAL_ERROR','message':'Check server logs'}},status_code=500)

@app.get('/api/health')
def health():
    return {'status':'ok','version':2}

@app.post('/api/scans')
async def scan(file:UploadFile=File(...),station:str=Form('desk'),allow_cloud:bool=Form(False)):
    content=await file.read(10*1024*1024+1)
    await file.close()
    if len(content)>10*1024*1024:
        raise ValueError('IMAGE_SIZE_LIMIT')
    # Closed before worker reads it: portable to Windows.
    with tempfile.NamedTemporaryFile(delete=False,suffix='.image') as handle:
        handle.write(content)
        path=Path(handle.name)
    try:
        result=await run_in_threadpool(service.scan,path,station,None,allow_cloud)
        return JSONResponse(result,status_code=503 if result['status']=='failed' else 201)
    finally:
        path.unlink(missing_ok=True)

@app.get('/api/scans/{key}')
def record(key:str):
    return service.get(key)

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
