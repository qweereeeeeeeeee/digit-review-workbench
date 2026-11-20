import io
import logging
import os
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from app.store import Store, compare
from app.vision import Vision
from app.chat import answer, inspect_image

load_dotenv()
BASE = Path(__file__).resolve().parents[1]
Image.MAX_IMAGE_PIXELS = 16_000_000
store = Store(os.getenv('DATA_DIR', str(BASE / 'data')))
vision = Vision()
app = FastAPI(title='DeskLens', version='1.0.0')
log = logging.getLogger(__name__)

class Message(BaseModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=2000)

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Message] = Field(default_factory=list, max_length=10)

def record_or_404(key):
    record = store.get(key)
    if record is None:
        raise HTTPException(404, '记录不存在')
    return record

@app.get('/')
def index():
    return FileResponse(BASE / 'static/index.html')

@app.get('/api/health')
def health():
    return {'status': 'ok', 'vision_mode': vision.mode, 'llm_configured': bool(os.getenv('OPENAI_API_KEY') and os.getenv('OPENAI_MODEL'))}

@app.get('/api/scans')
def scans():
    return store.recent()

@app.post('/api/scans', status_code=201)
async def scan(file: UploadFile = File(...), segment: bool = Form(False), confidence: float = Form(.35, ge=.05, le=.95)):
    raw = await file.read(10 * 1024 * 1024 + 1)
    await file.close()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, '图片不能超过 10MB')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in ('JPEG', 'PNG', 'WEBP'):
                    raise ValueError('unsupported format')
                if source.width * source.height > 16_000_000:
                    raise ValueError('too many pixels')
                image = ImageOps.exif_transpose(source).convert('RGB')
                image.thumbnail((1600, 1600))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(400, '需要有效 JPEG/PNG/WebP 图片，最多 1600 万像素')
    key = uuid4().hex
    output = store.root / (key + '.jpg')
    try:
        image.save(store.root / (key + '-input.jpg'))
        with Image.open(store.root / (key + '-input.jpg')) as normalized:
            image = normalized.convert('RGB')
        items, segmentation = await run_in_threadpool(vision.run, image, segment, confidence, output)
        record = {'id': key, 'created_at': datetime.now(timezone.utc).isoformat(), 'mode': vision.mode,
                  'items': items, 'counts': dict(Counter(i['label'] for i in items)),
                  'segmentation': segmentation, 'confidence_threshold': confidence,
                  'image_size': list(image.size), 'image_url': f'/api/scans/{key}/image'}
        store.save(record)
        return record
    except Exception:
        output.unlink(missing_ok=True)
        (store.root / (key + "-input.jpg")).unlink(missing_ok=True)
        log.exception('Inference failed')
        raise HTTPException(503, '推理失败，请检查终端日志、模型路径及 AI 依赖；不会自动切换为测试数据')

@app.get('/api/compare')
def comparison(before: str, after: str):
    a, b = record_or_404(before), record_or_404(after)
    if a['mode'] != b['mode']:
        raise HTTPException(400, '不能对比真实推理和测试记录')
    return {'before': before, 'after': after, 'delta': compare(a, b), 'note': '按类别数量变化，不代表同一物体身份追踪'}

@app.get('/api/scans/{key}/image')
def result_image(key: str):
    record = record_or_404(key)
    path = store.root / (record['id'] + '.jpg')
    if not path.is_file():
        raise HTTPException(404, '结果图片不存在')
    return FileResponse(path)

@app.get('/api/scans/{key}/report')
def report(key: str):
    record = record_or_404(key)
    return JSONResponse(record, headers={'Content-Disposition': f'attachment; filename="{record["id"]}.json"'})

@app.post('/api/scans/{key}/chat')
def chat(key: str, body: Question):
    record = record_or_404(key)
    try:
        return answer(record, body.question, [m.model_dump() for m in body.history])
    except Exception:
        log.exception('LLM request failed')
        raise HTTPException(502, '大模型请求失败，请检查密钥、模型名、额度和终端日志')

@app.post('/api/scans/{key}/multimodal')
def multimodal(key: str):
    record = record_or_404(key)
    if record['mode'] != 'real':
        raise HTTPException(400, '请使用真实视觉模式，测试记录不能用于双方案 AI 对比')
    path = store.root / (record['id'] + '-input.jpg')
    if not path.is_file():
        raise HTTPException(404, '输入图片不存在，请重新上传')
    try:
        result = inspect_image(path)
        result['delta_vs_yolo'] = compare(record, result)
        result['note'] = '大模型数量减 YOLO 数量；仅按相同英文标签匹配，不同词汇可能造成差异，不代表准确率'
        record['multimodal'] = result
        store.update(record)
        return result
    except ValueError:
        raise HTTPException(502, '多模态配置缺失或返回 JSON 不符合约定，请检查配置并重试')
    except Exception:
        log.exception('Multimodal request failed')
        raise HTTPException(502, '多模态调用失败，请确认模型支持图片输入并检查终端日志')
