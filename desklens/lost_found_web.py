"""Public-facing lost-property gallery and local-only search history."""
import json
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Literal
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, FileResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .lost_found import search
from .exam_page import PHOTO_UPLOAD


STYLE="""*{box-sizing:border-box}body{margin:0;background:#f4f2ec;color:#172f32;font:16px/1.6 system-ui,sans-serif}
main{max-width:1260px;margin:auto;padding:28px}header{border-bottom:3px solid #156e64;margin-bottom:24px}
h1{font-size:clamp(30px,4vw,54px);margin:12px 0}h2,h3{line-height:1.3}form,article{background:white;padding:20px;border-radius:12px}
[hidden]{display:none!important}label{display:block;margin:9px 0}input,button,select{font:inherit;padding:8px;border-radius:5px;border:1px solid #718784}
input[type=text]{width:100%}button{color:white;background:#14685b;cursor:pointer}a{color:#09665d}output{margin-left:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.scene{position:relative;background:#efefee}.scene img{width:100%;display:block}
.box{position:absolute;border:2px solid #ef8b28;background:transparent;padding:0}.box span{position:absolute;top:0;left:0;color:white;background:#783600;font-size:12px}
.scene:has(.chosen) .box:not(.chosen){visibility:hidden}small{color:#536563}li{margin:5px 0}
@media(max-width:720px){main{padding:14px}.grid{grid-template-columns:1fr}}"""
FORM='''<form id="search" action="/api/lost-found" method="post" enctype="multipart/form-data">
<label>招领照片（1–6 张） <input type="file" name="files" accept="image/jpeg,image/png,image/webp" multiple required></label>
<label>失主描述 <input name="query" type="text" maxlength="180" required placeholder="例如：一把粉色、有手柄的梳子"></label>
<label>检索方案 <select name="mode"><option value="A">A · 仅在本机检索</option><option value="both">A 与 B · 同图同描述对照</option><option value="B">B · 视觉大模型</option></select></label>
<label hidden id="consent"><input name="cloud" type="checkbox" value="true"> 同意将本次选择的照片和描述发送至已配置的视觉服务</label>
<button>查找候选物品</button><output aria-live="polite"></output></form><div id="answer"></div>
<script>
const f=document.querySelector('#search'),o=f.querySelector('output'),c=f.querySelector('[name=cloud]');
f.mode.onchange=()=>{c.checked=false;c.required=f.mode.value!=='A';c.parentNode.hidden=!c.required;};
f.onsubmit=async e=>{e.preventDefault();const files=f.querySelector('[name=files]').files;
if(files.length>6||[...files].some(x=>x.size>10485760)){o.textContent='每次最多 6 张，每张不超过 10 MiB。';return;}
const button=f.querySelector('button');button.disabled=true;o.textContent='正在逐图检索…';
try{const r=await fetch(f.action,{method:'POST',body:new FormData(f)});if(!r.ok)throw Error((await r.text()).slice(0,220));
document.querySelector('#answer').innerHTML=await r.text();o.textContent='完成，可修改描述后再次检索。';}
catch(err){o.textContent='查询失败 · '+err.message;}finally{button.disabled=false;}};
</script>'''


def shell(body):
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>拾物台 · 校园失物招领</title><style>'+STYLE+'</style><main><header><h1>拾物台 · 校园失物招领</h1>'
            '<p>上传照片即可识别图中物品。选择 A 与 B，可并排查看两种方案的结果。</p></header>'+body+
            '''</main><script>document.addEventListener('click',e=>{const scene=e.target.closest('.scene');if(!scene)return;
            const box=e.target.closest('.box'),old=scene.querySelector('.chosen');if(old)old.classList.remove('chosen');if(box&&box!==old)box.classList.add('chosen');});</script></html>''')


def comparison(record,run,public_sample=False):
    result_url = '/example' if public_sample else f'/found/{run}'
    json_url = '/example.json' if public_sample else f'/reports/search/{run}/record.json'
    out=[f'<h2>“{escape(record["query"])}”的候选结果</h2><p><a href="{result_url}">查看本次记录</a> · <a href="{json_url}">下载结果</a></p><div class="grid">']
    for key,ranks in record['ranks'].items():
        title='A · 本地实例与属性匹配' if key=='A' else 'B · 视觉大模型直接定位'
        failed=sum(p['branches'][key]['status']!='succeeded' for p in record['photos'])
        out.append(f'<article><h3>{title}</h3><p>{len(ranks)} 个候选 · {len(record["photos"])-failed}/{len(record["photos"])} 张处理成功</p>')
        if ranks:
            winner=ranks[0]
            out.append('<p>首选来自 '+escape(record['photos'][winner['photo']]['name'])+'，类别 '+escape(winner['label'])+'。</p>')
            if len(ranks)>1:
                out.append('<p>有多个可能物品。请补充颜色、局部标记或其他区别特征，并核对实物。</p>')
        elif key=='A' and any(p['branches'][key].get('notes','').startswith('类别超出') for p in record['photos']):
            out.append('<p>描述超出本地词表，无法判定照片中是否有该物品。</p>')
        elif failed:
            out.append('<p>检索未完整完成，无法判断是否存在目标。</p>')
        else:
            out.append('<p>本轮未检出匹配候选。</p>')
        for p in record['photos']:
            b=p['branches'][key]
            out.append('<h4>'+escape(p['name'])+'</h4>')
            if b['status']!='succeeded':
                out.append('<p>'+escape(b['error'])+'</p>')
                continue
            photo_url = '/sample/coffee.png' if public_sample else f'/reports/search/{run}/{p["index"]}/input.jpg'
            out.append(f'<div class="scene"><img src="{photo_url}" alt="招领照片">')
            rows=[]
            for rank,item in enumerate(ranks,1):
                if item['photo']!=p['index']:
                    continue
                x,y,r,bottom=item['bbox']
                out.append(f'<button class="box" aria-label="候选 {rank}" style="left:{100*x}%;top:{100*y}%;width:{100*(r-x)}%;height:{100*(bottom-y)}%"><span>#{rank}</span></button>')
                rows.append(f'<li>#{rank} {escape(item["label"])} · {escape(item["evidence"])} · 排序分 {item["score"]:.2f}</li>')
            out.append('</div><ul>'+''.join(rows)+'</ul><p>'+escape(b['notes'])+'</p>'+f'<small>模型推理 {b["inference_seconds"]:.2f} 秒'+(' · 复用同图检测' if b['cached'] else '')+'</small>')
        out.append('</article>')
    return ''.join(out)+'</div>'


def router_for(root,runtime):
    router=APIRouter()
    folder=root/'search'
    @router.get('/',response_class=HTMLResponse)
    def home():
        return shell(PHOTO_UPLOAD+'<details><summary>按失物描述查找（支持多张照片）</summary>'+FORM+'</details><p><a href="/example">查看已运行的公开样例</a> · <a href="/evaluation">查看双方案实测与错误案例</a> · <a href="/sample/coffee.png" download>下载公开咖啡杯照片</a>，可用“咖啡杯”或“雨伞”作对照。</p>')

    sample_json=Path(__file__).resolve().parents[1]/'results/lost-found-coffee.json'

    @router.get('/evaluation',response_class=HTMLResponse)
    def evaluation():
        from .lost_found_report import render
        return render(json.loads(sample_json.with_name('lost-found-audit.json').read_text(encoding='utf8')))

    @router.get('/example',response_class=HTMLResponse)
    def example():
        return shell('<p>公开样图 · 已保存的本地推理</p>'+comparison(json.loads(sample_json.read_text()),'',True))

    @router.get('/example.json')
    def example_json():
        return FileResponse(sample_json,media_type='application/json')

    @router.get('/sample/coffee.png')
    def sample():
        return FileResponse(Path(__file__).resolve().parents[1]/'dataset/lost_found/coffee.png')

    @router.get('/found/{key}',response_class=HTMLResponse)
    def result(key:UUID):
        path=folder/key.hex/'record.json'
        if not path.is_file():
            raise HTTPException(404,'RUN_NOT_FOUND')
        return shell('<a href="/">返回查询</a>'+comparison(json.loads(path.read_text()),key.hex))

    @router.post('/api/lost-found',response_class=HTMLResponse)
    async def submit(files:List[UploadFile]=File(...),query:str=Form(...,min_length=1,max_length=180),
                     mode:Literal['A','B','both']=Form('A'),cloud:bool=Form(False)):
        if not 1<=len(files)<=6:
            raise HTTPException(422,'PHOTO_COUNT_LIMIT')
        if mode!='A' and not cloud:
            raise ValueError('CLOUD_AUTHORIZATION_REQUIRED')
        with TemporaryDirectory() as tmp:
            photos=[]
            for i,file in enumerate(files):
                path=Path(tmp)/str(i)
                data=await file.read(10*1024*1024+1)
                if len(data)>10*1024*1024:
                    raise ValueError('IMAGE_SIZE_LIMIT')
                path.write_bytes(data)
                photos.append((Path((file.filename or '照片').replace('\\','/')).name[:128],path))
            try:
                dest,record=await run_in_threadpool(search,photos,query,mode,cloud,folder,runtime)
            except (OSError,UnidentifiedImageError,Image.DecompressionBombError,Image.DecompressionBombWarning):
                raise ValueError('IMAGE_DECODE_FAILED')
        return comparison(record,dest.name)
    return router
