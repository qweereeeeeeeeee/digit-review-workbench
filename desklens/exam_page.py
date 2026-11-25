"""Render an evidence-backed comparison of two independent inventories."""
from collections import Counter
from html import escape
import json
from urllib.parse import quote
from pathlib import Path


def counts(labels):
    return '、'.join(f'{escape(k)} × {n}' for k,n in Counter(labels).items()) or '0 件'


def panel(key, result, base):
    a=key=='A'
    title='A · 本地像素清点' if a else 'B · 多模态数量复查'
    method=('YOLO 检测 → SAM 掩码 → 遮挡判别与像素归属' if a else
            '全图清单 → 局部独立清点 → 数量矛盾区域复查')
    top=f'<article><h3>{title}</h3><p>{method}</p>'
    if result.get('status')!='succeeded':
        return top+f'<p>本分支缺少可用结果 {escape(result.get("error","未运行"))}</p></article>'
    items=result['instances']
    m=result['metadata']
    boxes=[]
    for item in items:
        if not item.get('bbox'):
            continue
        x,y,r,b=item['bbox']
        boxes.append(f'<span class="box" style="left:{x*100}%;top:{y*100}%;width:{(r-x)*100}%;height:{(b-y)*100}%"><small>{escape(item["label"])}</small></span>')
    stages=m['ownership']['stages'] if a else m['stages']
    if a:
        steps=f'原始检测 {stages["detector"]} → SAM {stages["with_sam"]} → 掩码去重 {stages["deduplicated"]} → 像素证据充足 {stages["owned_supported"]}'
        evidence=f'<a href="{base}/A/pixel-owner.npy">下载像素归属图</a>'
        links=' '.join(f'<a href="{base}/A/{quote(i["mask_path"].split("/")[-1])}">掩码 {escape(i["id"])}</a>' for i in items)
        evidence+=f'<details><summary>查看单件掩码</summary>{links}</details>'
    else:
        steps=f'单次全图 {stages["global"]} → 固定多视图 {stages["fixed_views"]} → 自适应复查 {stages["adaptive"]}'
        evidence=f'<p>触发区域 {len(m["ranked"])}，成功复查 {sum("response_ref" in t for t in m["reviews"])}，仍有数量分歧的区域 {len(m["unresolved"])}。</p>'
        for review in m['reviews']:
            task=review['task']
            repeat=review.get('repeat_counts', review.get('error'))
            evidence+=f'<details><summary>复查 {escape(task["view"])} · 数量差总和 {task["gap"]}</summary><p>全图投影 {escape(str(dict(task["global_counts"])))}</p><p>局部初判 {escape(str(dict(task["local_counts"])))}</p><p>局部复查 {escape(str(repeat))}</p></details>'
    return (top+f'<div class="scene"><img src="{base}/input.jpg" alt="同一工位输入照片">{"".join(boxes)}</div>'
            +f'<p><strong>{len(items)} 个候选</strong> · {m["latency_seconds"]:.2f} 秒</p>'
            +f'<p>{counts(i["label"] for i in items)}</p><h4>逐阶段消融 · 候选数</h4><p>{steps}</p>{evidence}</article>')


def homepage(root):
    notes_path=Path(__file__).resolve().parents[1]/'results'/'dual-exam-notes.json'
    notes=json.loads(notes_path.read_text(encoding='utf-8')) if notes_path.exists() else {}
    body=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>DeskLens · 杂乱工位可见物品清点</title><style>
    *{box-sizing:border-box}body{font:16px/1.65 system-ui,sans-serif;background:#edf3f5;color:#153044;margin:0}main{max-width:1450px;margin:auto;padding:28px}
    header,article,section>footer{padding:22px;border-radius:12px;background:white}header{border-top:5px solid #167965}h1,h2,h3,h4{line-height:1.3}h4{margin-bottom:0}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.scene{position:relative}.scene img{width:100%;display:block}
    .box{position:absolute;border:2px solid #137a65}.box small{position:absolute;top:0;left:0;background:#065748;color:white;font:11px system-ui}
    article+article .box{border-color:#ba5400}article+article small{background:#934000}a{color:#075985}footer{margin-top:12px}code{overflow-wrap:anywhere}
    @media(max-width:760px){.grid{grid-template-columns:1fr}main{padding:12px}}</style><main>
    <header><h1>杂乱工位可见物品清点</h1><p>同一张照片里有哪些独立物品，分别在哪里，每类有几件？遮挡和重复预测会怎样影响计数？</p>
    <p>A 依据物体可见像素做归属，适用于离线巡检和检测器已覆盖的类别。B 通过局部观察复查全图数量，适用于开放类别，额外观察会增加 API 调用和等待时间。</p></header>''']
    seen=set()
    for path in sorted((root/'exam').glob('*/record.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        d=json.loads(path.read_text(encoding='utf-8'))
        if d['input_sha256'] in seen or set(d['branches'])!={'A','B'}:
            continue
        seen.add(d['input_sha256'])
        base='/reports/exam/'+quote(path.parent.name)
        body.append(f'<section><h2>{escape(d["sample"])}</h2><div class="grid">')
        for key in ('A','B'):
            body.append(panel(key,d['branches'][key],base))
        body.append('</div><footer>')
        for note in notes.get(path.parent.name,[]):
            body.append(f'<p>{escape(note)}</p>')
        if all(x.get('status')=='succeeded' for x in d['branches'].values()):
            a,b=(Counter(i['label'] for i in d['branches'][k]['instances']) for k in ('A','B'))
            body.append(f'<strong>分歧与失败复核</strong><p>按原始标签，A 多出的候选为 {counts((a-b).elements())}。B 多出的候选为 {counts((b-a).elements())}。对照照片检查重复、漏检及近义名称。两侧数量均包含待复核项。</p>')
        body.append(f'同图 SHA-256 <code>{escape(d["input_sha256"])}</code> · <a href="{base}/record.json">原始双分支记录</a></footer></section>')
    if not seen:
        body.append('<p>尚无同图双分支记录。请按 README 的双方案运行命令生成。</p>')
    body.append('<p>消融复用同一次推理的中间输出。正式 P/R/F1 需要独立人工真值。</p></main></html>')
    return ''.join(body)
