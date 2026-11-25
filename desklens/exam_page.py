"""Render an evidence-backed comparison of two independent inventories."""
from collections import Counter
from html import escape
import json
from urllib.parse import quote
from pathlib import Path


def counts(labels):
    return '、'.join(f'{escape(k)} × {n}' for k,n in Counter(labels).items()) or '0 件'


def panel(key, result, base, assessment=None, version=None):
    a=key=='A'
    title='A · 本地像素清点' if a else 'B · 多模态数量复查'
    if version:
        title=version+' · '+title
    method=('本地检测 → 实例掩码 → 遮挡判别与像素归属' if a else
            '全图清单 → 局部独立清点 → 数量矛盾区域复查')
    top=f'<article><h3>{title}</h3><p>{method}</p>'
    if result.get('status')!='succeeded':
        return top+f'<p>本分支缺少可用结果 {escape(result.get("error","未运行"))}</p></article>'
    items=result['instances']
    m=result['metadata']
    boxes=[]
    metrics=''
    fp=set()
    if assessment:
        fp={item['id'] for item in assessment['fp']}
        metrics=metric_details(assessment)

    for item in items:
        if not item.get('bbox'):
            continue
        x,y,r,b=item['bbox']
        boxes.append(f'<button type="button" aria-label="{escape(item["label"])} · {escape(item["id"])}" class="box {"wrong" if item["id"] in fp else ""}" style="left:{x*100}%;top:{y*100}%;width:{(r-x)*100}%;height:{(b-y)*100}%"><small>{escape(item["label"])}</small></button>')
    stages=m['ownership']['stages'] if a else m['stages']
    if a:
        steps=f'原始检测 {stages["detector"]} → 实例掩码 {stages["with_sam"]} → 掩码去重 {stages["deduplicated"]} → 像素证据充足 {stages["owned_supported"]}'
        evidence=f'<a href="{base}/A/pixel-owner.npy">下载像素归属图</a>'
        links=' '.join(f'<a href="{base}/A/{quote(i["mask_path"].split("/")[-1])}">掩码 {escape(i["id"])}</a>' for i in items)
        evidence+=f'<details><summary>查看单件掩码</summary>{links}</details>'
    else:
        steps=f'单次全图 {stages["global"]} → 固定多视图 {stages["fixed_views"]} → 自适应复查 {stages["adaptive"]}'
        evidence=f'<p>触发区域 {len(m["ranked"])}，成功复查 {sum("response_ref" in t for t in m["reviews"])}，仍有数量分歧的区域 {len(m["unresolved"])}。</p>'
        for review in m['reviews']:
            task=review['task']
            repeat=review.get('repeat_counts', review.get('error'))
            if 'accepted' in review:
                action='采纳' if review['accepted'] else '保留初判'
                evidence+=f'<p>{escape(task["view"])} 数量差 {task["gap"]} → 复查提议 {review["proposed_gap"]} → 最终 {review["retained_gap"]}（{action}）</p>'
            evidence+=f'<details><summary>复查 {escape(task["view"])} · 数量差总和 {task["gap"]}</summary><p>全图投影 {escape(str(dict(task["global_counts"])))}</p><p>局部初判 {escape(str(dict(task["local_counts"])))}</p><p>局部复查 {escape(str(repeat))}</p></details>'
    return (top+metrics+f'<div class="scene"><img src="{base}/input.jpg" alt="同一工位输入照片">{"".join(boxes)}</div>'
            +f'<p><strong>{len(items)} 个候选</strong> · {m["latency_seconds"]:.2f} 秒</p>'
            +f'<p>{counts(i["label"] for i in items)}</p><h4>逐阶段消融 · 候选数</h4><p>{steps}</p>{evidence}<p><a href="{base}/record.json">本次运行完整记录</a></p></article>')


def homepage(root):
    score_file=Path(__file__).resolve().parents[1]/'results'/'exam-instance-scores.json'
    body=[page_head(),UPLOAD]
    uploads=sorted((root/'uploads').glob('*/record.json'),key=lambda p:p.stat().st_mtime,reverse=True)
    if uploads:
        links=[f'<a href="/inventory/{p.parent.name}">{escape(json.loads(p.read_text())["sample"])}</a>'
               for p in uploads[:8]]
        body.append('<p>最近提交 · '+'　'.join(links)+'</p>')
    if score_file.is_file():
        data=json.loads(score_file.read_text())
        body.append('<h2>已标注照片 · 同图前后对照</h2><p>逐实例视觉参考标注由 Codex 制作。类别相同且 IoU ≥ 0.50 才能一对一匹配。红框为未匹配预测。两张开发样本均用于调试。</p>')
        for name,sample in data['samples'].items():
            body.append(f'<section><h2>{escape(name)} · {len(sample["truth"])} 个参考实例</h2>')
            baseline=sample['versions']['before']['A']['run_id']
            if (root/'exam'/baseline/'input.jpg').is_file():
                markers=[]
                for item in sample['truth']:
                    x,y,r,b=item['bbox']
                    markers.append(f'<span class="box" style="left:{100*x}%;top:{100*y}%;width:{100*(r-x)}%;height:{100*(b-y)}%"><small>{escape(item["id"])}</small></span>')
                body.append(f'<details><summary>查看 {len(markers)} 个逐实例参考框</summary><div class="scene truth"><img alt="逐实例参考标注" src="/reports/exam/{baseline}/input.jpg">{"".join(markers)}</div></details>')
            def comparison_card(key, version, title):
                report=sample['versions'][version][key]
                run=report['run_id']
                path=root/'exam'/run/'record.json'
                if path.is_file():
                    result=json.loads(path.read_text())['branches'][key]
                    return panel(key,result,'/reports/exam/'+run,report,title)
                return f'<article><h3>{title} · {key}</h3>'+metric_details(report)+'<p>本机缺少该次运行的私有照片与推理文件。</p></article>'

            body.append('<h3>同一张照片，两种清点方案</h3><div class="grid">')
            for key in ('A','B'):
                body.append(comparison_card(key,'after','当前'))
            body.append('</div><details><summary>展开各方案改进前后的识别框和指标</summary>')
            for key in ('A','B'):
                body.append('<div class="grid">'+comparison_card(key,'before','改进前')+
                            comparison_card(key,'after','改进后')+'</div>')
            body.append('</details>')
            body.append('</section>')
    return ''.join(body)+'</main></html>'


def metric_details(report):
    score=report['score']
    values=' · '.join(f'{title} {score[key]:.3f}' if score[key] is not None else f'{title} —'
                      for key,title in [('precision','Precision'),('recall','Recall'),('f1','F1')])
    def describe(kind):
        return '、'.join(escape(i['label']+' ('+i['id']+')') for i in report[kind]) or '无'
    return (f'<p><b>{values}</b><br>TP {score["tp"]} · FP {score["fp"]} · FN {score["fn"]}</p>'
            +f'<details><summary>误检 {len(report["fp"])} · 漏检 {len(report["fn"])}</summary>'
            +f'<p>未匹配预测：{describe("fp")}</p><p>未匹配标注：{describe("fn")}</p></details>')



UPLOAD = """
<section class="submit"><h2>提交新照片</h2>
<form id="upload"><label>工位照片 <input required name="file" type="file" accept="image/jpeg,image/png,image/webp"></label>
<label>清点方式 <select name="branch"><option value="A">A · 仅本机处理</option>
<option value="both">A 与 B · 独立对照</option><option value="B">B · 多模态复查</option></select></label>
<label id="permission" hidden><input type="checkbox" name="cloud" value="true">允许将本次照片及裁剪发送至智谱</label>
<button type="submit">提交并识别</button><output aria-live="polite"></output></form></section>
<script>
const form=document.querySelector('#upload'), statusBox=form.querySelector('output');
form.branch.onchange=()=>{let use=form.branch.value!=='A';document.querySelector('#permission').hidden=!use;
form.cloud.required=use;form.cloud.checked=false;};
form.onsubmit=async e=>{e.preventDefault();const button=form.querySelector('button');
if(form.file.files[0].size>10*1024*1024){statusBox.textContent='照片超过 10 MiB，请缩小后提交。';return;}
button.disabled=true;statusBox.textContent='正在处理照片，完成后自动打开识别结果…';
try{const response=await fetch('/api/exam/uploads',{method:'POST',body:new FormData(form)});
const result=await response.json();if(!response.ok)throw Error(result.error?.reason||result.error?.code||response.status);
location.assign(result.url);}catch(error){statusBox.textContent='提交失败 · '+error.message;button.disabled=false;}};
</script>"""


def single_result(path):
    d=json.loads(path.read_text(encoding='utf-8'))
    base='/reports/uploads/'+path.parent.name
    return (page_head()+'<p><a href="/">返回考核首页</a></p><h2>'+escape(d['sample'])+'</h2><div class="grid">'+
            ''.join(panel(k,v,base) for k,v in d['branches'].items())+'</div>'+
            f'<p><a href="{base}/record.json">下载本次原始结果</a></p></main></html>')


def page_head():
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>DeskLens · 杂乱工位可见物品清点</title><style>
    *{box-sizing:border-box}body{font:16px/1.65 system-ui,sans-serif;background:#edf3f5;color:#153044;margin:0}main{max-width:1450px;margin:auto;padding:28px}
    header,article,section>footer{padding:22px;border-radius:12px;background:white}header{border-top:5px solid #167965}h1,h2,h3,h4{line-height:1.3}h4{margin-bottom:0}
    .submit{background:white;border-radius:12px;padding:0.5rem 1.4rem 1.4rem;margin:1rem 0}.submit form{display:flex;gap:1rem;align-items:center;flex-wrap:wrap}.submit button,select{padding:.6rem;border-radius:.45rem}.submit button{background:#065748;color:white;border:0;cursor:pointer}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.scene{position:relative}.scene img{width:100%;display:block}
    .truth{max-width:760px}.scene:has(.focused) .box:not(.focused){visibility:hidden}.scene button.box{padding:0;background:transparent;cursor:pointer}.scene .focused{z-index:2}.box{position:absolute;border:2px solid #137a65}.box small{position:absolute;top:0;left:0;background:#065748;color:white;font:11px system-ui}
    .grid{margin-bottom:16px}.scene .box.wrong{border-color:#c53336}.scene .box.wrong small{background:#9d2326}a{color:#075985}footer{margin-top:12px}code{overflow-wrap:anywhere}
    @media(max-width:760px){.grid{grid-template-columns:1fr}main{padding:12px}}</style><main>
    <script>document.addEventListener('click',e=>{let scene=e.target.closest('.scene');if(!scene)return;
let box=e.target.closest('button.box'),active=scene.querySelector('.focused');
if(active)active.classList.remove('focused');if(box && box!==active)box.classList.add('focused');});</script><header><h1>工位交班复点：杂乱桌面和置物架上各有几件物品？</h1><p>交班人提交一张现场照片。清点范围是可区分的可移动实物，每个实体只计一次。瓶盖归入瓶身，电脑自带键盘归入电脑。</p><p>同一张照片里有哪些独立物品，分别在哪里，每类有几件？遮挡和重复预测会怎样影响计数？</p>
    <p>A 依据物体可见像素做归属，适用于离线巡检和检测器已覆盖的类别。B 通过局部观察复查全图数量，适用于开放类别，额外观察会增加 API 调用和等待时间。</p></header>'''
