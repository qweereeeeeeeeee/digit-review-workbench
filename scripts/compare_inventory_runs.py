"""Compare cached baseline/enhanced results without inventing accuracy labels."""
import argparse
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import time
from scripts.report_assets import focus_assets


def compare(baseline, enhanced):
    """Summarize identical-input runs; counts are observations, not correctness."""
    if baseline['input_sha256'] != enhanced['input_sha256']:
        raise ValueError('INPUT_HASH_MISMATCH')
    for record in (baseline, enhanced):
        if record.get('branches', {}).get('B', {}).get('status') != 'succeeded':
            raise ValueError('CLOUD_BRANCH_NOT_SUCCEEDED')
    metadata = enhanced['B']['metadata']
    global_view = next((v for v in metadata['views'] if v['view_id']=='view-0'), None)
    counts = lambda rows: dict(Counter(row['label'] for row in rows))
    return {'run_kind':'private_desk_smoke','input_sha256':baseline['input_sha256'],
            'baseline_id':baseline['run_id'],'enhanced_id':enhanced['run_id'],
            'baseline_labels':counts(baseline['B']['instances']),
            'enhanced_global_labels':counts(global_view['observations']) if global_view else None,
            'enhanced_merged_labels':counts(enhanced['B']['instances']),
            'candidate_counts':{'baseline':len(baseline['B']['instances']),
                'enhanced_global':len(global_view['observations']) if global_view else None,
                'enhanced_merged':len(enhanced['B']['instances']),
                'global_candidates_after_merge':sum(g.get('in_global_view',False) for g in metadata['groups']),
                'supplemental_review':sum(not g.get('in_global_view',False) for g in metadata['groups'])},
            'completed_views':len(metadata['views']),'planned_views':metadata['planned_views'],
            'partial':metadata['partial'],'view_failures':metadata['failures'],
            'conflict_pairs':len(metadata['conflicts']),
            'baseline_seconds':baseline['end_to_end_seconds'],
            'enhanced_seconds':enhanced['end_to_end_seconds'],
            'baseline_model':baseline['B']['metadata']['returned_model'],
            'enhanced_models':sorted({v['metadata']['returned_model'] for v in metadata['views']}),
            'enhanced_usage':{key:sum((v['metadata'].get('usage') or {}).get(key,0) or 0 for v in metadata['views'])
                              for key in ('prompt_tokens','completion_tokens','total_tokens')},
            'precision':None,'recall':None,'f1':None,
            'limitation':'No human ground truth. Global-only stage changes prompt; merged stage also changes views. More candidates do not imply better accuracy.'}


def render(baseline, enhanced, summary, paths, output):
    """Build a local report with untouched input images and HTML box overlays."""
    esc = lambda x: html.escape(str(x), quote=True)
    link = lambda p: esc(Path(os.path.relpath(p.resolve(), output.parent.resolve())).as_posix())
    panels=[]
    for label, record, path in [('原版 B',baseline,paths[0]),('增强版 B（候选清单）',enhanced,paths[1])]:
        image=path.parent/'input.jpg'
        if not image.is_file():
            raise ValueError('INPUT_IMAGE_ARTIFACT_MISSING: '+str(image))
        boxes=[]
        rows=[]
        statuses={i['id']:i for i in record.get('open_inventory',{}).get('items',[])}
        for item in record['B']['instances']:
            ident=item['id']
            x1,y1,x2,y2=item['bbox']
            boxes.append(f'<div class="box" data-instance-id="{esc(ident)}" style="left:{x1*100}%;top:{y1*100}%;width:{(x2-x1)*100}%;height:{(y2-y1)*100}%"><span>{esc(ident)} {esc(item["label"])}</span></div>')
            status=statuses.get(ident,{})
            rows.append(f'<tr data-instance-id="{esc(ident)}"><td>{esc(ident)}</td><td>{esc(item["label"])}</td><td>{item["confidence"]:.3f}</td><td>{esc(status.get("scope","原版"))} / {esc(status.get("view_status","单次原始输出"))}</td><td>{esc(status.get("view_count","—"))}</td><td>{esc(status.get("local_evidence_status","见原始记录"))}</td></tr>')
        replay_note = '；当前框为本地重放去重结果，局部证据未重新计算，<a href="merge-replay.json">查看重放记录</a>' if label.startswith('增强') and summary.get('merge_replayed') else ''
        panels.append(f'<section class="report-panel"><div class="panel-heading"><div><p class="eyebrow">{esc("基线分支" if label.startswith("原版") else "多视图候选分支")}</p><h2>{esc(label)}</h2></div><span class="candidate-badge">{len(rows)} 个候选</span></div><p class="panel-note">全部仍需人工确认{replay_note}。</p><div class="scene" data-image-sha256="{esc(record["input_sha256"])}" data-annotation-scope="{esc(record["run_id"])}"><img src="{link(image)}" alt="工位样本">{"".join(boxes)}</div><div class="table-wrap"><table><thead><tr><th>ID</th><th>类别</th><th>模型自报分数</th><th>跨视图状态</th><th>视图数</th><th>本地证据</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div><a class="json-link" href="{link(path)}">查看原始 JSON</a></section>')
    counts = summary['candidate_counts']
    body = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeskLens 识别工作台</title><style>
    :root{color-scheme:light;font-family:Inter,"PingFang SC","Microsoft YaHei",system-ui,sans-serif;color:#102a43;background:#eef4f8}*{box-sizing:border-box}body{margin:0;max-width:1440px;padding:28px 24px 56px;margin-inline:auto;background:radial-gradient(circle at 18% 0,#e0f2fe 0,transparent 32%),#eef4f8}a{color:#075985;font-weight:650}.hero{background:linear-gradient(135deg,#0f2d49,#075985 58%,#0891b2);border-radius:22px;padding:30px;box-shadow:0 18px 46px #0f2d4926;color:#f8fafc}.eyebrow{font-size:12px;letter-spacing:.11em;text-transform:uppercase;margin:0 0 8px;color:#7dd3fc;font-weight:800}.hero h1{margin:0;font-size:clamp(28px,5vw,44px);letter-spacing:-.04em}.hero p{max-width:920px;line-height:1.7;margin:14px 0 0;color:#dbeafe}.run-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:22px}.metric{padding:14px;border:1px solid #ffffff2e;background:#ffffff12;border-radius:14px}.metric span{display:block;color:#bae6fd;font-size:13px}.metric strong{display:block;margin-top:5px;font-size:23px}.notice{margin:22px 0;padding:15px 17px;border-left:4px solid #f59e0b;background:#fffbeb;color:#78350f;border-radius:10px;line-height:1.65}.report-panel{background:#fff;padding:22px;border:1px solid #dce8ef;border-radius:18px;margin:20px 0;box-shadow:0 8px 28px #0f172a0a}.panel-heading{display:flex;align-items:flex-start;justify-content:space-between;gap:16px}.panel-heading h2{margin:0;font-size:22px;letter-spacing:-.02em}.panel-heading .eyebrow{color:#0e7490}.candidate-badge{white-space:nowrap;border-radius:999px;padding:6px 11px;color:#0f766e;background:#ccfbf1;font-weight:700;font-size:13px}.panel-note{color:#475569;margin:10px 0 18px;line-height:1.6}.scene{position:relative;border-radius:14px;overflow:hidden;background:#0f172a}.scene img{width:100%;display:block}.box{position:absolute;border:2px solid #2dd4bf;box-sizing:border-box;pointer-events:none}.box span{background:#0f766e;color:#fff;white-space:nowrap;font:12px system-ui;position:absolute;top:0;left:0;padding:2px 5px}.table-wrap{overflow-x:auto;margin-top:18px;border:1px solid #e2e8f0;border-radius:12px}table{width:100%;min-width:720px;border-collapse:collapse;background:#fff}td,th{padding:11px 12px;border-bottom:1px solid #e2e8f0;text-align:left;font-size:14px}th{background:#f8fafc;color:#334155;font-size:12px;letter-spacing:.04em;text-transform:uppercase}tr:last-child td{border-bottom:0}.json-link{display:inline-flex;margin-top:14px;text-decoration:none;padding:8px 11px;border-radius:8px;background:#eff6ff}.raw{margin-top:20px;background:#0f172a;color:#dbeafe;border-radius:16px;padding:20px}.raw h2{margin-top:0}.raw pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:0;font-size:12px;line-height:1.6}@media(max-width:760px){body{padding:16px}.hero{padding:22px}.run-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.report-panel{padding:16px}.panel-heading{align-items:stretch;flex-direction:column}.candidate-badge{align-self:flex-start}}</style><header class="hero"><p class="eyebrow">DeskLens / 多视图识别工作台</p><h1>同一图片，单视图与多视图对照</h1><p>两个面板均来自多模态 API 分支 B，分别展示单视图基线与多视图候选融合。报告保留原始候选、运行元数据和局部框选识别入口；候选数量、模型自报分数或跨视图重复均不等同于真实准确率。</p><div class="run-grid">'''
    body += f'<div class="metric"><span>基线候选</span><strong>{esc(counts["baseline"])}</strong></div><div class="metric"><span>增强候选</span><strong>{esc(counts["enhanced_merged"])}</strong></div><div class="metric"><span>已完成视图</span><strong>{esc(summary["completed_views"])} / {esc(summary["planned_views"])}</strong></div><div class="metric"><span>正式 F1</span><strong>{esc(summary["f1"] if summary["f1"] is not None else "待人工真值")}</strong></div></div></header>'
    body += '<p class="notice">增强分支使用重叠裁剪和跨视图关联。YOLO 无支持不等于幻觉；同模型多次一致也不是独立真值。请结合原始 JSON、人工标注和固定评测集判断误检、漏检与真实提升。</p>'
    body += ''.join(panels)+'<section class="raw"><h2>运行数据</h2><pre>'+esc(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre></section></html>'
    body = body.replace('</html>', focus_assets() + '</html>')
    output.write_text(body,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True,help='Persisted record.json with sibling image')
    parser.add_argument('--enhanced',type=Path,required=True,help='Persisted record.json with sibling image')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--remerge',action='store_true',help='Replay current merger on cached observations; no API calls')
    parser.add_argument('--config',default='config/default.yaml')
    args=parser.parse_args()
    baseline=json.loads(args.baseline.read_text())
    enhanced=json.loads(args.enhanced.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    replay=None
    if args.remerge:
        from desklens.config import load_config
        from desklens.multiview import merge_observations
        config=load_config(args.config)
        start=time.perf_counter()
        instances,groups,conflicts=merge_observations(enhanced['B']['metadata']['views'],config)
        replay={'inference_executed':False, 'source_record_sha256':hashlib.sha256(args.enhanced.read_bytes()).hexdigest(),
                'source_run_id':enhanced['run_id'],'original_merged_count':len(enhanced['B']['instances']),
                'instances':[i.model_dump() for i in instances],'groups':groups,'conflicts':conflicts,
                'config':config.multiview.model_dump(),'seconds':time.perf_counter()-start,
                'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
        (args.output/'merge-replay.json').write_text(json.dumps(replay,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        # The original record stays untouched. This in-memory projection is
        # used only to display replayed candidates; local support is not reused.
        enhanced['B']['instances']=replay['instances']
        enhanced['B']['metadata'].update(groups=groups,conflicts=conflicts)
        enhanced['open_inventory']={'items':[dict(i,view_status=g['status'],view_count=g['view_count'],scope=g['scope'],
                                                local_evidence_status='not_recomputed_in_replay')
                                            for i,g in zip(replay['instances'],groups)]}
    summary=compare(baseline,enhanced)
    summary['merge_replayed']=args.remerge
    if replay:
        summary['original_merged_count']=replay['original_merged_count']
        summary['merge_replay_seconds']=replay['seconds']
    summary['comparison_git_sha']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    summary['record_sha256']={key:hashlib.sha256(path.read_bytes()).hexdigest()
                             for key,path in [('baseline',args.baseline),('enhanced',args.enhanced)]}
    (args.output/'comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    render(baseline,enhanced,summary,(args.baseline,args.enhanced),args.output/'report.html')
    print(json.dumps(summary['candidate_counts']))


if __name__=='__main__':
    main()
