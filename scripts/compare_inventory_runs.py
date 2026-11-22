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
        panels.append(f'<section><h2>{esc(label)}</h2><p>{len(rows)} 个候选；全部仍需人工确认{replay_note}。</p><div class="scene" data-image-sha256="{esc(record["input_sha256"])}" data-annotation-scope="{esc(record["run_id"])}"><img src="{link(image)}" alt="工位样本">{"".join(boxes)}</div><table><thead><tr><th>ID</th><th>类别</th><th>模型自报分数</th><th>跨视图状态</th><th>视图数</th><th>本地证据</th></tr></thead><tbody>{"".join(rows)}</tbody></table><a href="{link(path)}">原始 JSON</a></section>')
    body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeskLens 识别对照</title><style>body{font:16px system-ui;margin:30px auto;max-width:1400px;padding:0 20px;color:#142539;background:#edf2f7}section{background:white;padding:20px;border-radius:12px;margin:24px 0}.scene{position:relative}.scene img{width:100%;display:block}.box{position:absolute;border:2px solid #0f766e;box-sizing:border-box;pointer-events:none}.box span{background:#0f766e;color:white;white-space:nowrap;font:12px system-ui;position:absolute;top:0;left:0}body.hide-boxes .box{display:none}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere}.warning{background:#fff3cd;padding:18px;line-height:1.8}</style><h1>DeskLens · 真实图片前后对照</h1><p class="warning">增强版使用重叠裁剪和跨视图关联。更多候选不等于更高准确率；同模型多次一致也不是独立真值。跨视图类别冲突、孤立候选、裁剪重复均需复核。YOLO 无支持不等于幻觉。原始图、API 返回和失败记录全部保留，未填写人工准确率。</p><button onclick="document.body.classList.toggle('hide-boxes')">显示 / 隐藏检测框</button>'''
    body+=''.join(panels)+'<h2>运行数据</h2><pre>'+esc(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre></html>'
    body = body.replace('<button onclick="document.body.classList.toggle(\'hide-boxes\')">显示 / 隐藏检测框</button>', '')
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
