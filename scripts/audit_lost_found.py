"""Audit a completed gallery run, preserving errors and optionally retrying failed cloud calls once."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image
import yaml

from desklens.lost_found import RULES, rank_local, search
from scripts.eval_lost_found import scores


def metrics(items, truth):
    s = scores(items, truth)
    tp = len(truth) - s['fn']
    return dict(**s, tp=tp, precision=tp/len(items) if items else None,
                f1=2*tp/(len(items)+len(truth)) if items or truth else None)


def summarize(rows):
    summary = {}
    for key in ('A','A_class_only','B'):
        selected = [row for row in rows if key in row['predictions']]
        values = [metrics(row['predictions'][key],row['truth']) for row in selected]
        tp,fp,fn = [sum(m[k] for m in values) for k in ('tp','fp','fn')]
        positives = [m for m in values if m['hit1'] is not None]
        negatives = [m for m in values if m['false_alarm'] is not None]
        summary[key] = dict(complete=len(selected),tp=tp,fp=fp,fn=fn,
            precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            hit1=sum(m['hit1'] for m in positives)/len(positives) if positives else None,
            false_alarm=sum(m['false_alarm'] for m in negatives)/len(negatives) if negatives else None)
    return summary


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def audit(source, root, retry):
    rules = yaml.safe_load(RULES.read_text())
    rows = []
    for query in read(source)['rows']:
        folder = root/query['run']
        record_file = folder/'record.json'
        if sha256(record_file.read_bytes()).hexdigest() != query['record_sha256']:
            raise ValueError('RECORD_HASH_MISMATCH')
        record = read(record_file)
        row = dict(id=query['id'], query=query['query'], truth=query['truth'], photos=query['photos'],
                   predictions={}, observations=[], source_run=query['run'])
        candidates = {key:[] for key in ('A','A_class_only','B')}
        failed = set()
        for p in record['photos']:
            i = p['index']
            for key,original in p['branches'].items():
                branch = original
                work = folder/str(i)/key
                attempts = [original.get('error',original['status'])]
                if key=='B' and branch['status']=='failed' and retry:
                    image=Path('dataset/benchmark/desk/images')/(p['name']+'.jpg')
                    recovered, fresh = search([(p['name'],image)],query['query'],'B',True,root)
                    if fresh['photos'][0]['sha256']!=p['sha256']:
                        raise ValueError('INPUT_HASH_MISMATCH')
                    branch=fresh['photos'][0]['branches']['B']
                    work=recovered/'0'/'B'
                    attempts.append(branch.get('error',branch['status']))
                observation=dict(photo=i,branch=key,attempts=attempts)
                row['observations'].append(observation)
                if branch['status']!='succeeded':
                    failed.add(key)
                    if key=='A':
                        failed.add('A_class_only')
                    continue
                raw=read(work/'raw.json')
                meta=raw['metadata']
                observation.update(seconds=branch['inference_seconds'],cached=branch['cached'],
                    raw_sha256=sha256((work/'raw.json').read_bytes()).hexdigest(),
                    metadata={k:meta[k] for k in ('model','returned_model','request_id','prompt_sha256','usage',
                        'attempts','device','resolution','versions','weight_sha256','description') if k in meta})
                candidates[key].extend(dict(photo=i,**v) for v in branch['items'])
                if key=='A':
                    with Image.open(folder/str(i)/'input.jpg') as image:
                        items,_=rank_local(image,raw,query['query'],dict(rules,colors={}))
                    candidates['A_class_only'].extend(dict(photo=i,**v) for v in items)
        row['predictions']={k:sorted(v,key=lambda e:-e['score']) for k,v in candidates.items() if k not in failed}
        row['metrics']={k:metrics(v,row['truth']) for k,v in row['predictions'].items()}
        rows.append(row)
    return dict(schema_version=1,source=source.name,rows=rows,summary=summarize(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('results/lost-found.json'))
    parser.add_argument('--root',type=Path,default=Path('data/recognition-upgrade/search'))
    parser.add_argument('--output',type=Path,default=Path('results/lost-found-audit.json'))
    parser.add_argument('--retry-failed-cloud',action='store_true',help='Send only previously failed image/query pairs to the configured API')
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    if args.replay:
        report=read(args.output)
        if summarize(report['rows'])!=report['summary'] or any(
            row['metrics']!={k:metrics(v,row['truth']) for k,v in row['predictions'].items()} for row in report['rows']):
            raise ValueError('METRICS_MISMATCH')
    else:
        report=audit(args.source,args.root,args.retry_failed_cloud)
        args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(json.dumps(report['summary'],ensure_ascii=False,indent=2))
