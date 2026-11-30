"""Score predicted gallery boxes against frozen query-specific target instances."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from desklens.algorithms import iou
from desklens.lost_found import search
from desklens.metrics import evaluation_assignment


def scores(pred,truth):
    matrix=np.zeros((len(pred),len(truth)))
    for i,p in enumerate(pred):
        for j,t in enumerate(truth):
            if p['photo']==t['photo']:
                matrix[i,j]=iou(p['bbox'],t['bbox'])
    matches=evaluation_assignment(matrix,.5)
    return dict(hit1=bool(len(pred) and matrix[0].max()>=.5) if truth else None,
                recall=len(matches)/len(truth) if truth else None,fp=len(pred)-len(matches),
                fn=len(truth)-len(matches),false_alarm=bool(pred) if not truth else None)


def score_all(rows):
    return {key:[dict(query=row['id'],**scores(row['predictions'][key],row['truth']))
                 if key in row['predictions'] else dict(query=row['id'],error='incomplete')
                 for row in rows] for key in ('A','B')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cloud',action='store_true')
    p.add_argument('--replay',action='store_true')
    p.add_argument('--output',type=Path,default=Path('results/lost-found.json'))
    args=p.parse_args()
    if args.replay:
        record=json.loads(args.output.read_text())
        scores_now=score_all(record['rows'])
        if scores_now!=record['scores']:
            raise ValueError('SCORE_MISMATCH')
        print(json.dumps(scores_now,ensure_ascii=False))
        return
    if not args.cloud:
        p.error('Fresh evaluation sends these two images to the configured API; pass --cloud')
    dataset=Path('dataset/benchmark/desk')
    cases=json.loads(Path('dataset/lost_found/queries.json').read_text())
    labels=json.loads((dataset/'annotations/instance-review.json').read_text())['samples']
    photos=[(n,dataset/'images'/(n+'.jpg')) for n in cases['photos']]
    rows=[]; cache={}
    for q in cases['queries']:
        folder,record=search(photos,q['text'],'both',True,'data/recognition-upgrade/search',local_cache=cache)
        truth=[]
        for i,(n,_) in enumerate(photos):
            assert record['photos'][i]['sha256']==labels[n]['sha256']
            w,h=labels[n]['grid']
            for tag,_,x,y,r,b in labels[n]['instances']:
                if tag in q['targets'].get(n,[]):
                    truth.append(dict(photo=i,id=tag,bbox=[x/w,y/h,r/w,b/h]))
        rows.append(dict(id=q['id'],query=q['text'],run=folder.name,truth=truth,
            photos=[p['sha256'] for p in record['photos']],record_sha256=hashlib.sha256((folder/'record.json').read_bytes()).hexdigest(),
            status=[{k:v['status'] for k,v in p['branches'].items()} for p in record['photos']],
            predictions={k:v for k,v in record['ranks'].items() if all(p['branches'][k]['status']=='succeeded' for p in record['photos'])}))
        args.output.write_text(json.dumps(dict(rows=rows,scores=score_all(rows)),ensure_ascii=False,indent=2)+'\n')
        print(q['id'],flush=True)


if __name__=='__main__':
    main()
