"""Replay the generic and receipt runs on frozen bottle-only annotations."""
import argparse
import hashlib
import json
from pathlib import Path

from desklens.metrics import detection
from desklens.schema import Instance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,default=Path('results/bottle-receipts.json'))
    args=parser.parse_args()
    reference=json.loads(Path('dataset/benchmark/desk/annotations/instance-review.json').read_text())
    index=json.loads(Path('results/exam-run-index.json').read_text())
    rows=[]
    for path in args.records:
        record=json.loads(path.read_text())
        name=record['sample']
        source=reference['samples'][name]
        w,h=source['grid']
        truth=[Instance(id=i,label=label,bbox=(x/w,y/h,r/w,b/h)) for i,label,x,y,r,b in source['instances'] if label=='bottle']
        row=dict(sample=name,run_id=path.parent.name,truth_count=len(truth),receipt=record['receipt'],
                 input_sha256=source['sha256'],scores={})
        for key in ('A','B'):
            old=Path('data/recognition-upgrade/exam')/index[name]['after'][key]/'record.json'
            for kind,p in [('generic',old),('specialized',path)]:
                d=json.loads(p.read_text())
                if d['input_sha256']!=source['sha256'] or hashlib.sha256((p.parent/'input.jpg').read_bytes()).hexdigest()!=source['sha256']:
                    raise ValueError('IMAGE_HASH_MISMATCH')
                result=d['branches'][key]
                if result['status']!='succeeded':
                    raise ValueError(result['error'])
                pred=[Instance.model_validate(i) for i in result['instances'] if i['label']=='bottle']
                row['scores'][key+'_'+kind]=dict(metrics=detection(pred,truth,{}),count=len(pred),
                    seconds=result['metadata']['latency_seconds'],run_id=p.parent.name,
                    record_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        rows.append(row)
    args.output.write_text(json.dumps(sorted(rows,key=lambda x:x['sample']),indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    main()
