"""Export shareable measurements from private dual inventory records."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def summarize(path):
    raw=path.read_bytes()
    record=json.loads(raw)
    image_hash=hashlib.sha256((path.parent/'input.jpg').read_bytes()).hexdigest()
    if image_hash!=record['input_sha256']:
        raise ValueError('INPUT_HASH_MISMATCH')
    out=dict(sample=record['sample'],run_id=path.parent.name,input_sha256=image_hash,
             record_sha256=hashlib.sha256(raw).hexdigest(),branches={},formal_f1=None)
    for key,v in record['branches'].items():
        if v['status']!='succeeded':
            out['branches'][key]=dict(status=v['status'],error=v.get('error'))
            continue
        m=v['metadata']
        result=dict(status=v['status'],seconds=m['latency_seconds'],
                    counts=Counter(i['label'] for i in v['instances']))
        if key=='A':
            result.update(stages=m['ownership']['stages'],weights=m['weight_sha256'])
        else:
            result.update(stages=m['stages'],model=m['initial']['returned_model'],
                          initial_views=len(m['initial']['views']),reviews=m['reviews'],
                          initial_failures=m['initial']['failures'],unresolved=m['unresolved'])
        out['branches'][key]=result
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps([summarize(p) for p in args.records],ensure_ascii=False,indent=2)+'\n')
