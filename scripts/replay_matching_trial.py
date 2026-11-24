"""Ablate association rules over immutable cached predictions, without API calls."""
import argparse
import hashlib
import json
from pathlib import Path
from desklens.config import load_config
from desklens.multiview import merge_observations
from desklens.region_consensus import decide


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    raw=args.record.read_bytes()
    record=json.loads(raw)
    results={}
    for variant in ('previous','relations_only','visible_only','full'):
        cfg=load_config()
        if variant in ('previous','visible_only'):
            cfg.label_relations=[]
        cfg.multiview.crop_visible_matching=variant in ('visible_only','full')
        if 'verification' in record and 'selection_bbox_xyxy_norm' in record:
            evidence=record['verification']
            result=decide(record['instances'],evidence['foreground_instances'],
                          record['selection_bbox_xyxy_norm'],cfg,mask_ok=evidence['mask']['usable'])
        else:
            items,groups,conflicts=merge_observations(record['B']['metadata']['views'],cfg)
            result={'count':len(items),'instances':[i.model_dump() for i in items],
                    'groups':groups,'conflicts':conflicts}
        results[variant]={'config':cfg.model_dump(),'result':result}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'source_sha256':hashlib.sha256(raw).hexdigest(),
        'source_record':str(args.record),'inference_executed':False,'formal_accuracy':None,
        'variants':results},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v['result'].get('count',v['result'].get('status')) for k,v in results.items()}))


if __name__=='__main__':
    main()
