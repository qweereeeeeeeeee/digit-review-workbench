"""Replay labelled predictions or run both models against a fixed manifest."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from .config import load_config
from .service import public_config
from .schema import Instance
from .metrics import detection, hallucination, ratio, MATCHING_PROTOCOL
from .verification import verify


def evaluate_case(case,config,evaluation_aliases=None):
    evaluation_aliases=config.aliases if evaluation_aliases is None else evaluation_aliases
    truth=[Instance(**x) for x in case['truth']]
    a=[Instance(**x) for x in case['A']['instances']]
    b=[Instance(**x) for x in case['B']['instances']]
    verified=verify(a,b,config)
    fused=[Instance(**x) for x in verified['accepted']]
    return {'id':case['id'],'category':case['category'],
        'A':detection(a,truth,evaluation_aliases),'B':detection(b,truth,evaluation_aliases),
        'fusion':detection(fused,truth,evaluation_aliases),
        'hallucination':hallucination(verified['decisions'],case['hallucinated_ids'],[i.id for i in b]),
        'verification':verified,'metadata':{k:case[k].get('metadata',{}) for k in ('A','B')}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest')
    parser.add_argument('--config',default='config/default.yaml')
    parser.add_argument('--output',default='results/evaluation')
    parser.add_argument('--infer',action='store_true')
    parser.add_argument('--allow-cloud',action='store_true')
    args=parser.parse_args()
    config=load_config(args.config)
    path=Path(args.manifest)
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError('EMPTY_DATASET')
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    if args.infer:
        if not args.allow_cloud:
            parser.error('legacy --infer requires explicit --allow-cloud; use desklens.benchmark for local-only inference')
        from .service import Service
        service=Service(config,str(output/'inference'))
        for row in rows:
            result=service.scan(path.parent/row['image'],station=row.get('station','desk'),allow_cloud=True)
            if 'A' not in result or 'B' not in result:
                raise RuntimeError('INCOMPLETE_INFERENCE: '+result['id'])
            row.update({key:result[key] for key in ('A','B')})
            row['input_sha256']=result['input_sha256']
            (output/'inferred.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
            # Annotation must be supplied separately for actual generated IDs.
        if any('hallucinated_ids' not in row for row in rows):
            raise ValueError('HALLUCINATION_LABELS_REQUIRED: inspect inferred.jsonl and annotate IDs, then replay')
    from .analysis import extras
    extras(rows,config,output,evaluate_case)
    outputs=[]
    variants={'full':config,'no_aliases':config.model_copy(deep=True),'no_spatial':config.model_copy(deep=True),
              'no_rejection':config.model_copy(deep=True)}
    variants['no_aliases'].aliases={}
    variants['no_spatial'].alignment.spatial_weight=0
    variants['no_rejection'].alignment.threshold=.000001
    for variant,cfg in variants.items():
        results=[evaluate_case(row,cfg,config.aliases) for row in rows]
        for engine in ('A','B','fusion'):
            tp=sum(r[engine]['tp'] for r in results)
            fp=sum(r[engine]['fp'] for r in results)
            fn=sum(r[engine]['fn'] for r in results)
            outputs.append({'variant':variant,'engine':engine,'tp':tp,'fp':fp,'fn':fn,
                            'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn)})
        (output/(variant+'.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'summary.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)
    metadata={'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'config':public_config(config),
              'python':platform.python_version(),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'samples':len(rows),'source':str(path),'inference_executed':args.infer,
              'matching_protocol':MATCHING_PROTOCOL,'evaluation_iou_threshold':0.5}
    (output/'provenance.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    (output/'raw.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
    print(json.dumps({'samples':len(rows),'output':str(output)}))

if __name__=='__main__':
    main()
