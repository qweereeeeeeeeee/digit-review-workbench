"""Score pinned runs from one image hash against a frozen visual annotation."""
import argparse
import hashlib
import json
from pathlib import Path

from desklens.metrics import detection, MATCHING_PROTOCOL
from desklens.schema import Instance


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(truth_path, root, runs):
    reference=json.loads(truth_path.read_text())
    out=dict(protocol=MATCHING_PROTOCOL,threshold=reference['iou_threshold'],annotation_sha256=digest(truth_path),
             author=reference['author'],scope=reference['scope'],samples={})
    for name, versions in runs.items():
        source=reference['samples'][name]
        w,h=source['grid']
        truth=[Instance(id=tag,label=label,bbox=[x/w,y/h,r/w,b/h])
               for tag,label,x,y,r,b in source['instances']]
        sample=dict(truth=[dict(id=i.id,label=i.label,bbox=i.bbox) for i in truth],versions={})
        for version, engines in versions.items():
            reports={}
            for key, run_id in engines.items():
                path=root/run_id/'record.json'
                record=json.loads(path.read_text())
                if record['input_sha256'] != source['sha256'] or digest(path.parent/'input.jpg') != source['sha256']:
                    raise ValueError('EVALUATION_IMAGE_MISMATCH')
                branch=record['branches'][key]
                if branch['status']!='succeeded':
                    raise ValueError(f'{run_id}/{key} did not complete')
                pred=[Instance.model_validate(i) for i in branch['instances']]
                score=detection(pred,truth,reference['evaluation_aliases'],reference['iou_threshold'])
                matched_pred={p for p,t in score['matched_ids']}
                matched_truth={t for p,t in score['matched_ids']}
                reports[key]=dict(run_id=run_id,record_sha256=digest(path),score=score,
                                  fp=[dict(id=i.id,label=i.label,bbox=i.bbox) for i in pred if i.id not in matched_pred],
                                  fn=[dict(id=i.id,label=i.label,bbox=i.bbox) for i in truth if i.id not in matched_truth],
                                  seconds=branch['metadata']['latency_seconds'])
            sample['versions'][version]=reports
        out['samples'][name]=sample
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=Path('dataset/benchmark/desk/annotations/instance-review.json'))
    parser.add_argument('--runs',type=Path,default=Path('results/exam-run-index.json'))
    parser.add_argument('--root',type=Path,default=Path('data/recognition-upgrade/exam'))
    parser.add_argument('--output',type=Path,default=Path('results/exam-instance-scores.json'))
    args=parser.parse_args()
    result=build(args.reference,args.root,json.loads(args.runs.read_text()))
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
