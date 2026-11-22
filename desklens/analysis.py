"""Threshold curves, label confusion and temporal association metrics."""
import csv
import json
from pathlib import Path
import numpy as np
from .algorithms import iou, canonical
from .schema import Instance, Frame
from .temporal import audit
from .metrics import ratio, evaluation_assignment


def confusion(predictions,truth,aliases):
    matrix=np.zeros((len(predictions),len(truth)))
    for i,p in enumerate(predictions):
        for j,t in enumerate(truth):
            matrix[i,j]=iou(p.bbox,t.bbox) or 0
    matches=evaluation_assignment(matrix,.5)
    entries=[]
    for match in matches:
        entries.append([canonical(truth[match['right']].label,aliases),canonical(predictions[match['left']].label,aliases)])
    left,right={m['left'] for m in matches},{m['right'] for m in matches}
    entries.extend(['background',canonical(p.label,aliases)] for i,p in enumerate(predictions) if i not in left)
    entries.extend([canonical(t.label,aliases),'missed'] for j,t in enumerate(truth) if j not in right)
    return entries


def extras(rows,config,output,evaluate_case):
    output=Path(output)
    curve=[]
    for threshold in (.2,.35,.5,.65,.8,.95):
        cfg=config.model_copy(deep=True)
        cfg.alignment.threshold=threshold
        scores=[evaluate_case(row,cfg)['fusion'] for row in rows]
        tp,fp,fn=[sum(row[k] for row in scores) for k in ('tp','fp','fn')]
        curve.append({'threshold':threshold,'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn)})
    with (output/'threshold_curve.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    confusion_rows=[]
    for row in rows:
        truth=[Instance(**x) for x in row['truth']]
        for engine in ('A','B'):
            confusion_rows.append({'id':row['id'],'engine':engine,'pairs':confusion([Instance(**x) for x in row[engine]['instances']],truth,config.aliases)})
    (output/'confusion.json').write_text(json.dumps(confusion_rows,ensure_ascii=False,indent=2),encoding='utf-8')
    temporal=[]
    for variant,feature in [('full',None),('no_shape','shape_weight'),('no_semantic','semantic_weight'),('no_position','spatial_weight')]:
        cfg=config.model_copy(deep=True)
        if feature:
            setattr(cfg.temporal,feature,0)
        tp=fp=fn=0
        for row in rows:
            if 'temporal' not in row:
                continue
            pair=row['temporal']
            result=audit(Frame(**pair['before']),Frame(**pair['after']),cfg)
            actual={(e['before_id'],e['after_id']) for e in result['events'] if e['event'] in ('unchanged','moved')}
            expected={tuple(link) for link in pair['links']}
            tp+=len(actual & expected)
            fp+=len(actual-expected)
            fn+=len(expected-actual)
        temporal.append({'variant':variant,'tp':tp,'fp':fp,'fn':fn,'association_accuracy':ratio(tp,tp+fp),
                         'association_recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn)})
    (output/'temporal.json').write_text(json.dumps(temporal,indent=2),encoding='utf-8')
