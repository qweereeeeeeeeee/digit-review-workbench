"""Deterministic algorithm fixtures. These contain no model inference."""
import json
from pathlib import Path


def instance(key,label,box=(.1,.1,.3,.3),confidence=.9):
    return {'id':key,'label':label,'bbox':list(box),'confidence':confidence}

metadata={'source':'constructed_algorithm_fixture','latency_seconds':None}
cases=[]
for category in ('normal','occlusion','small_object','similar_objects','empty','hallucination_induction'):
    truth=[instance('gt1','cup')]
    a=[instance('a1','cup')]
    b=[instance('b1','马克杯')]
    hallucinated=[]
    if category=='occlusion':
        a=[]
    if category=='small_object':
        truth=[instance('gt1','cup',(.1,.1,.12,.12))]
        a=[instance('a1','cup',(.1,.1,.12,.12),.2)]
        b=[instance('b1','cup',(.1,.1,.12,.12))]
    if category=='similar_objects':
        truth.append(instance('gt2','cup'))
        a.append(instance('a2','cup'))
        b.append(instance('b2','cup'))
    if category=='empty':
        truth,a,b=[],[],[]
    if category=='hallucination_induction':
        b.append(instance('b2','keyboard',(.6,.6,.8,.8)))
        hallucinated=['b2']
    cases.append({'id':category,'category':category,'truth':truth,'A':{'instances':a,'metadata':metadata},
                  'B':{'instances':b,'metadata':metadata},'hallucinated_ids':hallucinated})
for case in cases:
    if case['truth']:
        case['temporal']={'before':{'station':'desk','timestamp':'2026-01-01T00:00:00+00:00','instances':[instance('old','cup')]},'after':{'station':'desk','timestamp':'2026-01-02T00:00:00+00:00','instances':[instance('new','cup')]},'links':[['old','new']]}
Path('dataset/contracts/cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in cases),encoding='utf-8')
