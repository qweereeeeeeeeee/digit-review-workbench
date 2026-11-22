from desklens.config import load_config
from desklens.schema import Instance, Frame
from desklens.algorithms import align
from desklens.temporal import audit
from desklens.verification import verify
from desklens.metrics import detection
import pytest

def item(key,label='cup',box=(.1,.1,.3,.3),confidence=.9):
    return Instance(id=key,label=label,bbox=box,confidence=confidence)

def test_alias_and_rejection():
    config=load_config()
    result=align([item('a')],[item('b','马克杯'),item('c','keyboard',(.6,.6,.8,.8))],config)
    assert len(result['matches'])==1
    assert result['unmatched_right']==[1]

def test_duplicate_ambiguity_and_filter():
    result=verify([item('a'),item('b')],[item('c')],load_config())
    assert result['decisions'][0]['status']=='ambiguous'
    assert not result['accepted']

def test_low_confidence():
    assert verify([item('a',confidence=.1)],[item('b')],load_config())['decisions'][0]['status']=='low_confidence'

def test_empty_metrics():
    assert detection([],[],{})['f1'] is None
    assert align([],[],load_config())['matches']==[]

def test_temporal():
    a=Frame(station='desk',timestamp='2026-01-01T00:00:00+00:00',instances=[item('a')])
    b=Frame(station='desk',timestamp='2026-01-02T00:00:00+00:00',instances=[item('b')])
    assert audit(a,b,load_config())['events'][0]['event']=='stable'
    with pytest.raises(ValueError):
        audit(b,a,load_config())

def test_invalid_geometry():
    with pytest.raises(ValueError):
        item('a',box=(.2,.1,.1,.3))

def test_scoring_ontology_frozen():
    import json
    from pathlib import Path
    from desklens.evaluate import evaluate_case
    case=json.loads(Path('dataset/contracts/cases.jsonl').read_text(encoding='utf-8').splitlines()[0])
    config=load_config()
    ablation=config.model_copy(deep=True)
    ablation.aliases={}
    assert evaluate_case(case,config)['B']==evaluate_case(case,ablation,config.aliases)['B']


def test_cloud_numeric_ids_normalized_before_duplicate_check():
    import json
    from desklens.perception import parse_inventory

    instance = {'id': 1, 'label': 'cup', 'confidence': .9, 'bbox': [0, 0, .5, .5]}
    payload = {'instances': [instance], 'description': 'A cup'}
    instances, description = parse_inventory(json.dumps(payload))
    assert instances[0].id == '1'
    assert description == 'A cup'
    payload['instances'].append(dict(instance, id='1'))
    with pytest.raises(ValueError, match='Duplicate instance IDs'):
        parse_inventory(json.dumps(payload))


def test_cloud_normalizes_relative_integer_grid():
    from desklens.perception import parse_inventory

    instances, _ = parse_inventory(
        '{"instances":[{"id":"a","label":"bus","confidence":0.9,"bbox":[31,212,992,684]}],"description":"bus"}'
    )
    assert instances[0].bbox == (.031, .212, .992, .684)
