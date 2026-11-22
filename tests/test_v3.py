import hashlib
import json

from PIL import Image

from desklens.benchmark import load_manifest
from desklens.config import load_config
from desklens.schema import Instance
from desklens.service import Service
from desklens.verification import verify


def test_one_local_detection_cannot_support_two_claims():
    box = (.1,.2,.3,.4)
    generated = [Instance(id=key,label='cup',bbox=box) for key in ('1','2')]
    reviews = [{'candidate_id':item.id,'detections':[{'label':'cup','bbox':box,'confidence':.9}]}
               for item in generated]
    result = verify([],generated,load_config(),reviews=reviews)
    assert [d['status'] for d in result['decisions']] == ['supported','unsupported']


def test_manifest_preserves_source_hash_and_rejects_station_split_leakage(tmp_path):
    import pytest
    image = tmp_path/'one.png'
    Image.new('RGB',(20,20)).save(image)
    row = {'sample_id':'1','image':image.name,'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),
           'station_id':'desk','captured_at':'2026-01-01T00:00:00Z','subset':'empty',
           'truth_version':'v1','split':'test','truth':[]}
    manifest = tmp_path/'manifest.jsonl'
    manifest.write_text(json.dumps(row)+'\n',encoding='utf-8')
    assert list(load_manifest(manifest)) == ['1']
    manifest.write_text(json.dumps(row)+'\n'+json.dumps(dict(row,sample_id='2',split='tune')),encoding='utf-8')
    with pytest.raises(ValueError,match='STATION_SPLIT_LEAKAGE'):
        load_manifest(manifest)


def test_schema_envelope_and_manual_audit(tmp_path,monkeypatch):
    src = tmp_path/'input.png'
    Image.new('RGB',(60,60),'gray').save(src)
    service = Service(load_config(),tmp_path/'data')
    sample = {'id':'cup','label':'cup','bbox':[.1,.1,.5,.5],'confidence':.9}
    monkeypatch.setattr(service.runtime,'run',lambda *args:{'instances':[sample],'metadata':{}})
    before = service.scan(src,'desk','2026-01-01T00:00:00+00:00')
    assert before['branches']['A']['instances'][0]['instance_id']=='cup'
    assert before['branches']['B']['status']=='skipped'
    monkeypatch.setattr(service.runtime,'run',lambda *args:{'instances':[],'metadata':{}})
    after = service.scan(src,'desk','2026-01-02T00:00:00+00:00')
    pending = service.audit(before['id'], after['id'])
    assert pending['events'][0]['event']=='review_required'
    confirmed = service.audit(before['id'], after['id'],confirmed_removed=['cup'])
    assert confirmed['events'][0]['event']=='removed'
    assert service.get_audit(confirmed['audit_id'])['graph']['edges']


def test_replay_keeps_missing_cloud_out_of_shared_cohort(tmp_path):
    from desklens.benchmark import Sample, inventory

    a = {'id':'p','label':'cup','bbox':[.1,.1,.4,.4],'confidence':.9}
    target = dict(a,id='t')
    sample = Sample(sample_id='sample', image='not-used.png', image_sha256='a'*64,
                    station_id='station', captured_at='2026-01-01T00:00:00Z',
                    subset='normal', truth_version='v1',split='test',truth=[target])
    result = {'A':{'instances':[a],'metadata':{'latency_seconds':.05}},
              'branches':{'B':{'status':'failed','error_code':'API_RATE_LIMIT'}}}
    inventory({'sample':sample},{'sample':{'record':result}},load_config(),
              tmp_path,'test',tmp_path,tmp_path)
    report=json.loads((tmp_path/'inventory.json').read_text())
    assert report['branch_success_rate']=={'A':1.0,'B':0.0}
    assert report['paired_sample_count']==0
    assert report['paired_aggregates']['B']['precision'] is None
    assert report['failures'][0]['code']=='API_RATE_LIMIT'
