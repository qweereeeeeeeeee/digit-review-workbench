"""Region inference contracts: mocked backend, real crop and API validation."""
import hashlib
import json
from unittest.mock import Mock

import pytest
from PIL import Image
from fastapi.testclient import TestClient
from pydantic import ValidationError
from desklens.regions import RegionRequest, recognize_region
from desklens.runtime import InferenceError
from desklens.config import Settings
from desklens.region_consensus import decide


@pytest.fixture
def source(tmp_path):
    path = tmp_path/'source.png'
    Image.new('RGB',(200,100),'white').save(path)
    return path


def test_projection_and_evidence(source, tmp_path):
    runtime = Mock()
    runtime.run.return_value = {'instances':[{'id':'one','label':'水杯','confidence':.9,'bbox':[.1,.2,.9,.8]}],
                                'metadata':{'model':'test-model'}}
    result = recognize_region(source,RegionRequest(bbox=(.25,.2,.75,.8),backend='cloud',allow_cloud=True),runtime,tmp_path/'out')
    assert result['instances'][0]['bbox_xyxy_norm'] == pytest.approx([.3,.32,.7,.68])
    assert result['source'] == 'roi_model' and result['selection_source'] == 'human'
    assert result['status']=='recognized' and not result['ground_truth_verified']
    assert runtime.run.call_args.args[0]=='region'
    crop=tmp_path/'out'/result['request_id']/'crop.jpg'
    assert Image.open(crop).size==(100,60)
    assert result['crop_sha256']==hashlib.sha256(crop.read_bytes()).hexdigest()
    assert json.loads(crop.with_name('record.json').read_text())['selected_instance_id']==result['selected_instance_id']


@pytest.mark.parametrize('box',[(.5,0,.2,1),(0,0,2,1),(0,0,0,1),(0,0,float('nan'),1)])
def test_invalid_box(box):
    with pytest.raises(ValidationError):
        RegionRequest(bbox=box)


def test_authorization_and_hash_before_inference(source,tmp_path):
    runtime=Mock()
    with pytest.raises(ValueError,match='CLOUD_AUTHORIZATION_REQUIRED'):
        recognize_region(source,RegionRequest(bbox=(0,0,1,1),backend='cloud'),runtime,tmp_path/'out')
    with pytest.raises(ValueError,match='IMAGE_HASH_MISMATCH'):
        recognize_region(source,RegionRequest(bbox=(0,0,1,1),image_sha256='0'*64),runtime,tmp_path/'out')
    with pytest.raises(ValueError,match='REGION_TOO_SMALL'):
        recognize_region(source,RegionRequest(bbox=(0,0,.01,.01)),runtime,tmp_path/'out')
    runtime.run.assert_not_called()


def test_empty_and_timeout_are_not_invented_labels(source,tmp_path):
    runtime=Mock()
    runtime.run.return_value={'instances':[],'metadata':{}}
    request=RegionRequest(bbox=(0,0,1,1))
    result=recognize_region(source,request,runtime,tmp_path/'out')
    assert result['status']=='no_detection' and not result['instances']
    runtime.run.side_effect=InferenceError('INFERENCE_TIMEOUT')
    failed=recognize_region(source,request,runtime,tmp_path/'out')
    assert failed['status']=='failed' and failed['error']['code']=='INFERENCE_TIMEOUT'
    assert (tmp_path/'out'/failed['request_id']/'record.json').is_file()


def test_api_region_contract(source,tmp_path,monkeypatch):
    from desklens import api
    from desklens.service import Service
    from desklens.config import Settings
    service=Service(Settings(),tmp_path/'records')
    service.runtime.run=Mock(return_value={'instances':[],'metadata':{}})
    monkeypatch.setattr(api,'service',service)
    client=TestClient(api.app)
    def send(selection,data=None):
        return client.post('/api/regions',files={'file':('test.png',data or source.read_bytes(),'image/png')},
                           data={'selection':json.dumps(selection)})
    assert send({'bbox':[0,0,1,1]}).json()['status']=='no_detection'
    assert send({'bbox':[0,0,1,1],'backend':'cloud'}).status_code==400
    assert send({'bbox':[0,0,2,1]}).status_code==422
    assert send({'bbox':[0,0,1,1]},b'broken').status_code==400
    service.runtime.run.side_effect=InferenceError('API_RATE_LIMIT')
    response=send({'bbox':[0,0,1,1]})
    assert response.status_code==503 and response.json()['error']['code']=='API_RATE_LIMIT'


def candidate(instance_id, label, bbox, confidence=.9):
    return {'instance_id':instance_id,'label':label,'bbox_xyxy_norm':bbox,'confidence':confidence}


def test_consensus_accepts_one_semantic_spatial_pair():
    result=decide([candidate('p','cup',[.2,.2,.8,.8])],
                  [candidate('f','cup',[.22,.22,.78,.78])], [.2,.2,.8,.8],Settings())
    assert result['status']=='consistent'
    assert result['selected_instance_id']=='p'
    assert result['matches'][0]['score'] > .5


def test_toy_relation_needs_strong_geometry():
    from desklens.config import load_config
    cfg=load_config()
    primary=[candidate('p','毛绒玩具',[.1,.1,.4,.8])]
    foreground=[candidate('f','玩偶',[.1,.1,.4,.8])]
    assert decide(primary,foreground,[.1,.1,.4,.8],cfg)['status']=='consistent'
    foreground[0]['bbox_xyxy_norm']=[.3,.1,.6,.8]
    assert decide(primary,foreground,[.1,.1,.4,.8],cfg)['status']=='needs_review'
    cfg.label_relations=[]
    foreground[0]['bbox_xyxy_norm']=[.1,.1,.4,.8]
    assert decide(primary,foreground,[.1,.1,.4,.8],cfg)['status']=='needs_review'


def test_consensus_abstains_on_label_conflict_or_bad_mask():
    primary=[candidate('p','水杯',[.2,.2,.8,.8])]
    conflict=[candidate('f','键盘',[.22,.22,.78,.78])]
    assert decide(primary,conflict,[.2,.2,.8,.8],Settings())['status']=='needs_review'
    assert decide(primary,[],[.2,.2,.8,.8],Settings(),mask_ok=False)['candidates'][0]['reasons']==['MASK_UNRELIABLE','NO_CROSS_VIEW_MATCH']


def test_verified_region_keeps_raw_primary_and_abstains(source,tmp_path):
    runtime=Mock()
    runtime.config=Settings()
    runtime.run.side_effect=[
        {'instances':[{'id':'1','label':'水杯','confidence':.9,'bbox':[0,0,1,1]}],'metadata':{}},
        {'instances':[],'metadata':{'usable':True,'foreground_ref':'foreground.jpg','context_bbox_xyxy_norm':[0,0,1,1]}},
        {'instances':[{'id':'2','label':'键盘','confidence':.9,'bbox':[0,0,1,1]}],'metadata':{}},
    ]
    request=RegionRequest(bbox=(0,0,1,1),backend='cloud',allow_cloud=True,verify=True)
    result=recognize_region(source,request,runtime,tmp_path/'out')
    assert result['instances'][0]['label']=='水杯'
    assert result['consensus']['status']=='needs_review'
    assert result['selected_instance_id'] is None
    assert result['review_required']
    assert [call.args[0] for call in runtime.run.call_args_list]==['region','region_mask','region_foreground']
    assert all(call.kwargs.get('timeout_seconds') is not None for call in runtime.run.call_args_list)


@pytest.mark.parametrize('failure_stage', ['region_mask', 'region_foreground'])
def test_verification_failure_preserves_primary(source, tmp_path, failure_stage):
    runtime = Mock(config=Settings())
    primary = {'instances':[{'id':'1','label':'水杯','confidence':.9,'bbox':[0,0,1,1]}], 'metadata':{}}
    mask = {'instances':[], 'metadata':{'usable':True,'foreground_ref':'foreground.jpg',
                                      'context_bbox_xyxy_norm':[0,0,1,1]}}
    runtime.run.side_effect = ([primary] if failure_stage == 'region_mask' else [primary, mask]) + [InferenceError('INFERENCE_TIMEOUT')]
    result = recognize_region(source, RegionRequest(bbox=(0,0,1,1), backend='cloud',
                              allow_cloud=True, verify=True), runtime, tmp_path/'out')
    assert result['instances'][0]['label'] == '水杯'
    assert result['consensus']['reason'] == 'INFERENCE_TIMEOUT'
    assert result['review_required'] and result['selected_instance_id'] is None
    assert json.loads((tmp_path/'out'/result['request_id']/'record.json').read_text()) == json.loads(json.dumps(result))


def test_mask_projection_uses_actual_pixel_crop(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    import numpy as np
    from desklens.region_mask import foreground_view
    from desklens import perception
    settings = Settings()
    weights = tmp_path/'fake.pt'
    weights.write_bytes(b'test weights, no real inference')
    settings.runtime.sam_model = str(weights)
    data = Mock()
    data.cpu.return_value.numpy.return_value = np.ones((8,8))
    model = Mock()
    model.predict.return_value = [SimpleNamespace(masks=SimpleNamespace(data=[data]))]
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(SAM=lambda _:model))
    monkeypatch.setattr(perception, 'schedule', lambda _: {'device':'cpu'})
    image = Image.new('RGB', (101,79))
    selection = (.203,.187,.711,.813)
    result = foreground_view(image, selection, settings, tmp_path)
    context = result['context_bbox_xyxy_norm']
    assert [context[i]*(101 if i%2==0 else 79) for i in range(4)] == pytest.approx([11,6,81,73])
    prompt = model.predict.call_args.kwargs['bboxes'][0]
    assert prompt == pytest.approx([.203*101-11,.187*79-6,.711*101-11,.813*79-6])
