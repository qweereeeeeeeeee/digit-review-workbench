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
