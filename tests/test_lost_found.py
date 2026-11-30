import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from desklens.lost_found import search
from desklens.report_app import app
from scripts.eval_lost_found import scores, score_all


def test_same_instance_must_be_in_correct_photo():
    box = [0.1, 0.1, 0.4, 0.6]
    target = dict(photo=0, bbox=box)
    wrong = dict(photo=1, bbox=box)
    result = scores([wrong, target, target], [target])
    assert result['recall'] == 1 and result['fp'] == 2 and not result['hit1']
    assert scores([wrong], [])['false_alarm']
    assert score_all([dict(id='failed', truth=[], predictions={})])['B'][0]['error'] == 'incomplete'


def test_public_replay_and_cloud_consent():
    client = TestClient(app)
    resp = client.get('/example')
    assert resp.status_code == 200 and '/sample/coffee.png' in resp.text
    assert client.get('/example.json').json()['ranks']['A'][0]['label'] == 'cup'
    files = {'files': ('image.png', Path('dataset/lost_found/coffee.png').read_bytes(), 'image/png')}
    denied = client.post('/api/lost-found', files=files, data=dict(query='杯子', mode='both'))
    assert 400 <= denied.status_code < 500


def test_independent_requests_share_pixels(tmp_path):
    inputs = []
    class Engine:
        def run(self, kind, path, output, review_items=None):
            inputs.append((kind, Path(path).read_bytes(), review_items))
            return {'instances': [], 'metadata': {'latency_seconds': 0.1, 'description': '无'}}
    path = tmp_path/'test.jpg'
    Image.new('RGB',(80,60)).save(path)
    directory, record = search([('photo',path)],'雨伞','both',True,tmp_path,Engine())
    assert [i[0] for i in inputs] == ['A_pixels','B_find']
    assert inputs[0][1] == inputs[1][1] and inputs[1][2] == '雨伞'
    assert inputs[0][2] is None
    assert json.loads((directory/'record.json').read_text()) == record
    with pytest.raises(ValueError):
        search([], '雨伞', 'A', False, tmp_path)
