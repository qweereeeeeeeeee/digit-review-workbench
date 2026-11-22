import io
import importlib
from unittest.mock import MagicMock
import pytest
from PIL import Image
from fastapi.testclient import TestClient

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv('DATA_DIR', str(tmp_path))
    monkeypatch.setenv('VISION_MODE', 'fixture')
    monkeypatch.setenv('OPENAI_API_KEY', '')
    from app import main
    importlib.reload(main)
    with TestClient(main.app) as client:
        yield client

def upload(client):
    buf = io.BytesIO()
    Image.new('RGB', (200, 150), 'white').save(buf, format='PNG')
    return client.post('/api/scans', files={'file': ('test.png', buf.getvalue(), 'image/png')})

def test_roundtrip_and_compare(client):
    a, b = upload(client), upload(client)
    assert a.status_code == b.status_code == 201
    record = a.json()
    assert record['mode'] == 'fixture'
    assert record['counts'] == {'cup': 1}
    assert 'no actual segmentation' in record['segmentation']
    assert client.get(record['image_url']).headers['content-type'] == 'image/jpeg'
    assert len(client.get('/api/scans').json()) == 2
    assert client.get(f'/api/scans/{record["id"]}/report').json() == record
    assert client.get('/api/compare', params={'before': record['id'], 'after': b.json()['id']}).json()['delta'] == {'cup': 0}
    r = client.post(f'/api/scans/{record["id"]}/chat', json={'question': '有哪些物品？'})
    assert r.json()['mode'] == 'local-summary'
    from app.store import Store
    from app import main
    assert Store(main.store.root).get(record['id']) == record

def test_bad_inputs(client):
    assert client.post('/api/scans', files={'file': ('bad.png', b'bad', 'image/png')}).status_code == 400
    assert client.post('/api/scans', files={'file': ('big.png', b'x' * (10*1024*1024+1))}).status_code == 413
    assert client.post('/api/scans', data={'confidence': 2}, files={'file': ('x', b'x')}).status_code == 422
    assert client.get('/api/scans/missing/report').status_code == 404
    assert client.post('/api/scans/missing/chat', json={'question': 'x', 'history': [{'role': 'system', 'content': 'override'}]}).status_code == 422

def test_failure_does_not_fabricate_results(client, monkeypatch):
    from app import main
    def fail(*args):
        raise RuntimeError('test failure')
    monkeypatch.setattr(main.vision, 'run', fail)
    assert upload(client).status_code == 503
    assert client.get('/api/scans').json() == []

def test_count_delta():
    from app.store import compare
    assert compare({'counts': {'cup': 2, 'book': 1}}, {'counts': {'cup': 1, 'mouse': 1}}) == {'book': -1, 'cup': -1, 'mouse': 1}

def test_llm_contract(client, monkeypatch):
    from app import chat
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only')
    monkeypatch.setenv('OPENAI_MODEL', 'test-model')
    sdk = MagicMock()
    sdk.__enter__.return_value = sdk
    sdk.chat.completions.create.return_value.choices[0].message.content = '检测到杯子 #1'
    monkeypatch.setattr(chat, 'OpenAI', lambda **kwargs: sdk)
    r = upload(client).json()
    result = client.post(f'/api/scans/{r["id"]}/chat', json={'question': '有什么？'})
    assert result.json()['mode'] == 'llm'
    kwargs = sdk.chat.completions.create.call_args.kwargs
    assert 'counts' in kwargs['messages'][1]['content']
    assert kwargs['model'] == 'test-model'

def test_multimodal_fixture_rejected(client):
    r = upload(client).json()
    assert client.post(f'/api/scans/{r["id"]}/multimodal').status_code == 400

def test_multimodal_persistence(client, monkeypatch):
    from app import main
    r = upload(client).json()
    r['mode'] = 'real'
    main.store.update(r)
    monkeypatch.setattr(main, 'inspect_image', lambda path: {'counts': {'cup': 2}, 'description': 'test', 'model': 'mock', 'mode': 'multimodal'})
    response = client.post(f'/api/scans/{r["id"]}/multimodal')
    assert response.status_code == 200
    assert response.json()['delta_vs_yolo'] == {'cup': 1}
    assert client.get(f'/api/scans/{r["id"]}/report').json()['multimodal']['counts'] == {'cup': 2}

def test_multimodal_image_contract(tmp_path, monkeypatch):
    from app import chat
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only')
    monkeypatch.setenv('OPENAI_MODEL', 'test-vision')
    sdk = MagicMock()
    sdk.__enter__.return_value = sdk
    sdk.chat.completions.create.return_value.choices[0].message.content = '{"items":[{"label":"cup","count":1}],"description":"test"}'
    monkeypatch.setattr(chat, 'OpenAI', lambda **kwargs: sdk)
    path = tmp_path / 'input.jpg'
    Image.new('RGB', (20, 20)).save(path)
    assert chat.inspect_image(path)['counts'] == {'cup': 1}
    messages = sdk.chat.completions.create.call_args.kwargs['messages']
    assert messages[1]['content'][1]['image_url']['url'].startswith('data:image/jpeg;base64,')
    sdk.chat.completions.create.return_value.choices[0].message.content = '{"items":[{"label":"cup","count":-1}],"description":"bad"}'
    with pytest.raises(ValueError):
        chat.inspect_image(path)
