from fastapi.testclient import TestClient
from desklens.api import app

def test_health_and_missing():
    client=TestClient(app)
    assert client.get('/api/health').json()['version']==2
    assert client.get('/api/scans/missing').json()['error']['code']=='NOT_FOUND'

def test_bad_image():
    client=TestClient(app)
    response=client.post('/api/scans',files={'file':('bad.png',b'invalid','image/png')})
    assert response.status_code==400
    assert response.json()['error']['code']=='INVALID_INPUT'
