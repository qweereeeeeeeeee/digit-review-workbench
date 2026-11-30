from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from desklens import report_app


def test_upload_validation_and_local_result(monkeypatch, tmp_path):
    monkeypatch.setattr(report_app, 'report_root', tmp_path)
    client = TestClient(report_app.app)
    assert client.post('/api/exam/uploads',files={'file':('bad.jpg',b'abc')}).status_code == 400
    assert client.post('/api/exam/uploads',files={'file':('a.jpg',b'abc')},
                       data={'branch':'both'}).json()['error']['reason']=='CLOUD_AUTHORIZATION_REQUIRED'
    image=BytesIO()
    Image.new('RGB',(20,20),'white').save(image,'PNG')
    calls=[]
    def local(kind,path,folder,timeout_seconds):
        calls.append(kind)
        assert Path(path).is_file()
        return dict(instances=[],metadata=dict(latency_seconds=.1,ownership=dict(stages={
                    'detector':0,'with_sam':0,'deduplicated':0,'owned_supported':0})))
    monkeypatch.setattr(report_app.upload_runtime,'run',local)
    result=client.post('/api/exam/uploads',files={'file':('office.png',image.getvalue())})
    assert result.status_code==200 and calls==['A_pixels']
    page=client.get(result.json()['url'])
    assert page.status_code==200 and 'office' in page.text and '0 个候选' in page.text
    home=client.get('/archive/inventory').text
    assert '提交并识别' in home and result.json()['url'] in home


def test_border_laptop_parts():
    from desklens.pixel_inventory import clipped_laptop_parts
    left=dict(label='laptop',bbox=(.70,0,1,1))
    same=dict(label='laptop',bbox=(.80,0,1,.95))
    neighbor=dict(label='laptop',bbox=(.40,0,.75,.95))
    assert clipped_laptop_parts(left,same,.85)
    assert not clipped_laptop_parts(left,neighbor,.85)
