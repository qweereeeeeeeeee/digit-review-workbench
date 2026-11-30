import json
from uuid import uuid4
from fastapi.testclient import TestClient
from desklens import report_app
from desklens.bottle_receipt import reconciliation


def test_no_automatic_agreement_on_failure_or_partial_coverage():
    partial={'status':'succeeded','instances':[{}],'metadata':{'unresolved':[],'initial':{'partial':True}}}
    result=reconciliation({'A':{'status':'failed'},'B':partial},1)
    assert result['decision']=='需现场复点'
    assert result['branches']['A']['count'] is None
    assert result['branches']['B']['review']


def test_receipt_closes_only_after_physical_count(tmp_path,monkeypatch):
    key=uuid4().hex
    folder=tmp_path/'uploads'/key
    folder.mkdir(parents=True)
    original={'sample':'验收','branches':{},'receipt':reconciliation({},5)}
    (folder/'record.json').write_text(json.dumps(original))
    monkeypatch.setattr(report_app,'report_root',tmp_path)
    client=TestClient(report_app.app)
    url='/inventory/'+key+'/confirmation'
    assert '现场已确认 4 瓶' in client.post(url,data={'actual':4}).text
    assert client.post(url,data={'actual':4}).status_code==200
    assert client.post(url,data={'actual':3}).status_code==409
    assert json.loads((folder/'confirmation.json').read_text())['delta']==-1
    assert json.loads((folder/'record.json').read_text())==original
