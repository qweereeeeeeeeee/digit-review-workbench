"""Synthetic coordinate and failure contracts, not model accuracy tests."""
from PIL import Image
import pytest

from desklens.config import load_config
from desklens.failures import InferenceError
from desklens.multiview import inventory, merge_observations, project, regions
from desklens.schema import Instance


def observation(view, key, box, label='bottle'):
    return {'view_id':view,'source_id':key,'label':label,'confidence':.8,'bbox':box}


def test_projection_and_full_coverage():
    assert project((0,0,1,1),(50,25,100,75),(100,100)) == (.5,.25,1,.75)
    assert len(regions(1280,552)) == 3
    assert len(regions(1600,1200)) == 5
    assert regions(1600,1200,max_views=1) == [(0,0,1600,1200)]


def test_related_labels_require_geometry_and_preserve_raw_labels():
    box=(.1,.1,.4,.8)
    views=[{'view_id':'view-0','observations':[observation('view-0','a',box,'brush')]},
           {'view_id':'view-1','observations':[observation('view-1','b',box,'hairbrush')]}]
    items,groups,_=merge_observations(views,load_config())
    assert len(items)==1
    assert [o['label'] for o in groups[0]['observations']]==['brush','hairbrush']
    views[1]['observations'][0]['bbox']=(.5,.1,.8,.8)
    assert len(merge_observations(views,load_config())[0])==2
    views[0]['observations'].append(observation('view-0','c',box,'hairbrush'))
    assert len(merge_observations(views[:1],load_config())[0])==2


def test_crop_visible_overlap_associates_boundary_fragment():
    global_obs=observation('view-0','a',(.55,.05,.8,.9))
    clipped=observation('view-1','b',(.54,.05,.65,.65))
    clipped['crop_boundary_contact']=True
    views=[{'view_id':'view-0','region_px':[0,0,100,100],'observations':[global_obs]},
           {'view_id':'view-1','region_px':[0,0,65,65],'observations':[clipped]}]
    items,groups,_=merge_observations(views,load_config())
    assert len(items)==1
    assert groups[0]['associations'][0]['method']=='crop_visible_iou'


def test_distinct_same_view_objects_are_not_collapsed():
    box = (.1,.1,.5,.7)
    views=[{'view_id':'global','observations':[observation('global','1',box),observation('global','2',box)]},
           {'view_id':'crop','observations':[observation('crop','1',box)]}]
    items,groups,_ = merge_observations(views,load_config())
    assert len(items)==2
    assert sorted(g['view_count'] for g in groups)==[1,2]


def test_crops_merge_but_label_conflicts_are_retained():
    box=(.1,.1,.5,.7)
    views=[{'view_id':'global','observations':[observation('global','1',box)]},
           {'view_id':'crop1','observations':[observation('crop1','1',box)]},
           {'view_id':'crop2','observations':[observation('crop2','1',box,'cup')]}]
    items,groups,conflicts=merge_observations(views,load_config())
    assert len(items)==2 and len(conflicts)==1
    assert all(g['status']=='label_conflict_review' for g in groups)


def test_clipped_fragment_matches_full_object_with_explicit_review():
    views=[{'view_id':'global','observations':[observation('global','1',(.1,.1,.4,.9))]},
           {'view_id':'crop','observations':[observation('crop','1',(.1,.1,.4,.35))]}]
    items,groups,_=merge_observations(views,load_config())
    assert len(items)==1
    assert groups[0]['status']=='fragment_association_review'
    assert groups[0]['associations'][0]['method']=='fragment_ios'


def test_adjacent_bottles_do_not_merge_by_containment():
    views=[{'view_id':'global','observations':[observation('global','1',(.1,.1,.3,.9))]},
           {'view_id':'crop','observations':[observation('crop','1',(.25,.1,.45,.9))]}]
    assert len(merge_observations(views,load_config())[0])==2


def test_partial_failure_keeps_real_success_and_projected_box(tmp_path,monkeypatch):
    path=tmp_path/'input.jpg'
    Image.new('RGB',(100,50)).save(path)
    calls=[]
    def model(path,config,prompt=None):
        calls.append(path)
        if len(calls)==1:
            raise InferenceError('API_RATE_LIMIT')
        return [Instance(id='1',label='bottle',bbox=(0,0,1,1))],{'model':'test','returned_model':'test'}
    monkeypatch.setattr('desklens.perception.generative',model)
    config=load_config()
    config.multiview.max_views=2
    items,meta=inventory(path,config,tmp_path)
    assert len(items)==1 and meta['partial'] is True
    assert meta['failures'][0]['error_code']=='API_RATE_LIMIT'
    assert items[0].bbox==(0,0,.65,1)
    assert meta['views'][0]['input_sha256']


def test_all_views_failed_does_not_return_fake_success(tmp_path,monkeypatch):
    path=tmp_path/'input.jpg'
    Image.new('RGB',(50,50)).save(path)
    calls=[]
    def fail(*args,**kwargs):
        calls.append(1)
        raise InferenceError('API_AUTH_FAILED')
    monkeypatch.setattr('desklens.perception.generative',fail)
    with pytest.raises(InferenceError,match='API_AUTH_FAILED'):
        inventory(path,load_config(),tmp_path)
    assert len(calls)==1


def test_cloud_permission_required_in_api():
    from fastapi.testclient import TestClient
    from desklens.api import app
    result=TestClient(app).post('/api/scans',data={'enhanced':'true'},files={'file':('x.jpg',b'x','image/jpeg')})
    assert result.status_code==400
    assert result.json()['error']['code']=='CLOUD_AUTHORIZATION_REQUIRED'


def test_open_inventory_retains_unsupported_and_demotes_conflicts(tmp_path):
    from desklens.service import Service
    config=load_config()
    config.multiview.enabled=True
    service=Service(config,tmp_path)
    item=Instance(id='a',label='cup',bbox=(.1,.1,.5,.5)).model_dump()
    record={'id':'x','station':'s','timestamp':'2026-01-01T00:00:00+00:00','input_sha256':'0'*64,
            'B':{'instances':[item], 'metadata':{'groups':[{'instance_id':'a','status':'label_conflict_review','view_count':2}],
                                              'conflicts':[{'left':'a','right':'b'}]}},
            'verification':{'accepted':[item],'decisions':[{'id':'a','status':'supported'}]}}
    service.attach_envelope(record,tmp_path)
    assert record['open_inventory']['items'][0]['human_review_required']
    assert record['open_inventory']['items'][0]['local_evidence_status']=='ambiguous'
    assert record['verification']['accepted']==[]
    assert 'CROSS_VIEW_LABEL_CONFLICT' in record['warnings']
