import numpy as np
from PIL import Image
from desklens.config import Settings
from desklens.pixel_inventory import allocate
from desklens.recount import discrepancies


def test_exclusive_ownership_keeps_occluded_neighbor(tmp_path):
    items=[]
    for index,(left,right) in enumerate([(0,6),(0,6),(4,10)]):
        mask=np.zeros((10,10),dtype=np.uint8)
        mask[:,left:right]=255
        path=tmp_path/f'{index}.png'
        Image.fromarray(mask).save(path)
        items.append(dict(id=str(index),mask_path=str(path),label='bottle',confidence=.9))
    kept,log=allocate(items,(10,10),Settings(),tmp_path)
    assert [i['id'] for i in kept]==['0','2']
    assert sum(d.get('owned_pixels',0) for d in log['decisions'])==100
    assert set(np.unique(np.load(tmp_path/'pixel-owner.npy')))=={1,2}


def test_recount_prioritizes_local_count_gap():
    item=dict(label='bottle',bbox=[0,0,.4,.4])
    views=[dict(view_id='view-0',observations=[item]),
           dict(view_id='tile-a',region_px=[0,0,50,50],observations=[item,item]),
           dict(view_id='tile-b',region_px=[50,50,100,100],observations=[])]
    tasks=discrepancies(views,(100,100),{})
    assert [(t['view'],t['gap']) for t in tasks]==[('tile-a',1)]
    views[1]['observations']=[item]
    assert discrepancies(views,(100,100),{})==[]


def test_recount_rolls_back_larger_proposed_gap(tmp_path, monkeypatch):
    from desklens import recount
    from desklens.schema import Instance

    path=tmp_path/'image.jpg'
    Image.new('RGB',(100,100)).save(path)
    item=dict(label='hairbrush',bbox=(.1,.1,.4,.4),confidence=.9,view_id='view-0',source_id='old')
    views=[dict(view_id='view-0',region_px=[0,0,100,100],observations=[item]),
           dict(view_id='left',region_px=[0,0,50,100],observations=[])]
    monkeypatch.setattr(recount,'inventory',lambda *args:([],dict(views=views)))
    monkeypatch.setattr(recount,'generative',lambda *args,**kw:(
        [Instance(id=str(i),label='bottle',bbox=(.1,.1,.5,.5)) for i in range(2)],{}))
    result,meta=recount.adaptive_inventory(path,Settings(),tmp_path)
    assert [i.label for i in result]==['hairbrush']
    decision=meta['reviews'][0]
    assert (decision['accepted'],decision['proposed_gap'],decision['retained_gap'])==(False,3,1)
