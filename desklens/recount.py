"""Independent multimodal recount using only the global and tile observations."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from PIL import Image
from .algorithms import canonical
from .failures import InferenceError
from .multiview import inventory, merge_observations, project, INVENTORY_PROMPT
from .perception import generative


def discrepancies(views, size, aliases):
    """Compare counts in the same region by projected object center."""
    global_view = next((v for v in views if v['view_id']=='view-0'), None)
    if not global_view:
        return []
    ranked = []
    for tile in views:
        if tile is global_view:
            continue
        l,t,r,b = tile['region_px']
        def count(view):
            counts = Counter()
            for obs in view['observations']:
                x,y,u,v = obs['bbox']
                if l <= (x+u)*size[0]/2 < r and t <= (y+v)*size[1]/2 < b:
                    counts[canonical(obs['label'], aliases)] += 1
            return counts
        global_counts, local_counts = count(global_view), count(tile)
        gap = sum(abs(global_counts[k]-local_counts[k]) for k in global_counts.keys() | local_counts.keys())
        if gap:
            ranked.append(dict(view=tile['view_id'],region_px=tile['region_px'],gap=gap,
                               global_counts=global_counts,local_counts=local_counts))
    return sorted(ranked, key=lambda row:-row['gap'])


def adaptive_inventory(path, config, folder):
    start=time.monotonic()
    config = config.model_copy(deep=True)
    config.aliases.update(config.recount_aliases)
    initial, meta = inventory(path, config, folder)
    views = list(meta['views'])
    prompt = INVENTORY_PROMPT + config.inventory_focus + '请独立复查此区域数量，相邻同类物逐件定位，只记录可见实体。'
    reviews=[]
    with Image.open(path) as image:
        ranked=discrepancies(views,image.size,config.aliases)
        for index, task in enumerate(ranked[:config.recount_limit]):
            remaining=config.multiview.budget_seconds-(time.monotonic()-start)
            if remaining <= 1:
                reviews.append(dict(task=task,error='MULTIVIEW_BUDGET_EXHAUSTED'))
                break
            region=task['region_px']
            crop=Path(folder)/f'recount-{index}.jpg'
            image.crop(region).save(crop, quality=95)
            bounded=config.model_copy(deep=True)
            bounded.runtime.timeout_seconds=min(remaining,config.runtime.timeout_seconds)
            try:
                items, response=generative(crop,bounded,prompt=prompt)
            except InferenceError as error:
                reviews.append(dict(task=task,error=error.code))
                continue
            vid=f'recount-{index}'
            obs=[dict(view_id=vid,source_id=i.id,label=i.label,confidence=i.confidence,
                      bbox=project(i.bbox,region,image.size),crop_bbox=i.bbox,
                      crop_boundary_contact=min(i.bbox[:2])<=.01 or max(i.bbox[2:])>=.99)
                 for i in items if i.bbox and (not config.inventory_focus or canonical(i.label,config.aliases)=='bottle')]
            extra=dict(view_id=vid,region_px=region,observations=obs,metadata=response,
                       input_sha256=hashlib.sha256(crop.read_bytes()).hexdigest())
            (Path(folder)/f'{vid}-response.json').write_text(json.dumps(extra,ensure_ascii=False))
            # A repeat of a tile is not a new camera view. Replace its observations
            # for this comparison, retaining both raw responses and disagreement.
            original=next(v for v in views if v['view_id']==task['view'])
            candidate=list(views)
            candidate[views.index(original)]={**extra,'view_id':original['view_id'],
                'observations':[{**o,'view_id':original['view_id']} for o in obs]}
            after=next((row['gap'] for row in discrepancies(candidate,image.size,config.aliases)
                        if row['view']==task['view']),0)
            # A tie contributes no new count evidence. Keep the original locations.
            accepted=after < task['gap']
            if accepted:
                views=candidate
            reviews.append(dict(task=task,proposed_gap=after,accepted=accepted,
                                retained_gap=after if accepted else task['gap'],response_ref=f'{vid}-response.json',
                                repeat_counts=dict(Counter(canonical(o['label'],config.aliases) for o in obs))))
        unresolved=discrepancies(views,image.size,config.aliases)
    items,groups,conflicts=merge_observations(views,config)
    return items,dict(initial=meta, ranked=ranked, reviews=reviews, unresolved=unresolved,
                      groups=groups,conflicts=conflicts,stages={
                          'global':next((len(v['observations']) for v in meta['views'] if v['view_id']=='view-0'),None),
                          'fixed_views':len(initial),'adaptive':len(items)})
