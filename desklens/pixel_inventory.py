"""Independent local inventory from visible mask support."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def clipped_laptop_parts(item, prior, threshold):
    """Screen and base may get disjoint masks at the same frame boundary."""
    if item['label'] != 'laptop' or prior['label'] != 'laptop':
        return False
    a,b=item['bbox'],prior['bbox']
    shared_edge=any((max(a[i],b[i]) <= .02 if i<2 else min(a[i],b[i]) >= .98)
                    for i in range(4))
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    areas=[(r[2]-r[0])*(r[3]-r[1]) for r in (a,b)]
    return shared_edge and intersection/min(areas) >= threshold and intersection/max(areas) >= .4


def allocate(instances, size, config, folder):
    """Greedy duplicate rejection followed by exclusive per-pixel assignment."""
    masks = {item['id']: np.asarray(Image.open(item['mask_path']).convert('L')) > 0
             for item in instances}
    owner = np.zeros(size[::-1], dtype=np.int32)
    best = np.zeros(size[::-1], dtype=np.float32)
    kept, edges, decisions = [], [], []
    for item in sorted(instances, key=lambda x: -x['confidence']):
        mask = masks[item['id']]
        duplicate = None
        for prior in kept:
            other = masks[prior['id']]
            overlap = int(np.count_nonzero(mask & other))
            parts=clipped_laptop_parts(item,prior,config.laptop_part_containment)
            if not overlap and not parts:
                continue
            area, other_area = int(mask.sum()), int(other.sum())
            jaccard = overlap / max(1, area + other_area - overlap)
            exclusive = [1-overlap/max(1,area), 1-overlap/max(1,other_area)]
            same = (item['label'] == prior['label'] and jaccard >= config.duplicate_mask_iou
                    and max(exclusive) <= config.max_exclusive_fraction) or parts
            edges.append(dict(pair=[item['id'], prior['id']], mask_iou=jaccard,
                              exclusive=exclusive, laptop_part=parts, duplicate=same))
            if same:
                duplicate = prior['id']
                break
        if duplicate is not None:
            decisions.append(dict(id=item['id'], status='duplicate', retained_id=duplicate))
            continue
        kept.append(item)
        depth = distance_transform_edt(np.pad(mask, 1))[1:-1,1:-1]
        score = item['confidence'] * (1 + depth / max(1, depth.max()))
        take = mask & ((owner == 0) | (score > best))
        owner[take], best[take] = len(kept), score[take]
    np.save(Path(folder)/'pixel-owner.npy', owner, allow_pickle=False)
    for index, item in enumerate(kept, 1):
        owned = int(np.count_nonzero(owner == index))
        area = int(masks[item['id']].sum())
        fraction = owned / max(1, area)
        decisions.append(dict(id=item['id'], owner_index=index, owned_pixels=owned,
                              mask_pixels=area, owned_fraction=fraction,
                              status='supported' if fraction >= config.min_owned_fraction else 'uncertain'))
    return kept, dict(edges=edges, decisions=decisions, owner_ref='pixel-owner.npy',
                      stages={'detector':len(instances), 'with_sam':len(masks),
                              'deduplicated':len(kept),'owned_supported':sum(
                                  d['status']=='supported' for d in decisions)})
