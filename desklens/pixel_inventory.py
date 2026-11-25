"""Independent local inventory from visible mask support."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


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
            if not overlap:
                continue
            area, other_area = int(mask.sum()), int(other.sum())
            jaccard = overlap / (area + other_area - overlap)
            exclusive = [1-overlap/area, 1-overlap/other_area]
            same = (item['label'] == prior['label'] and jaccard >= config.duplicate_mask_iou
                    and max(exclusive) <= config.max_exclusive_fraction)
            edges.append(dict(pair=[item['id'], prior['id']], mask_iou=jaccard,
                              exclusive=exclusive, duplicate=same))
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
