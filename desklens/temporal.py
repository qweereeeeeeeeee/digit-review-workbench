"""Pairwise association for a fixed camera, without a tracking dependency."""
import math
from datetime import datetime
import numpy as np
from .algorithms import semantic, distance, weighted, assign


def shape_similarity(a, b):
    if not a or not b or len(a) != len(b):
        return None
    norm = math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
    return max(0, sum(x*y for x,y in zip(a,b))/norm) if norm else None


def audit(before, after, config):
    if before.station != after.station:
        raise ValueError('Frames must belong to the same station')
    start, end = datetime.fromisoformat(before.timestamp), datetime.fromisoformat(after.timestamp)
    if start.tzinfo is None or end.tzinfo is None or end <= start:
        raise ValueError('Timestamps must be timezone-aware and increasing')
    cfg = config.temporal
    matrix = np.zeros((len(before.instances),len(after.instances)))
    for i,a in enumerate(before.instances):
        for j,b in enumerate(after.instances):
            d = distance(a.bbox,b.bbox)
            matrix[i,j] = weighted([(semantic(a.label,b.label,config.aliases),cfg.semantic_weight),
                (shape_similarity(a.shape,b.shape),cfg.shape_weight),
                (math.exp(-d/cfg.distance_scale) if d is not None else None,cfg.spatial_weight)])
    matches = assign(matrix,cfg.threshold,config.alignment.ambiguity_margin)
    events = []
    for match in matches:
        a,b = before.instances[match['left']],after.instances[match['right']]
        d = distance(a.bbox,b.bbox)
        event = 'uncertain' if match['ambiguous'] or d is None else 'moved' if d > cfg.movement_threshold else 'stable'
        events.append({'before_id':a.id,'after_id':b.id,'event':event,'distance':d,
                       'association_score':match['score'],'margin':match['margin']})
    seen_before,seen_after = {m['left'] for m in matches},{m['right'] for m in matches}
    events.extend({'before_id':a.id,'event':'missing_candidate','association_score':None}
                  for i,a in enumerate(before.instances) if i not in seen_before)
    events.extend({'after_id':b.id,'event':'added_candidate','association_score':None}
                  for j,b in enumerate(after.instances) if j not in seen_after)
    return {'station':before.station,'before':before.timestamp,'after':after.timestamp,
            'events':events,'matrix':matrix.tolist(),'score_interpretation':'uncalibrated association score'}
