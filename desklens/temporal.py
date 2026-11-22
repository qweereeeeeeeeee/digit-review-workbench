"""Associate snapshots and build an evidence-backed audit graph."""
import math
from datetime import datetime

import numpy as np

from .algorithms import semantic, distance, weighted, assign


def shape_similarity(a, b):
    if not a or not b or len(a) != len(b):
        return None
    norm = math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
    return max(0, sum(x*y for x, y in zip(a, b))/norm) if norm else None


def audit(before, after, config, before_coords=None, after_coords=None,
          confirmed_added=(), confirmed_removed=(), exact_labels=False):
    if before.station != after.station:
        raise ValueError('Frames must belong to the same station')
    start, end = datetime.fromisoformat(before.timestamp), datetime.fromisoformat(after.timestamp)
    if start.tzinfo is None or end.tzinfo is None or end <= start:
        raise ValueError('Timestamps must be timezone-aware and increasing')
    cfg = config.temporal
    calibrated = bool(before_coords and after_coords and
                      before_coords['mode'] == after_coords['mode'] == 'station_plane' and
                      before_coords.get('reference_points') == after_coords.get('reference_points'))
    unit = before_coords['unit'] if calibrated else 'image_diagonal'
    diagonal = 1
    if calibrated:
        left, top, right, bottom = before_coords['bounds']
        diagonal = math.hypot(right-left, bottom-top)

    def position(a, b):
        if not calibrated:
            return distance(a.bbox, b.bbox)
        previous = before_coords['points'].get(a.id)
        current = after_coords['points'].get(b.id)
        return math.dist(previous, current) if previous and current else None

    matrix = np.zeros((len(before.instances), len(after.instances)))
    for i, a in enumerate(before.instances):
        for j, b in enumerate(after.instances):
            if exact_labels and a.label != b.label:
                continue
            displacement = position(a, b)
            matrix[i,j] = weighted([
                (semantic(a.label, b.label, config.aliases), cfg.semantic_weight),
                (shape_similarity(a.shape, b.shape), cfg.shape_weight),
                (math.exp(-displacement/diagonal/cfg.distance_scale)
                 if displacement is not None else None, cfg.spatial_weight),
            ])
    matches = assign(matrix, cfg.threshold, config.alignment.ambiguity_margin)
    events = []
    for match in matches:
        a, b = before.instances[match['left']], after.instances[match['right']]
        displacement = position(a, b)
        if match['ambiguous'] or displacement is None:
            kind = 'review_required'
            reason = 'AMBIGUOUS_ASSOCIATION' if match['ambiguous'] else 'POSITION_UNAVAILABLE'
        else:
            kind = 'moved' if displacement/diagonal > cfg.movement_threshold else 'unchanged'
            reason = 'MOVEMENT_THRESHOLD'
        events.append({'before_id': a.id, 'after_id': b.id, 'event': kind, 'reason': reason,
                       'distance': displacement, 'unit': unit, 'association_score': match['score'],
                       'margin': match['margin']})
    previous = {a.id for i,a in enumerate(before.instances) if i not in {m['left'] for m in matches}}
    current = {b.id for j,b in enumerate(after.instances) if j not in {m['right'] for m in matches}}
    if not set(confirmed_added) <= current or not set(confirmed_removed) <= previous:
        raise ValueError('Manual confirmations must refer to unmatched instances')
    for field, ids, confirmed, name in [('before_id', previous, confirmed_removed, 'removed'),
                                         ('after_id', current, confirmed_added, 'added')]:
        for key in sorted(ids):
            is_confirmed = key in confirmed
            events.append({field: key, 'event': name if is_confirmed else 'review_required',
                           'reason': 'MANUAL_CONFIRMATION' if is_confirmed else name.upper()+'_CANDIDATE',
                           'distance': None, 'unit': unit, 'association_score': None})
    return {'station':before.station,'before':before.timestamp,'after':after.timestamp,
            'coordinate_mode':'station_plane' if calibrated else 'normalized_image',
            'warnings': ['INCOMPATIBLE_PLANE_CALIBRATION'] if not calibrated and
                any(c and c['mode']=='station_plane' for c in (before_coords,after_coords)) else [],
            'events':events,'matrix':matrix.tolist(),'score_interpretation':'uncalibrated association score'}


def audit_graph(station, before_id, after_id, before, after, events, audit_id):
    """Build typed nodes and edges scoped by snapshot and audit identity."""
    station_key = 'station:'+station
    nodes = [{'id': station_key,'type':'station'}]
    edges = []
    for key, instances in [(before_id,before),(after_id,after)]:
        snapshot = 'snapshot:'+key
        nodes.append({'id':snapshot,'type':'snapshot'})
        edges.append({'source':snapshot,'target':station_key,'type':'belongs_to'})
        for instance in instances:
            entity = snapshot+':instance:'+instance.id
            nodes.append({'id':entity,'type':'instance','label':instance.label})
            edges.append({'source':snapshot,'target':entity,'type':'observed'})
    for idx, change in enumerate(events):
        event_key = f'audit:{audit_id}:event:{idx}'
        nodes.append({'id':event_key,'type':'event','event':change['event']})
        ends = {}
        for field, key in [('before_id',before_id),('after_id',after_id)]:
            if field in change:
                ends[field] = 'snapshot:'+key+':instance:'+change[field]
                edges.append({'source':event_key,'target':ends[field],'type':field})
        if change['event'] in ('moved','unchanged'):
            edges.append({'source':ends['before_id'],'target':ends['after_id'],'type':'associated'})
    return {'nodes':nodes,'edges':edges}
