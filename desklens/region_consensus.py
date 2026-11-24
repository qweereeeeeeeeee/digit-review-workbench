"""ROI-conditioned, one-to-one multi-view evidence with explicit abstention."""
import numpy as np
from .algorithms import assign, iou, spatially_gated_semantic


def target_score(box, selection):
    """Measure ROI relevance using IoU and candidate-area containment."""
    intersection = max(0,min(box[2],selection[2])-max(box[0],selection[0])) * max(0,min(box[3],selection[3])-max(box[1],selection[1]))
    area = (box[2]-box[0])*(box[3]-box[1])
    return .5*iou(box,selection)+.5*intersection/area


def decide(primary, foreground, selection, config, mask_ok=True, variant='full'):
    """Associate independent view predictions and abstain on conflicting evidence.

    Args:
        primary: Tight-view predictions with original-image bbox_xyxy_norm.
        foreground: Masked-context predictions in the same coordinate system.
        selection: Human ROI in original-image normalized coordinates.
        config: Validated settings, including aliases and thresholds.
        mask_ok: Whether segmentation passed geometric sanity checks.
        variant: full, no_mask_gate, no_consensus or no_margin for replay.

    Returns:
        Decision, pair matrices, per-candidate evidence and selected ID or null.
    """
    cfg=config.region
    matrix=np.zeros((len(primary),len(foreground)))
    semantics=matrix.copy(); overlaps=matrix.copy()
    for i,a in enumerate(primary):
        for j,b in enumerate(foreground):
            overlaps[i,j]=iou(a['bbox_xyxy_norm'],b['bbox_xyxy_norm'])
            semantics[i,j]=spatially_gated_semantic(a['label'],b['label'],overlaps[i,j],config)
            if semantics[i,j]>=cfg.semantic_threshold and overlaps[i,j]>=cfg.spatial_threshold:
                matrix[i,j]=.5*semantics[i,j]+.5*overlaps[i,j]
    matches=assign(matrix,cfg.match_threshold,0 if variant=='no_margin' else cfg.ambiguity_margin)
    matched={m['left']:m for m in matches}
    evidence=[]
    for i,item in enumerate(primary):
        match=matched.get(i)
        relevance=target_score(item['bbox_xyxy_norm'],selection)
        conflicts=[j for j in range(len(foreground)) if overlaps[i,j]>=cfg.spatial_threshold and semantics[i,j]<cfg.semantic_threshold]
        reasons=[]
        if relevance<cfg.target_threshold: reasons.append('OUTSIDE_TARGET')
        if not mask_ok and variant!='no_mask_gate': reasons.append('MASK_UNRELIABLE')
        if variant!='no_consensus':
            if not match: reasons.append('NO_CROSS_VIEW_MATCH')
            elif match['ambiguous']: reasons.append('PAIR_AMBIGUITY')
            if conflicts: reasons.append('LABEL_CONFLICT')
        evidence.append({'instance_id':item['instance_id'],'target_score':relevance,
                         'pair':match,'conflicting_foreground_indices':conflicts,
                         'reasons':reasons,'eligible':not reasons})
    ranked=sorted((e for e in evidence if e['eligible']),key=lambda e:e['target_score'],reverse=True)
    selected=ranked[0] if ranked else None
    target_gap=ranked[0]['target_score']-ranked[1]['target_score'] if len(ranked)>1 else None
    if variant!='no_margin' and target_gap is not None and target_gap<cfg.ambiguity_margin:
        selected=None
    return {'protocol':'roi_foreground_consensus_v1','variant':variant,
            'status':'consistent' if selected else 'needs_review',
            'selected_instance_id':selected['instance_id'] if selected else None,
            'target_margin':target_gap,'matrix':matrix.tolist(),'semantic_matrix':semantics.tolist(),
            'iou_matrix':overlaps.tolist(),'matches':matches,'candidates':evidence,
            'mask_usable':mask_ok,'notice':'Consistency is not ground truth or calibrated confidence.'}
