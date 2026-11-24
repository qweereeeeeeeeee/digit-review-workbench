"""Interpretable similarity and global assignment with explicit abstention."""
import math
import unicodedata
import numpy as np
from scipy.optimize import linear_sum_assignment


def canonical(label, aliases):
    label = unicodedata.normalize('NFKC', label).lower().strip()
    for name, variants in aliases.items():
        if label == name or label in variants:
            return name
    return label


def semantic(a, b, aliases):
    a, b = canonical(a, aliases), canonical(b, aliases)
    if a == b:
        return 1.0
    # Character bigram cosine is deliberately lightweight. Unknown synonyms
    # require abstention rather than pretending this is a pretrained embedding.
    def vector(text):
        from collections import Counter
        return Counter(text[i:i+2] for i in range(max(1, len(text)-1)))
    av, bv = vector(a), vector(b)
    denominator = math.sqrt(sum(v*v for v in av.values()) * sum(v*v for v in bv.values()))
    return sum(v * bv[k] for k, v in av.items()) / denominator if denominator else 0.0


def spatially_gated_semantic(a, b, overlap, config):
    """Allow configured broader labels only with strong same-instance geometry.

    This compatibility score does not assert material or subtype equivalence.
    """
    score = semantic(a, b, config.aliases)
    pair = {canonical(a, config.aliases), canonical(b, config.aliases)}
    for relation in config.label_relations:
        if pair == {canonical(relation.left, config.aliases), canonical(relation.right, config.aliases)} and overlap >= relation.min_iou:
            score = max(score, relation.score)
    return score


def iou(a, b):
    if a is None or b is None:
        return None
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])
    return intersection/(area-intersection)


def distance(a, b):
    if a is None or b is None:
        return None
    return math.hypot((a[0]+a[2]-b[0]-b[2])/2, (a[1]+a[3]-b[1]-b[3])/2)/math.sqrt(2)


def weighted(features):
    available = [(value, weight) for value, weight in features if value is not None and weight > 0]
    total = sum(weight for _, weight in available)
    return sum(value*weight for value, weight in available)/total if total else 0.0


def assign(matrix, threshold, margin):
    rows, cols = matrix.shape
    if not rows or not cols:
        return []
    # Zero-reward dummy columns let every row reject all candidates.
    reward = np.zeros((rows, cols+rows))
    reward[:, :cols] = np.where(matrix >= threshold, matrix, -1)
    r_indices, c_indices = linear_sum_assignment(-reward)
    matches = []
    for row, col in zip(r_indices, c_indices):
        if col >= cols or matrix[row, col] < threshold:
            continue
        competitors = list(np.delete(matrix[row], col)) + list(np.delete(matrix[:, col], row))
        gap = float(matrix[row, col])-max(competitors, default=0)
        matches.append({'left': int(row), 'right': int(col), 'score': float(matrix[row,col]),
                        'margin': gap, 'ambiguous': bool(gap < margin)})
    return matches


def align(left, right, config):
    cfg = config.alignment
    matrix = np.zeros((len(left), len(right)))
    semantic_matrix = matrix.copy()
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            semantic_matrix[i,j] = semantic(a.label, b.label, config.aliases)
            overlap = iou(a.bbox,b.bbox)
            if cfg.semantic_weight and semantic_matrix[i,j] < cfg.min_semantic:
                continue
            if cfg.spatial_weight and overlap is not None and overlap < cfg.min_box_iou:
                continue
            matrix[i,j] = weighted([(semantic_matrix[i,j], cfg.semantic_weight),
                                    (overlap,cfg.spatial_weight)])
    matches = assign(matrix,cfg.threshold,cfg.ambiguity_margin)
    covered_left = {m['left'] for m in matches}
    covered_right = {m['right'] for m in matches}
    return {'matrix': matrix.tolist(), 'semantic_matrix': semantic_matrix.tolist(), 'matches': matches,
            'unmatched_left': [i for i in range(len(left)) if i not in covered_left],
            'unmatched_right': [j for j in range(len(right)) if j not in covered_right],
            'split_candidates': [i for i in range(len(left)) if sum(matrix[i]>=cfg.threshold)>1],
            'merge_candidates': [j for j in range(len(right)) if sum(matrix[:,j]>=cfg.threshold)>1]}
