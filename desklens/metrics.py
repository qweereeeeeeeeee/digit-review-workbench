"""Evaluation requires instance-level ground truth. Undefined ratios are null."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .algorithms import iou, canonical


MATCHING_PROTOCOL = 'class_iou_max_cardinality_then_iou_v1'


def evaluation_assignment(matrix, threshold=.5):
    """Match as many eligible pairs as possible, then maximize total IoU.

    Args:
        matrix: Finite two-dimensional IoU array with values in [0, 1].
        threshold: Inclusive IoU threshold, strictly greater than zero.

    Returns:
        List of dictionaries containing left/right indices and original IoU.

    Raises:
        ValueError: If the matrix or threshold violates the scoring contract.

    A bonus K+1 per valid edge dominates every possible IoU-sum difference,
    where K=min(rows, columns). Zero-reward dummy columns allow unmatched
    predictions. This objective is for evaluation, not evidence gating, AP,
    HOTA, or CLEAR tracking metrics.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)) or np.any((matrix < 0) | (matrix > 1)):
        raise ValueError('IoU matrix must be finite, two-dimensional and within [0, 1]')
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('IoU threshold must be in (0, 1]')
    rows, cols = matrix.shape
    if not rows or not cols:
        return []
    valid = matrix >= threshold
    reward = np.zeros((rows, cols + rows))
    reward[:, :cols] = np.where(valid, min(rows, cols) + 1 + matrix, -1)
    left, right = linear_sum_assignment(-reward)
    return [{'left': int(i), 'right': int(j), 'score': float(matrix[i, j])}
            for i, j in zip(left, right) if j < cols and valid[i, j]]


def ratio(numerator, denominator):
    return numerator/denominator if denominator else None


def detection(predictions, truth, aliases, threshold=.5):
    matrix = np.zeros((len(predictions),len(truth)))
    for i,prediction in enumerate(predictions):
        for j,target in enumerate(truth):
            if canonical(prediction.label,aliases)==canonical(target.label,aliases):
                matrix[i,j] = iou(prediction.bbox,target.bbox) or 0
    matches = evaluation_assignment(matrix,threshold)
    tp,fp,fn = len(matches),len(predictions)-len(matches),len(truth)-len(matches)
    return {'tp':tp,'fp':fp,'fn':fn,'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),
            'f1':ratio(2*tp,2*tp+fp+fn),'mean_matched_iou':ratio(sum(m['score'] for m in matches),tp),
            'matched_ids':[(predictions[m['left']].id,truth[m['right']].id) for m in matches]}


def hallucination(decisions, hallucinated_ids, all_ids):
    expected,universe = set(hallucinated_ids),set(all_ids)
    if not expected <= universe:
        raise ValueError('Hallucination labels must reference generated instance ids')
    rejected = {d['id'] for d in decisions if d['status']!='supported'}
    return {'hallucination_rate':ratio(len(expected),len(universe)),
            'hallucination_detection_rate':ratio(len(rejected & expected),len(expected)),
            'false_filter_rate':ratio(len(rejected-expected),len(universe-expected)),
            'retained_hallucination_rate':ratio(len(expected-rejected),len(universe-rejected))}
