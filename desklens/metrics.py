"""Evaluation requires instance-level ground truth. Undefined ratios are null."""
import numpy as np
from .algorithms import iou, canonical, assign


def ratio(numerator, denominator):
    return numerator/denominator if denominator else None


def detection(predictions, truth, aliases, threshold=.5):
    matrix = np.zeros((len(predictions),len(truth)))
    for i,prediction in enumerate(predictions):
        for j,target in enumerate(truth):
            if canonical(prediction.label,aliases)==canonical(target.label,aliases):
                matrix[i,j] = iou(prediction.bbox,target.bbox) or 0
    matches = assign(matrix,threshold,0)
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
