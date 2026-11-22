"""Scoring regressions use constructed data, never model-performance evidence."""
from itertools import product

import numpy as np
import pytest

from desklens.analysis import confusion
from desklens.metrics import detection, evaluation_assignment
from desklens.schema import Instance


def crowded_boxes():
    """Return a chain with three feasible matches but two perfect overlaps."""
    def boxes(prefix, offsets):
        return [Instance(id=f'{prefix}{i}', label='cup', bbox=(x, .1, x + .3, .4))
                for i, x in enumerate(offsets)]
    return boxes('p', (.2, .29, .38)), boxes('t', (.11, .2, .29))


def test_crowded_detection_preserves_all_eligible_pairs():
    predictions, truth = crowded_boxes()
    result = detection(predictions, truth, {})
    assert (result['tp'], result['fp'], result['fn']) == (3, 0, 0)
    assert result['matched_ids'] == [('p0', 't0'), ('p1', 't1'), ('p2', 't2')]
    assert confusion(predictions, truth, {}) == [['cup', 'cup']] * 3


def test_assignment_agrees_with_exhaustive_lexicographic_oracle():
    rng = np.random.default_rng(20261122)
    for rows, cols in ((1, 3), (3, 1), (3, 3), (4, 3)):
        for _ in range(25):
            matrix = rng.choice([0., .49, .5, .7, 1.], size=(rows, cols))
            best = (0, 0.)
            for choices in product(range(-1, cols), repeat=rows):
                used = [c for c in choices if c >= 0]
                if len(used) != len(set(used)):
                    continue
                if any(c >= 0 and matrix[r, c] < .5 for r, c in enumerate(choices)):
                    continue
                score = (len(used), sum(matrix[r, c] for r, c in enumerate(choices) if c >= 0))
                best = max(best, score)
            actual = evaluation_assignment(matrix)
            assert len(actual) == best[0]
            assert sum(m['score'] for m in actual) == pytest.approx(best[1])


def test_threshold_is_inclusive_and_missing_or_wrong_class_never_matches():
    assert len(evaluation_assignment(np.array([[.5]]))) == 1
    assert evaluation_assignment(np.array([[.499999]])) == []
    predictions = [Instance(id='p', label='keyboard', bbox=(.1, .1, .4, .4))]
    truth = [Instance(id='t', label='cup', bbox=(.1, .1, .4, .4))]
    assert detection(predictions, truth, {})['tp'] == 0
    assert detection([Instance(id='p', label='cup')], truth, {})['tp'] == 0


def test_empty_rectangular_assignment():
    assert evaluation_assignment(np.zeros((0, 3))) == []
    assert evaluation_assignment(np.zeros((3, 0))) == []
    assert evaluation_assignment(np.zeros((2, 3))) == []


def test_invalid_scoring_contract_is_rejected():
    for matrix in (np.array([.5]), np.array([[np.nan]]), np.array([[1.1]]), np.array([[-.1]])):
        with pytest.raises(ValueError):
            evaluation_assignment(matrix)
    for threshold in (0, -1, 1.1, float('nan')):
        with pytest.raises(ValueError):
            evaluation_assignment(np.array([[.5]]), threshold)
