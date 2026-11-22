"""Reproduce the scoring counterexample without running any vision model."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from desklens.algorithms import assign, iou
from desklens.metrics import MATCHING_PROTOCOL, detection
from desklens.schema import Instance


def main():
    """Write a traceable contract-fixture report to the requested JSON path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    predictions = [Instance(id=f'p{i}', label='cup', bbox=(x, .1, x+.3, .4))
                   for i, x in enumerate((.2, .29, .38))]
    truth = [Instance(id=f't{i}', label='cup', bbox=(x, .1, x+.3, .4))
             for i, x in enumerate((.11, .2, .29))]
    matrix = np.array([[iou(p.bbox, t.bbox) for t in truth] for p in predictions])
    fixture = {'predictions': [p.model_dump() for p in predictions],
               'truth': [t.model_dump() for t in truth]}
    result = {'run_kind': 'contract_fixture', 'inference_executed': False,
              'matching_protocol': MATCHING_PROTOCOL, 'iou_threshold': .5,
              'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'fixture': fixture, 'iou_matrix': matrix.tolist(),
              'fixture_sha256': hashlib.sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest(),
              'legacy_tp': len(assign(matrix, .5, 0)),
              'corrected': detection(predictions, truth, {})}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'legacy_tp': result['legacy_tp'], 'corrected_tp': result['corrected']['tp'],
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
