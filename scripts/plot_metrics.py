"""Render only the measured values in an evaluation CSV."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser()
parser.add_argument('directory')
args=parser.parse_args()
root=Path(args.directory)
rows=list(csv.DictReader((root/'threshold_curve.csv').open()))
for metric in ('precision','recall','f1'):
    plt.plot([float(r['threshold']) for r in rows],[float(r[metric]) if r[metric] else float('nan') for r in rows],marker='o',label=metric)
plt.xlabel('Alignment acceptance threshold')
plt.ylabel('Score')
raw=[json.loads(line) for line in (root/'raw.jsonl').read_text(encoding='utf-8').splitlines()]
constructed=all(row['A']['metadata'].get('source')=='constructed_algorithm_fixture' for row in raw)
plt.title('Algorithm fixtures only' if constructed else 'Labelled prediction evaluation')
plt.ylim(0,1.05)
plt.legend()
plt.tight_layout()
plt.savefig(root/'threshold_curve.png',dpi=160)
