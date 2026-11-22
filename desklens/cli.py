import argparse
import json
from pathlib import Path
from pydantic import TypeAdapter, FiniteFloat
from .config import load_config
from .service import Service


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--station',default='desk')
    parser.add_argument('--config',default='config/default.yaml')
    parser.add_argument('--captured-at',help='Capture timestamp as ISO 8601 with timezone')
    parser.add_argument('--observed-references',type=Path,help='JSON array of normalized image reference points')
    parser.add_argument('--cloud',action='store_true')
    parser.add_argument('--enhanced',action='store_true',help='Global and overlapping cloud views; requires --cloud')
    parser.add_argument('--output',default='data/v2')
    args=parser.parse_args()
    if args.enhanced and not args.cloud:
        parser.error('--enhanced requires --cloud authorization')
    try:
        observed = None
        if args.observed_references:
            adapter = TypeAdapter(list[tuple[FiniteFloat, FiniteFloat]])
            observed = adapter.validate_json(args.observed_references.read_bytes())
        config = load_config(args.config)
        if args.enhanced:
            config.multiview.enabled = True
            config.runtime.timeout_seconds = max(config.runtime.timeout_seconds, config.multiview.budget_seconds+30)
        result = Service(config,args.output).scan(
            args.image,args.station,args.captured_at,allow_cloud=args.cloud,observed_reference_points=observed)
    except (OSError, ValueError) as error:
        parser.exit(2, f'INVALID_INPUT: {error}\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 1 if result['status'] == 'failed' else 0

if __name__=='__main__':
    raise SystemExit(main())
