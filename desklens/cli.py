import argparse
import json
from .config import load_config
from .service import Service


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--station',default='desk')
    parser.add_argument('--config',default='config/default.yaml')
    parser.add_argument('--captured-at',help='Capture timestamp as ISO 8601 with timezone')
    parser.add_argument('--cloud',action='store_true')
    parser.add_argument('--output',default='data/v2')
    args=parser.parse_args()
    try:
        result = Service(load_config(args.config),args.output).scan(
            args.image,args.station,args.captured_at,allow_cloud=args.cloud)
    except (OSError, ValueError) as error:
        parser.exit(2, f'INVALID_INPUT: {error}\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 1 if result['status'] == 'failed' else 0

if __name__=='__main__':
    raise SystemExit(main())
