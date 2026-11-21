import argparse
import json
from .config import load_config
from .service import Service


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--station',default='desk')
    parser.add_argument('--config',default='config/default.yaml')
    parser.add_argument('--cloud',action='store_true')
    parser.add_argument('--output',default='data/v2')
    args=parser.parse_args()
    print(json.dumps(Service(load_config(args.config),args.output).scan(args.image,args.station,allow_cloud=args.cloud),ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
