"""Run the independent exam branches from a single normalized JPEG."""
import argparse
from pathlib import Path
from desklens.exam_run import run_photo


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo',type=Path)
    parser.add_argument('--branch',choices=['A','B','both'],default='A')
    parser.add_argument('--cloud',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('data/recognition-upgrade/exam'))
    parser.add_argument('--expected',type=int,help='Receipt bottle count; applied after inference')
    args=parser.parse_args()
    if args.branch!='A' and not args.cloud:
        parser.error('B requires --cloud to send this photo and crops to the configured API')
    directory,record=run_photo(args.photo,args.branch,args.cloud,args.output,expected=args.expected)
    print(directory, {k:v['status'] for k,v in record['branches'].items()},flush=True)
    return int(any(v['status']=='failed' for v in record['branches'].values()))


if __name__=='__main__':
    raise SystemExit(main())
