"""Run a gallery search from the command line."""
import argparse
from pathlib import Path
from desklens.lost_found import search


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('query')
    p.add_argument('photos',type=Path,nargs='+')
    p.add_argument('--branch',choices=['A','B','both'],default='A')
    p.add_argument('--cloud',action='store_true')
    p.add_argument('--output',type=Path,default=Path('data/recognition-upgrade/search'))
    a=p.parse_args()
    folder,r=search([(f.name,f) for f in a.photos],a.query,a.branch,a.cloud,a.output)
    for key,items in r['ranks'].items():
        print(key,[(r['photos'][i['photo']]['name'],i['label'],round(i['score'],3)) for i in items])
    print(folder/'record.json')
    raise SystemExit(int(any(v['status']=='failed' for p in r['photos'] for v in p['branches'].values())))
