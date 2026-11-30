"""Evaluate generic and receipt A on a deterministic public validation subset."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

from desklens.exam_run import run_photo
from desklens.metrics import detection
from desklens.schema import Instance


def select(path):
    groups=defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row['LabelName']=='/m/04dr76w':
                groups[row['ImageID']].append(row)
    single,multiple=[],[]
    for image,rows in sorted(groups.items()):
        if any(r['IsGroupOf']=='1' or r['IsDepiction']=='1' for r in rows):
            continue
        boxes=[[float(r[c]) for c in ('XMin','YMin','XMax','YMax')] for r in rows]
        (single if len(rows)==1 else multiple).append((image,boxes))
    return single[:2]+multiple[:2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/openimages-receiving'))
    parser.add_argument('--output',type=Path,default=Path('results/bottle-openimages.json'))
    args=parser.parse_args()
    args.root.mkdir(exist_ok=True,parents=True)
    annotations=args.root/'validation.csv'
    if not annotations.exists():
        urlretrieve('https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv',annotations)
    results=[]
    for image,boxes in select(annotations):
        path=args.root/(image+'.jpg')
        if not path.exists():
            urlretrieve(f'https://open-images-dataset.s3.amazonaws.com/validation/{image}.jpg',path)
        truth=[Instance(id=str(i),label='bottle',bbox=b) for i,b in enumerate(boxes)]
        row=dict(image=image,truth=boxes,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),runs={})
        for version,expected in [('generic',None),('specialized',0)]:
            directory,record=run_photo(path,'A',False,args.root/'runs',expected=expected)
            branch=record['branches']['A']
            if branch['status']!='succeeded':
                raise RuntimeError(branch)
            instances=[Instance.model_validate(i) for i in branch['instances'] if i['label']=='bottle']
            row['runs'][version]=dict(run=directory.name,seconds=branch['metadata']['latency_seconds'],
                boxes=[i.bbox for i in instances],metrics=detection(instances,truth,{}))
        results.append(row)
        args.output.write_text(json.dumps(results,indent=2)+'\n')
        print(image,flush=True)


if __name__=='__main__':
    main()
