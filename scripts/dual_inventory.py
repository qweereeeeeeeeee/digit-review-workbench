"""Run the independent exam branches from a single normalized JPEG."""
import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4
from desklens.config import load_config
from desklens.perception import normalize
from desklens.runtime import Runtime, InferenceError


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo',type=Path)
    parser.add_argument('--branch',choices=['A','B','both'],default='A')
    parser.add_argument('--cloud',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('data/recognition-upgrade/exam'))
    args=parser.parse_args()
    if args.branch!='A' and not args.cloud:
        parser.error('B requires --cloud to send this photo and crops to the configured API')
    cfg=load_config()
    rt=Runtime(cfg)
    directory=args.output/uuid4().hex
    directory.mkdir(parents=True)
    path=directory/'input.jpg'
    normalize(args.photo).save(path)
    record=dict(sample=args.photo.stem,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                config=cfg.model_dump(exclude={'runtime':{'api_extra_body'}}),branches={})
    for key,engine in [('A','A_pixels'),('B','B_recount')]:
        if args.branch not in ('both',key):
            continue
        folder=directory/key
        folder.mkdir()
        try:
            result=rt.run(engine,str(path),str(folder),timeout_seconds=(
                cfg.multiview.budget_seconds+30 if key=='B' else cfg.runtime.timeout_seconds))
            record['branches'][key]=dict(status='succeeded',**result)
        except InferenceError as error:
            record['branches'][key]=dict(status='failed',error=error.code)
        temp=directory/'record.tmp'
        temp.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        temp.replace(directory/'record.json')
    print(directory, {k:v['status'] for k,v in record['branches'].items()},flush=True)
    return int(any(v['status']=='failed' for v in record['branches'].values()))


if __name__=='__main__':
    raise SystemExit(main())
