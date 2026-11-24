"""Persist a real full-image and optional ROI trial; cloud requires consent flag."""
import argparse
import json
import subprocess
from pathlib import Path
from desklens.config import load_config
from desklens.service import Service
from desklens.regions import RegionRequest, recognize_region


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--roi',type=float,nargs=4)
    parser.add_argument('--cloud',action='store_true')
    args=parser.parse_args()
    if not args.cloud:
        parser.error('This trial sends images and crops to the configured API; --cloud is required')
    config=load_config()
    config.multiview.enabled=True
    config.runtime.timeout_seconds=max(config.runtime.timeout_seconds,config.multiview.budget_seconds+30)
    args.output.mkdir(parents=True,exist_ok=True)
    service=Service(config,args.output/'full')
    full=service.scan(args.image,'authorized-development-trial',None,allow_cloud=True)
    roi=None
    if args.roi:
        roi=recognize_region(args.image,RegionRequest(bbox=args.roi,backend='cloud',allow_cloud=True,verify=True),
                             service.runtime,args.output/'regions')
    result={'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'config':config.model_dump(),'image':str(args.image),'full_run_id':full['run_id'],
            'full_status':full['status'],'full_seconds':full['end_to_end_seconds'],
            'roi':roi,'formal_accuracy':None,'dataset_role':'development_not_holdout'}
    (args.output/'trial.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(args.output),'full_status':full['status'],
                      'roi_status':roi.get('consensus',{}).get('status') if roi else None}))


if __name__=='__main__':
    main()
