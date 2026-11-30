"""Record the live A/B CLI as a side-by-side video, with elapsed wall time."""
import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


def draw(canvas, image, record, elapsed, done, expected=None):
    def text(line, x, y, size=.58):
        cv2.putText(canvas,line,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(227,237,232),1,cv2.LINE_AA)
    text('DeskLens | '+('Bottle receiving check' if expected is not None else 'Workstation handover inventory'),24,40,1)
    text(f'Same input / independent runs    Elapsed: {elapsed:.1f}s    Playback: 4x',24,76)
    for index,(key,title) in enumerate([('A','Local detection + segmentation'),('B','Multimodal inventory + recount')]):
        x=24+632*index
        text(key+'   '+title,x,125,.7)
        scale=min(600/image.shape[1],346/image.shape[0])
        w,h=round(image.shape[1]*scale),round(image.shape[0]*scale)
        scene=cv2.resize(image,(w,h))
        branch=record.get('branches',{}).get(key,{})
        items=branch.get('instances',[])
        for item in items:
            if not item.get('bbox'):
                continue
            l,t,r,b=(np.array(item['bbox'])*[w,h,w,h]).astype(int)
            cv2.rectangle(scene,(l,t),(r,b),(60,215,180),2)
            cv2.putText(scene,item['label'],(l,max(15,t+14)),cv2.FONT_HERSHEY_SIMPLEX,.45,(16,32,28),2)
        canvas[152:152+h,x:x+w]=scene
        state=branch.get('status','waiting for result')
        text(state+'   '+branch.get('error',''),x,530,.68)
        if state=='succeeded':
            text(f"{len(items)} candidates   {branch['metadata']['latency_seconds']:.2f} seconds",x,565)
            words=[f'{k} x{v}' for k,v in Counter(i['label'] for i in items).items()]
            for j in range(0,len(words),3):
                text(' / '.join(words[j:j+3]),x,599+23*(j//3),.52)
    if expected is not None:
        text(f'Manifest: {expected} bottles',24,660)
        receipt=record.get('receipt',{})
        for j,key in enumerate(('A','B')):
            delta=receipt.get('branches',{}).get(key,{}).get('delta')
            if delta is not None:
                text(f'{key} variance: {delta:+d}',370+260*j,660)
    text(('Complete'  if done else 'Running')+'   SHA-256: '+record.get('input_sha256','pending')[:32],24,700)


def main():
    from desklens.perception import normalize
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo',type=Path)
    parser.add_argument('--cloud',action='store_true',required=True,help='Authorize sending this photo and crops for B')
    parser.add_argument('--output',type=Path,default=Path('data/deliverables/DeskLens-live.mp4'))
    parser.add_argument('--expected',type=int)
    args=parser.parse_args()
    folder=args.output.parent/'runs'/uuid4().hex
    folder.mkdir(parents=True)
    image=cv2.cvtColor(np.asarray(normalize(args.photo)),cv2.COLOR_RGB2BGR)
    writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*'mp4v'),8,(1280,720))
    if not writer.isOpened():
        raise RuntimeError('Could not open video encoder')
    start=time.monotonic()
    cmd=[sys.executable,'-m','scripts.dual_inventory',str(args.photo),'--branch','both','--cloud','--output',str(folder)]
    if args.expected is not None:
        cmd.extend(['--expected',str(args.expected)])
    try:
        with subprocess.Popen(cmd) as process:
            while True:
                path=next(folder.glob('*/record.json'),None)
                rec=json.loads(path.read_text()) if path else {}
                done=process.poll() is not None
                frame=np.full((720,1280,3),(39,43,29),np.uint8)
                draw(frame,image,rec,time.monotonic()-start,done,args.expected)
                for _ in range(48 if done else 1):
                    writer.write(frame)
                if done:
                    return process.returncode
                time.sleep(.5)
    finally:
        writer.release()


if __name__=='__main__':
    raise SystemExit(main())
