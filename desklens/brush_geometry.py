"""Propose a vented paddle brush from a dot lattice plus an attached handle."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .algorithms import iou
from .schema import Instance


def lattice_heads(image, minimum):
    scale = min(1., 800 / max(image.size))
    gray = cv2.cvtColor(cv2.resize(np.asarray(image), None, fx=scale, fy=scale), cv2.COLOR_RGB2GRAY)
    response = cv2.subtract(cv2.GaussianBlur(gray,(0,0),4), gray)
    contours = cv2.findContours((response>24).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    centers, diameters = [], []
    for contour in contours:
        area=cv2.contourArea(contour)
        perimeter=cv2.arcLength(contour,True)
        x,y,w,h=cv2.boundingRect(contour)
        if 3<area<95 and .46<w/h<2.2 and perimeter and 4*np.pi*area/perimeter**2>.52:
            centers.append((x+w/2,y+h/2))
            diameters.append(area**.5)
    if len(centers)<minimum:
        return []
    centers=np.array(centers)
    sizes=np.array(diameters)
    pairs=cKDTree(centers).query_pairs(24,output_type='ndarray')
    left,right=pairs.T
    distance=np.linalg.norm(centers[left]-centers[right],axis=1)/((sizes[left]+sizes[right])/2)
    ratio=sizes[left]/sizes[right]
    keep=(ratio>.48)&(ratio<2.1)&(distance>1.25)&(distance<4)
    graph=coo_matrix((np.ones(keep.sum()),(left[keep],right[keep])),shape=(len(centers),len(centers)))
    _,group=connected_components(graph,directed=False)
    heads=[]
    for label in np.flatnonzero(np.bincount(group)>=minimum):
        points=centers[group==label]
        short,long=sorted(cv2.minAreaRect(points.astype('float32'))[1])
        if short and 1.1<long/short<4.5:
            heads.append(points/scale)
    return sorted(heads,key=len,reverse=True)


def recover(image, instances, config, folder):
    from ultralytics import SAM
    heads=lattice_heads(image,config.brush_min_dots)
    records=[]
    if not heads:
        return instances,records
    sam=SAM(config.runtime.sam_model)
    for index,points in enumerate(heads[:3]):
        center=points.mean(axis=0)
        _,axes=np.linalg.eigh(np.cov(points.T))
        length,width=np.ptp(points@axes[:,-1]),np.ptp(points@axes[:,0])
        boxes=[]
        for sign in (-1,1):
            end=center+sign*2.45*length*axes[:,-1]
            boxes.append(np.clip([*np.minimum(points.min(axis=0)-width*.25,end-width*.18),
                                  *np.maximum(points.max(axis=0)+width*.25,end+width*.18)],
                                 0,[*image.size,*image.size]).tolist())
        masks=sam.predict(image,bboxes=boxes,verbose=False)[0].masks
        if masks is None:
            continue
        candidates=[]
        for mask in masks.data:
            binary=cv2.resize(mask.cpu().numpy().astype('uint8'),image.size,interpolation=cv2.INTER_NEAREST)
            y,x=np.nonzero(binary)
            if not len(x):
                continue
            # A pad alone has no sufficiently extended narrow handle. A nearby
            # object alone does not cover the perforated head.
            support=cv2.dilate(binary,np.ones((7,7),np.uint8))[points[:,1].astype(int),points[:,0].astype(int)].mean()
            offsets=np.column_stack((x,y))-center
            longitudinal=offsets@axes[:,-1]
            distal=np.abs(longitudinal)>length*.85
            if support<.72 or distal.sum()<width or not .12<np.ptp((offsets[distal]@axes[:,0]))/width<1.65:
                continue
            bbox=(x.min()/image.width,y.min()/image.height,(x.max()+1)/image.width,(y.max()+1)/image.height)
            candidates.append((float(support),bbox,binary))
        records.append(dict(dot_count=len(points),tested_boxes=boxes,validated_masks=len(candidates)))
        if candidates:
            support,bbox,binary=max(candidates,key=lambda entry:entry[0])
            if any(i.label=='hairbrush' and iou(i.bbox,bbox)>=.45 for i in instances):
                continue
            path=Path(folder)/f'brush-{index}.png'
            Image.fromarray(binary*255).save(path)
            instances.append(Instance(id=f'brush-{index}',label='hairbrush',bbox=bbox,
                                      confidence=support,mask_path=str(path)))
    return instances,records
