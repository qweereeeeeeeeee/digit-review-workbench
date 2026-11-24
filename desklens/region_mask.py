"""Local box-prompt segmentation; no category inferred from SAM geometry."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image


def foreground_view(image, selection, config, output):
    """Create a masked padded crop using the human selection as a box prompt."""
    from ultralytics import SAM
    from .perception import schedule
    weights=Path(config.runtime.sam_model)
    if not weights.is_file(): raise FileNotFoundError(weights)
    policy=schedule(config)
    x1, y1, x2, y2 = selection
    padding = config.region.context_padding
    context = (max(0, x1 - (x2-x1)*padding), max(0, y1 - (y2-y1)*padding),
               min(1, x2 + (x2-x1)*padding), min(1, y2 + (y2-y1)*padding))
    region = tuple(round(value*(image.width if index % 2 == 0 else image.height))
                   for index, value in enumerate(context))
    # Projection must invert the actual pixel crop, not its pre-rounding bounds.
    context = tuple(value/(image.width if index % 2 == 0 else image.height)
                    for index, value in enumerate(region))
    crop = image.crop(region)
    prompt = [(x1-context[0])/(context[2]-context[0])*crop.width,
              (y1-context[1])/(context[3]-context[1])*crop.height,
              (x2-context[0])/(context[2]-context[0])*crop.width,
              (y2-context[1])/(context[3]-context[1])*crop.height]
    result=SAM(str(weights)).predict(crop,bboxes=[prompt],device=policy['device'],verbose=False)[0]
    if result.masks is None or len(result.masks.data)!=1:
        return {'usable':False,'reason':'MASK_EMPTY'}
    mask=Image.fromarray((result.masks.data[0].cpu().numpy()>.5).astype('uint8')*255).resize(crop.size,Image.Resampling.NEAREST)
    fraction=float(np.asarray(mask).mean()/255)
    usable=config.region.min_mask_fraction<=fraction<=config.region.max_mask_fraction
    foreground=Image.composite(crop,Image.new('RGB',crop.size,(127,127,127)),mask)
    mask.save(Path(output)/'mask.png');foreground.save(Path(output)/'foreground.jpg',quality=95)
    return {'usable':usable,'reason':None if usable else 'MASK_AREA_OUT_OF_RANGE',
            'area_fraction':fraction,'mask_bbox_px':mask.getbbox(),'mask_ref':'mask.png',
            'foreground_ref':'foreground.jpg','model':str(weights),
            'context_bbox_xyxy_norm':context,'context_size':{'width':crop.width,'height':crop.height},
            'weight_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
            'mask_sha256':hashlib.sha256((Path(output)/'mask.png').read_bytes()).hexdigest(),
            'device':policy['device']}
