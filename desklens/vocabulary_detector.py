"""Supplement closed-set YOLO with local YOLOE domain vocabulary proposals."""
from pathlib import Path
import hashlib

import numpy as np
from PIL import Image

from .algorithms import iou
from .schema import Instance


def restrict_vocab(model, labels):
    """Select pretrained vocabulary rows before class competition and NMS."""
    import torch
    from torch import nn

    ids = [i for i, name in model.names.items() if name in labels]
    names = {n: model.names[i] for n, i in enumerate(ids)}
    if not names:
        raise ValueError('EMPTY_MODEL_VOCABULARY')
    head = model.model.model[-1]
    with torch.no_grad():
        for scale in head.lrpc:
            layer = scale.vocab
            if isinstance(layer, nn.Linear):
                selected = nn.Linear(layer.in_features, len(ids))
            else:
                selected = nn.Conv2d(layer.in_channels, len(ids), kernel_size=1)
            selected.weight.copy_(layer.weight[ids])
            selected.bias.copy_(layer.bias[ids])
            scale.vocab = selected.requires_grad_(False)
    head.nc = len(ids)
    model.model.names = names


def supplement(image, base, config, output):
    from ultralytics import YOLOE

    path = Path(config.runtime.vocabulary_model)
    if not path.is_file():
        return base, {'status': 'missing_weights', 'path': str(path)}
    model = YOLOE(str(path))
    labels = {label: family for family, variants in config.vocabulary.items() for label in variants}
    restrict_vocab(model, labels)
    result = model.predict(image, device='cpu', imgsz=config.runtime.vocabulary_resolution,
                           conf=config.runtime.vocabulary_confidence, agnostic_nms=True,
                           retina_masks=True, verbose=False)[0]
    kept = list(base)
    evidence = []
    for index, box in enumerate(result.boxes):
        label = result.names[int(box.cls.item())]
        family = labels[label]
        xyxy = tuple(box.xyxyn[0].cpu().tolist())
        overlap = max((iou(xyxy, item.bbox) for item in kept if item.label == family), default=0)
        tag = f'vocab-{index}'
        accepted = overlap < config.vocabulary_duplicate_iou and result.masks is not None
        evidence.append(dict(id=tag, label=label, family=family, bbox=xyxy,
                             confidence=float(box.conf.item()), accepted=accepted, prior_iou=overlap))
        if accepted:
            mask = result.masks.data[index].cpu().numpy()
            dest = Path(output) / f'{tag}.png'
            Image.fromarray((mask > .5).astype(np.uint8)*255).resize(image.size,Image.Resampling.NEAREST).save(dest)
            kept.append(Instance(id=tag, label=family, confidence=float(box.conf.item()),
                                 bbox=xyxy, mask_path=dest.as_posix()))
    return kept, {'status':'succeeded','weight_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                  'proposals':evidence,'vocabulary':model.names}
