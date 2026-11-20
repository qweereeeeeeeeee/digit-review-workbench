"""Lazy model loading avoids downloading executable weights during startup."""
import os
from pathlib import Path
from threading import Lock
from PIL import Image, ImageDraw

class Vision:
    def __init__(self):
        self.mode = os.getenv('VISION_MODE', 'real')
        if self.mode not in ('real', 'fixture'):
            raise ValueError('VISION_MODE must be real or fixture')
        self.yolo = self.sam = None
        self.lock = Lock()

    def run(self, image, segment, confidence, output):
        # Ultralytics predictors have mutable state; serialize inference in one process.
        with self.lock:
            return self._run(image, segment, confidence, output)

    def _run(self, image, segment, confidence, output):
        masks = []
        if self.mode == 'fixture':
            w, h = image.size
            items = [{'id': 1, 'label': 'cup', 'confidence': 1.0,
                      'bbox': [w*.2, h*.2, w*.7, h*.8]}]
            status = 'fixture: synthetic box; no actual segmentation'
        else:
            from ultralytics import YOLO, SAM
            if self.yolo is None:
                path = os.getenv('YOLO_MODEL', 'models/yolo11n.pt')
                if not Path(path).is_file():
                    raise RuntimeError('YOLO 权重不存在，请先运行 scripts/download_models.py')
                self.yolo = YOLO(path)
            device = os.getenv('DEVICE', 'cpu')
            result = self.yolo.predict(image, conf=confidence, device=device, max_det=50, verbose=False)[0]
            items = [{'id': n+1, 'label': result.names[int(box.cls.item())],
                      'confidence': round(float(box.conf.item()), 4),
                      'bbox': box.xyxy[0].cpu().tolist()} for n, box in enumerate(result.boxes)]
            status = 'not requested' if not segment else 'no detections'
            if segment and items:
                if self.sam is None:
                    path = os.getenv('SAM_MODEL', 'models/mobile_sam.pt')
                    if not Path(path).is_file():
                        raise RuntimeError('SAM 权重不存在，请下载模型或取消分割')
                    self.sam = SAM(path)
                result = self.sam.predict(image, bboxes=[i['bbox'] for i in items], device=device, verbose=False)[0]
                if result.masks is None or len(result.masks.data) != len(items):
                    raise RuntimeError('SAM 返回掩码数与检测框数不匹配')
                for item, tensor in zip(items, result.masks.data):
                    mask = Image.fromarray((tensor.cpu().numpy() > .5).astype('uint8') * 255)
                    mask = mask.resize(image.size, Image.Resampling.NEAREST)
                    item['pixel_ratio'] = round(sum(mask.histogram()[1:]) / (image.width * image.height), 5)
                    masks.append(mask)
                status = 'completed'
        canvas = image.convert('RGBA')
        for mask in masks:
            layer = Image.new('RGBA', image.size, (40, 220, 170, 0))
            layer.putalpha(mask.point(lambda p: 80 if p else 0))
            canvas = Image.alpha_composite(canvas, layer)
        draw = ImageDraw.Draw(canvas)
        for item in items:
            draw.rectangle(item['bbox'], outline='#ffb454', width=3)
            draw.text(tuple(item['bbox'][:2]), f"#{item['id']} {item['label']}", fill='#ffb454')
        if self.mode == 'fixture':
            draw.text((8, 8), 'FIXTURE - NOT AI INFERENCE', fill='red')
        canvas.convert('RGB').save(output)
        return items, status
