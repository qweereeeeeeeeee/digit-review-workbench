"""Download only from the upstream Ultralytics release assets."""
from pathlib import Path
from urllib.request import urlretrieve

root = Path(__file__).resolve().parents[1] / 'models'
root.mkdir(exist_ok=True)
for name in ('yolo11n.pt', 'mobile_sam.pt', 'yoloe-11s-seg-pf.pt'):
    path = root / name
    if not path.exists():
        temporary = path.with_suffix('.part')
        urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.3.0/' + name, temporary)
        temporary.replace(path)
    print(path)
