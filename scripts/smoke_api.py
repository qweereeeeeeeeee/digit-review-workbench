"""A blank generated image verifies transport, not real-world perception quality."""
import hashlib
import json
import time
from pathlib import Path
from PIL import Image
from desklens.config import load_config
from desklens.perception import generative

output=Path('results/api-smoke')
output.mkdir(parents=True,exist_ok=True)
path=output/'blank.jpg'
Image.new('RGB',(256,256),'white').save(path)
start=time.perf_counter()
try:
    items,metadata=generative(path,load_config())
    result={'status':'success','instances':[i.model_dump() for i in items],'metadata':metadata}
except Exception as error:
    body=getattr(error,'body',{})
    detail=body.get('error',body) if isinstance(body,dict) else {}
    result={'status':'failed','error_type':type(error).__name__,'status_code':getattr(error,'status_code',None),'provider_code':detail.get('code'),'provider_message':detail.get('message')} 
result.update({'source':'generated blank image; API smoke only','image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'elapsed_seconds':time.perf_counter()-start})
(output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':result['status'],'elapsed_seconds':result['elapsed_seconds'],'error_type':result.get('error_type')}))
