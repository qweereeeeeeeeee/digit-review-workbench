import hashlib
import time
import json
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
from .schema import Instance, Frame
from .runtime import Runtime, InferenceError
from .perception import normalize
from .verification import verify
from .temporal import audit


class Service:
    def __init__(self,config,root='data/v2'):
        self.config=config
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.runtime=Runtime(config)

    def scan(self,path,station='desk',timestamp=None,allow_cloud=False):
        start=time.perf_counter()
        key=uuid4().hex
        folder=self.root/key
        try:
            image=normalize(path)
        except OSError as error:
            raise ValueError('IMAGE_DECODE_FAILED') from error
        folder.mkdir()
        normalized=folder/'input.jpg'
        image.save(normalized)
        timestamp=timestamp or datetime.now(timezone.utc).isoformat()
        Frame(station=station,timestamp=timestamp,instances=[])
        result={'id':key,'station':station,'timestamp':timestamp,
                'input_sha256':hashlib.sha256(normalized.read_bytes()).hexdigest(),
                'config':self.config.model_dump(),'status':'running'}
        try:
            try:
                result['A']=self.runtime.run('A',str(normalized),str(folder))
            except InferenceError as error:
                result['A_error']=error.code
                if not allow_cloud:
                    raise
            if allow_cloud:
                result['B']=self.runtime.run('B',str(normalized),str(folder))
            if 'A' in result and 'B' in result:
                result['verification']=verify([Instance(**x) for x in result['A']['instances']],
                                              [Instance(**x) for x in result['B']['instances']],self.config)
            result['status']='completed' if 'A' in result else 'cloud_fallback'
        except InferenceError as error:
            result['status']='failed'
            result['error_code']=error.code
        finally:
            result['end_to_end_seconds']=time.perf_counter()-start
            temporary=folder/'record.tmp'
            temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            temporary.replace(folder/'record.json')
        return result

    def get(self,key):
        if len(key)!=32 or any(c not in '0123456789abcdef' for c in key):
            raise FileNotFoundError(key)
        return json.loads((self.root/key/'record.json').read_text(encoding='utf-8'))

    def audit(self,before_id,after_id):
        records=[self.get(before_id),self.get(after_id)]
        frames=[]
        for record in records:
            if 'A' not in record:
                raise ValueError('Temporal audit requires visual evidence')
            frames.append(Frame(station=record['station'],timestamp=record['timestamp'],instances=record['A']['instances']))
        result=audit(*frames,self.config)
        key=uuid4().hex
        (self.root/('audit-'+key+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result
