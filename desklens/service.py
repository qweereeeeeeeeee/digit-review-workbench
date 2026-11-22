import hashlib
import time
import json
from pathlib import Path
from PIL import Image
from uuid import uuid4
from datetime import datetime, timezone
from .schema import BranchOutput, Instance, Frame, OutputInstance, RunOutput
from .runtime import Runtime, InferenceError
from .perception import normalize
from .verification import verify
from .temporal import audit, audit_graph
from .geometry import locate
from .algorithms import canonical


def public_config(config):
    data = config.model_dump(mode='json')
    data['runtime'].pop('api_extra_body', None)
    return data


class Service:
    def __init__(self,config,root='data/v2'):
        self.config=config
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.runtime=Runtime(config)

    def scan(self,path,station='desk',timestamp=None,allow_cloud=False,observed_reference_points=None):
        start=time.perf_counter()
        key=uuid4().hex
        folder=self.root/key
        try:
            image=normalize(path)
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
            raise ValueError('IMAGE_FORMAT_OR_PIXELS') from error
        except OSError as error:
            raise ValueError('IMAGE_DECODE_FAILED') from error
        timestamp=timestamp or datetime.now(timezone.utc).isoformat()
        if timestamp.endswith('Z'):
            timestamp=timestamp[:-1]+'+00:00'
        if datetime.fromisoformat(timestamp).tzinfo is None:
            raise ValueError('CAPTURE_TIME_REQUIRES_TIMEZONE')
        Frame(station=station,timestamp=timestamp,instances=[])
        folder.mkdir()
        normalized=folder/'input.jpg'
        image.save(normalized)
        result={'id':key,'station':station,'timestamp':timestamp,
                'input_sha256':hashlib.sha256(normalized.read_bytes()).hexdigest(),
                'config':public_config(self.config),'status':'running'}
        try:
            try:
                result['A']=self.runtime.run('A',str(normalized),str(folder))
            except InferenceError as error:
                result['A_error']=error.code
                if not allow_cloud:
                    raise
            if allow_cloud:
                try:
                    result['B']=self.runtime.run('B',str(normalized),str(folder))
                except InferenceError as error:
                    result['B_error']=error.code
                    raise
            if 'A' in result and 'B' in result:
                a = [Instance(**x) for x in result['A']['instances']]
                b = [Instance(**x) for x in result['B']['instances']]
                with Image.open(normalized) as same_image:
                    verified = verify(a, b, self.config, same_image)
                    unsupported = {d['id'] for d in verified['decisions'] if d['status']=='unsupported'}
                    candidates = [i.model_dump() for i in b if i.id in unsupported and i.bbox]
                    candidates = candidates[:self.config.verification.max_local_reviews]
                    if candidates:
                        try:
                            metadata = self.runtime.run('review', str(normalized), str(folder), candidates)['metadata']
                            verified = verify(a, b, self.config, same_image, metadata['reviews'])
                            result['local_review_metadata'] = metadata
                        except InferenceError as error:
                            result['local_review_error'] = error.code
                    result['verification'] = verified
            result['status']='completed' if 'A' in result else 'cloud_fallback'
        except InferenceError as error:
            result['status']='failed'
            result['error_code']=error.code
        finally:
            result['end_to_end_seconds']=time.perf_counter()-start
            self.attach_envelope(result, folder, observed_reference_points)
            temporary=folder/'record.tmp'
            temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            temporary.replace(folder/'record.json')
        return result

    def attach_envelope(self, record, folder, observed_reference_points=None):
        branches = {}
        for kind in ('A', 'B'):
            branch = record.get(kind)
            failure = record.get(kind+'_error')
            if branch is None:
                branches[kind] = BranchOutput(status='failed' if failure else 'skipped', error_code=failure)
                continue
            instances = []
            for item in branch['instances']:
                instances.append(OutputInstance(
                    instance_id=item['id'], label_raw=item['label'],
                    label_canonical=canonical(item['label'], self.config.aliases),
                    bbox_xyxy_norm=item['bbox'],
                    mask_ref=Path(item['mask_path']).name if item.get('mask_path') else None,
                    source_confidence=item['confidence'],
                    provenance={'branch':kind, 'confidence_kind':'detector' if kind=='A' else 'model_reported'},
                ))
            branches[kind] = BranchOutput(status='succeeded', instances=instances, metadata=branch['metadata'])
        positions = locate([Instance(**x) for x in record.get('A', {}).get('instances', [])],
                           self.config.calibrations.get(record['station']),observed_reference_points)
        record['coordinates'] = positions
        diagnostics = list(positions['warnings'])
        if 'B' in record and self.config.multiview.enabled:
            metadata = record['B']['metadata']
            groups = {g['instance_id']:g for g in metadata.get('groups',[])}
            decisions = {d['id']:d for d in record.get('verification',{}).get('decisions',[])}
            record['open_inventory'] = {'status':'provisional', 'items':[
                {**item, 'view_status':groups.get(item['id'],{}).get('status','unknown'),
                 'view_count':groups.get(item['id'],{}).get('view_count',0),
                 'scope':groups.get(item['id'],{}).get('scope','supplemental_review'),
                 'local_evidence_status':decisions.get(item['id'],{}).get('status','unavailable'),
                 'human_review_required':True} for item in record['B']['instances']],
                'notice':'Cross-model agreement is not ground truth; absence of YOLO support is not hallucination.'}
            if metadata.get('partial'):
                diagnostics.append('MULTIVIEW_PARTIAL')
            conflicts = {key for pair in metadata.get('conflicts',[]) for key in (pair['left'],pair['right'])}
            if conflicts and 'verification' in record:
                for decision in record['verification']['decisions']:
                    if decision['id'] in conflicts:
                        decision.update(status='ambiguous',reason='CROSS_VIEW_LABEL_CONFLICT')
                record['verification']['accepted'] = [i for i in record['verification']['accepted'] if i['id'] not in conflicts]
                for item in record['open_inventory']['items']:
                    if item['id'] in conflicts:
                        item['local_evidence_status'] = 'ambiguous'
                diagnostics.append('CROSS_VIEW_LABEL_CONFLICT')
            diagnostics.append('CORRELATED_MODEL_AGREEMENT_REQUIRES_REVIEW')
        if 'local_review_error' in record:
            diagnostics.append(record['local_review_error'])
        envelope = RunOutput(run_id=record['id'], station_id=record['station'], captured_at=record['timestamp'],
                             input_sha256=record['input_sha256'], branches=branches,
                             verification=record.get('verification'), warnings=diagnostics,
                             artifacts={'input':'input.jpg', 'record':'record.json',
                                        'directory':folder.name, 'coordinates':positions})
        record.update(envelope.model_dump(mode='json'))

    def get(self,key):
        if len(key)!=32 or any(c not in '0123456789abcdef' for c in key):
            raise FileNotFoundError(key)
        return json.loads((self.root/key/'record.json').read_text(encoding='utf-8'))

    def audit(self,before_id,after_id,confirmed_added=(),confirmed_removed=()):
        records=[self.get(before_id),self.get(after_id)]
        frames=[]
        for record in records:
            if 'A' not in record:
                raise ValueError('Temporal audit requires visual evidence')
            frames.append(Frame(station=record['station'],timestamp=record['timestamp'],instances=record['A']['instances']))
        result=audit(*frames,self.config,*(r.get('coordinates') for r in records),
                     confirmed_added=confirmed_added,confirmed_removed=confirmed_removed)
        key=uuid4().hex
        result.update({'audit_id':key,'before_snapshot_id':before_id,'after_snapshot_id':after_id})
        result['graph']=audit_graph(frames[0].station,before_id,after_id,frames[0].instances,
                                    frames[1].instances,result['events'],key)
        (self.root/('audit-'+key+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result


    def get_audit(self, key):
        if len(key) != 32 or any(c not in '0123456789abcdef' for c in key):
            raise FileNotFoundError(key)
        return json.loads((self.root/f'audit-{key}.json').read_text(encoding='utf-8'))
