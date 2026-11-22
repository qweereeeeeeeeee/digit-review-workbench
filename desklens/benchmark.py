"""Fixed-manifest inference, replay and temporal evaluation."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata as packages
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Literal, Optional

import numpy as np
from PIL import Image
from pydantic import AwareDatetime, BaseModel, Field, FiniteFloat

from .algorithms import canonical
from .analysis import confusion
from .config import load_config
from .metrics import detection, hallucination, ratio, MATCHING_PROTOCOL
from .schema import Frame, Instance
from .service import Service, public_config
from .temporal import audit
from .verification import verify


class Sample(BaseModel):
    sample_id: str = Field(min_length=1)
    image: str = Field(min_length=1)
    image_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    station_id: str = Field(min_length=1)
    captured_at: AwareDatetime
    subset: Literal['normal', 'occlusion', 'low_light', 'reflection', 'small_object',
                    'similar_objects', 'empty', 'hallucination_induction']
    truth_version: str = Field(min_length=1)
    split: Literal['tune', 'test']
    truth: list[Instance]
    plane_truth: dict[str, tuple[FiniteFloat, FiniteFloat]] = Field(default_factory=dict)
    plane_truth_unit: Optional[str] = None
    observed_reference_points: Optional[list[tuple[FiniteFloat, FiniteFloat]]] = None
    previous_sample_id: Optional[str] = None
    events: Optional[list[dict]] = None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def load_manifest(path):
    samples = {}
    stations = {}
    root = path.parent.resolve()
    for row in read_lines(path):
        sample = Sample.model_validate(row)
        relative = Path(sample.image)
        image = (root / relative).resolve()
        if relative.is_absolute() or not image.is_relative_to(root) or not image.is_file():
            raise ValueError(f'INVALID_IMAGE_PATH: {sample.sample_id}')
        if digest(image) != sample.image_sha256:
            raise ValueError(f'IMAGE_HASH_MISMATCH: {sample.sample_id}')
        if sample.sample_id in samples or len({i.id for i in sample.truth}) != len(sample.truth):
            raise ValueError(f'DUPLICATE_ID: {sample.sample_id}')
        if sample.plane_truth and (not sample.plane_truth_unit or
                                   not sample.plane_truth.keys() <= {i.id for i in sample.truth}):
            raise ValueError(f'INVALID_PLANE_TRUTH: {sample.sample_id}')
        if any(i.bbox is None for i in sample.truth):
            raise ValueError(f'MISSING_TRUTH_BOX: {sample.sample_id}')
        if stations.setdefault(sample.station_id, sample.split) != sample.split:
            raise ValueError(f'STATION_SPLIT_LEAKAGE: {sample.station_id}')
        samples[sample.sample_id] = sample
    if not samples:
        raise ValueError('EMPTY_DATASET')
    for sample in samples.values():
        if sample.previous_sample_id:
            previous = samples.get(sample.previous_sample_id)
            if not previous or previous.station_id != sample.station_id or previous.captured_at >= sample.captured_at:
                raise ValueError(f'INVALID_TEMPORAL_PAIR: {sample.sample_id}')
    return samples


def instances(record, branch):
    return [Instance.model_validate(item) for item in record.get(branch, {}).get('instances', [])]


def read_predictions(path, samples):
    records = {}
    for row in read_lines(path):
        key = row['sample_id']
        if key not in samples or key in records or row['image_sha256'] != samples[key].image_sha256:
            raise ValueError(f'PREDICTION_MANIFEST_MISMATCH: {key}')
        records[key] = row
    return records


def run_inference(samples, root, output, config, allow_cloud):
    service = Service(config, output/'inference')
    with (output/'predictions.jsonl').open('w', encoding='utf-8') as handle:
        for key, sample in samples.items():
            try:
                record = service.scan(root/sample.image, sample.station_id,
                                      sample.captured_at.isoformat(), allow_cloud, sample.observed_reference_points)
                row = {'sample_id':key,'image_sha256':sample.image_sha256,
                       'record':record, 'run_kind':'benchmark'}
            except (ValueError, OSError) as error:
                row = {'sample_id':key,'image_sha256':sample.image_sha256,
                       'record':{'status':'failed','error_code':str(error)},'run_kind':'benchmark'}
            handle.write(json.dumps(row, ensure_ascii=False)+'\n')
            handle.flush()


def summary(rows):
    counts = {key:sum(row[key] for row in rows) for key in ('tp','fp','fn')}
    tp, fp, fn = (counts[k] for k in ('tp','fp','fn'))
    latencies = [row['seconds'] for row in rows if row['seconds'] is not None]
    return {**counts, 'n':len(rows), 'precision':ratio(tp,tp+fp), 'recall':ratio(tp,tp+fn),
            'f1':ratio(2*tp,2*tp+fn+fp), 'miss_rate':ratio(fn,tp+fn),
            'false_discovery_rate':ratio(fp,tp+fp),
            'exact_count_accuracy':ratio(sum(row['counts_equal'] for row in rows),len(rows)),
            'latency_n':len(latencies),
            'p50_seconds':float(np.percentile(latencies,50)) if latencies else None,
            'p95_seconds':float(np.percentile(latencies,95)) if latencies else None}


def score(sample, output, record, variant, config, seconds):
    labels = lambda values: Counter(canonical(i.label,config.aliases) for i in values)
    return {'id':sample.sample_id,'subset':sample.subset,'variant':variant,'seconds':seconds,
            **detection(output,sample.truth,config.aliases),
            'counts_equal':labels(output)==labels(sample.truth),
            'confusion':confusion(output,sample.truth,config.aliases)}


def mask_scores(sample, predictions, matched, record, source_root, prediction_root):
    targets = {item.id:item for item in sample.truth if item.mask_path}
    proposals = {item.id:item for item in predictions if item.mask_path}
    values = []
    for pred_id, true_id in matched:
        if pred_id not in proposals or true_id not in targets:
            continue
        true_path = (source_root/targets[true_id].mask_path).resolve()
        record_key = record.get('run_id','')
        if len(record_key)!=32 or any(c not in '0123456789abcdef' for c in record_key):
            continue
        pred_path = (prediction_root/'inference'/record_key/Path(proposals[pred_id].mask_path).name).resolve()
        if not (true_path.is_relative_to(source_root) and pred_path.is_relative_to(prediction_root)):
            continue
        if not true_path.is_file() or not pred_path.is_file():
            continue
        with Image.open(true_path) as expected, Image.open(pred_path) as actual:
            if expected.size != actual.size:
                continue
            a = np.asarray(expected.convert('L')) > 127
            b = np.asarray(actual.convert('L')) > 127
            overlap = ratio(int(np.count_nonzero(a & b)),int(np.count_nonzero(a | b)))
            if overlap is not None:
                values.append(overlap)
    return {'annotated_instances':len(targets),'evaluated':len(values),
            'coverage':ratio(len(values),len(targets)),
            'mean_mask_iou':ratio(sum(values),len(values))}


def plane_scores(sample, matched, coordinates):
    mode = coordinates.get('mode')
    unit = coordinates.get('unit')
    usable = mode == 'station_plane' and unit == sample.plane_truth_unit
    points = coordinates.get('points',{})
    errors = [math.dist(points[pred_id],sample.plane_truth[true_id])
              for pred_id,true_id in matched if usable and pred_id in points and true_id in sample.plane_truth]
    return {'id':sample.sample_id,'mode':mode,'unit':unit if usable else None,
            'ground_truth_n':len(sample.plane_truth),'evaluated_n':len(errors),
            'coverage':ratio(len(errors),len(sample.plane_truth)),
            'mean_distance_error':ratio(sum(errors),len(errors))}


def inventory(samples, predictions, config, output, split, source_root, prediction_root):
    scores, failures, hallucinations, mask_results, locations = [], [], [], [], []
    cohort = [sample for sample in samples.values() if sample.split == split]
    for sample in cohort:
        row = predictions.get(sample.sample_id,{})
        record = row.get('record',{})
        for kind in ('A','B'):
            if kind in record:
                candidates = instances(record,kind)
                result = score(sample,candidates,record,kind,config,record[kind]['metadata'].get('latency_seconds'))
                if kind=='A':
                    locations.append(plane_scores(sample,result['matched_ids'],record.get('coordinates',{})))
                    mask_results.append({'id':sample.sample_id,**mask_scores(sample,candidates,
                        result['matched_ids'],record,source_root,prediction_root)})
                scores.append(result)
            else:
                branch = record.get('branches',{}).get(kind,{})
                failures.append({'id':sample.sample_id,'branch':kind,
                    'status':branch.get('status','missing'),
                    'code':branch.get('error_code') or record.get('error_code')})
        if not all(kind in record for kind in ('A','B')):
            continue
        if record.get('config') is not None and record['config'] != public_config(config):
            raise ValueError(f'REPLAY_CONFIG_MISMATCH: {sample.sample_id}')
        a, b = instances(record,'A'),instances(record,'B')
        semantic_config = config.model_copy(deep=True)
        semantic_config.alignment.spatial_weight = 0
        variants = {'semantic_only':verify(a,b,semantic_config),
                    'semantic_geometry':verify(a,b,config),
                    'full':record.get('verification')}
        for variant, verified in variants.items():
            if verified is None:
                continue
            accepted = [Instance.model_validate(item) for item in verified['accepted']]
            seconds = record.get('end_to_end_seconds') if variant == 'full' else None
            scores.append(score(sample,accepted,record,variant,config,seconds))
            labels = row.get('hallucinated_ids')
            if labels is not None:
                hallucinations.append({'id':sample.sample_id,'variant':variant,
                    **hallucination(verified['decisions'],labels,[i.id for i in b])})
    groups = defaultdict(list)
    for row in scores:
        groups[(row['variant'],row['subset'])].append(row)
        groups[(row['variant'],'all')].append(row)
    aggregates = [{'variant':variant,'subset':subset,**summary(rows)}
                  for (variant,subset), rows in sorted(groups.items())]
    paired = {s.sample_id for s in cohort
              if all(kind in predictions.get(s.sample_id,{}).get('record',{}) for kind in ('A','B'))}
    paired_summary = {variant:summary([row for row in scores if row['variant']==variant and row['id'] in paired])
                      for variant in ('A','B','semantic_only','semantic_geometry','full')}
    write_json(output/'inventory.json',{'source':'benchmark','split':split,
        'paired_sample_count':len(paired),'paired_aggregates':paired_summary,'mask_iou':mask_results,
        'plane_position':{'samples_without_projection':sum(r['mode']!='station_plane' for r in locations),
                          'per_sample':locations},
        'branch_success_rate':{kind:ratio(sum(row['variant']==kind for row in scores),len(cohort)) for kind in ('A','B')},
        'sample_count':len(cohort),'subset_counts':dict(Counter(s.subset for s in cohort)),
        'truth_counts':{subset:sum(len(s.truth) for s in cohort if s.subset==subset)
                        for subset in {s.subset for s in cohort}},
        'aggregates':aggregates,'per_sample':scores,'failures':failures,'hallucinations':hallucinations,
        'end_to_end':summary([r for r in scores if r['variant']=='full'])})
    with (output/'summary.csv').open('w', newline='', encoding='utf-8') as handle:
        if aggregates:
            writer = csv.DictWriter(handle, fieldnames=list(aggregates[0]))
            writer.writeheader()
            writer.writerows(aggregates)
    write_json(output/'errors.json',[row for row in scores if row['fp'] or row['fn']]+failures)


def temporal(samples, predictions, config, output, split):
    pairs = []
    for current in samples.values():
        if current.split != split or current.previous_sample_id is None or current.events is None:
            continue
        previous = samples[current.previous_sample_id]
        records = [predictions.get(s.sample_id,{}).get('record',{}) for s in (previous,current)]
        if not all('A' in record for record in records):
            pairs.append({'id':current.sample_id,'status':'missing_prediction'})
            continue
        frames = [Frame(station=s.station_id,timestamp=s.captured_at.isoformat(),instances=instances(r,'A'))
                  for s,r in zip((previous,current),records)]
        maps = [dict(detection(frame.instances,s.truth,config.aliases)['matched_ids'])
                for s,frame in zip((previous,current),frames)]
        expected = {(e.get('before_id'),e.get('after_id')):e['event'] for e in current.events}
        for name in ('nearest_category','semantic_position','full_image','full_plane'):
            variant = config.model_copy(deep=True)
            if name in ('nearest_category','semantic_position'):
                variant.temporal.shape_weight = 0
            if name == 'nearest_category':
                variant.aliases = {}
            result = audit(*frames,variant,*(r.get('coordinates') if name=='full_plane' else None for r in records),
                           exact_labels=name=='nearest_category')
            observed = {}
            unlocalized = []
            for event in result['events']:
                before,after = event.get('before_id'),event.get('after_id')
                if (before is not None and before not in maps[0]) or (after is not None and after not in maps[1]):
                    unlocalized.append(event['event'])
                    continue
                observed[(maps[0].get(before),maps[1].get(after))] = event['event']
            matrix = Counter((expected.get(key,'unexpected'),observed.get(key,'missed'))
                             for key in expected.keys()|observed.keys())
            matrix.update(('unexpected',event) for event in unlocalized)
            expected_links = {key for key in expected if all(key)}
            observed_links = {key for key,event in observed.items()
                              if all(key) and event in ('moved','unchanged')}
            pairs.append({'id':current.sample_id,'variant':name,'status':'scored',
                          'association_tp':len(expected_links & observed_links),
                          'association_fp':len(observed_links-expected_links)+sum(e in ('moved','unchanged') for e in unlocalized),
                          'association_fn':len(expected_links-observed_links),
                          'coordinate_mode':result['coordinate_mode'],
                          'confusion':[{'truth':a,'prediction':b,'n':n} for (a,b),n in sorted(matrix.items())]})
    summaries = {}
    for name in sorted({p['variant'] for p in pairs if 'variant' in p}):
        counts = Counter()
        for pair in pairs:
            if pair.get('variant')==name:
                for entry in pair['confusion']:
                    counts[(entry['truth'],entry['prediction'])]+=entry['n']
        expected = sum(n for (a,_),n in counts.items() if a!='unexpected')
        predicted = sum(n for (_,b),n in counts.items() if b!='missed')
        correct = sum(n for (a,b),n in counts.items() if a==b)
        classes = {}
        for label in ('added','removed','moved','unchanged'):
            tp = counts[(label,label)]
            fp = sum(n for (a,b),n in counts.items() if b==label and a!=label)
            fn = sum(n for (a,b),n in counts.items() if a==label and b!=label)
            classes[label] = {'tp':tp,'fp':fp,'fn':fn,'precision':ratio(tp,tp+fp),
                              'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn)}
        tp,fp,fn = (sum(p.get('association_'+metric,0) for p in pairs if p.get('variant')==name)
                    for metric in ('tp','fp','fn'))
        summaries[name]={'association':{'tp':tp,'fp':fp,'fn':fn,
                        'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn)},
                         'correct':correct,'expected':expected,'accuracy':ratio(correct,expected),
                         'abstention_rate':ratio(sum(n for (_,b),n in counts.items() if b=='review_required'),predicted),
                         'classes':classes}
    write_json(output/'temporal.json',{'pairs':pairs,'aggregates':summaries})


def version(name):
    try:
        return packages.version(name)
    except packages.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['infer','replay','temporal'])
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--predictions',type=Path)
    parser.add_argument('--allow-cloud',action='store_true')
    parser.add_argument('--split',choices=['tune','test'],default='test')
    parser.add_argument('--config',default='config/default.yaml')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.manifest.is_file():
        write_json(args.output/'status.json',{'status':'blocked','reason':'MANIFEST_MISSING',
                   'precision':None,'recall':None,'f1':None,'temporal_accuracy':None})
        parser.exit(2,'MANIFEST_MISSING\n')
    config = load_config(args.config)
    samples = load_manifest(args.manifest)
    if args.mode == 'infer':
        run_inference(samples,args.manifest.parent,args.output,config,args.allow_cloud)
    else:
        if args.predictions is None:
            parser.error('--predictions is required for replay and temporal')
        predictions = read_predictions(args.predictions,samples)
        if args.mode=='replay':
            inventory(samples,predictions,config,args.output,args.split,
                      args.manifest.parent.resolve(),args.predictions.parent.resolve())
        else:
            temporal(samples,predictions,config,args.output,args.split)
    write_json(args.output/'provenance.json',{'manifest_sha256':digest(args.manifest),
        'config_sha256':hashlib.sha256(json.dumps(config.model_dump(),sort_keys=True).encode()).hexdigest(),
        'config':public_config(config),'git_sha':subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() or None,
        'python':platform.python_version(), 'dependencies':{n:version(n) for n in
            ('torch','ultralytics','scipy','numpy','openai','pydantic')},
        'mode':args.mode,'split':args.split,'cloud_authorized':args.allow_cloud,
        'matching_protocol':MATCHING_PROTOCOL,'evaluation_iou_threshold':0.5,
        'predictions_sha256':digest(args.predictions) if args.predictions is not None else None})


if __name__ == '__main__':
    main()
