"""Run a masked-context view and reconcile it with an ROI recognition result."""
import time
from .region_consensus import decide
from .runtime import InferenceError


FOREGROUND_PROMPT = (
    '这是用户框选物品的前景分割视图：灰色区域为背景，保留颜色的区域才是待识别前景。'
    '仅清点彩色前景中的可辨认物品，不把灰色背景、文字或遮挡残片当作物品。'
    '不确定时返回空instances并在description说明。label用简短中文物品名称，不猜品牌型号。'
    '只返回 JSON 对象 instances 与 description；每项仅 id、label、confidence、bbox（xyxy，0到1000网格）。'
)


def _project(instances, context, request_id, prefix):
    left, top, right, bottom = context
    width, height = right-left, bottom-top
    projected = []
    for item in instances:
        x1, y1, x2, y2 = item['bbox']
        projected.append({
            'instance_id':f'{prefix}-{request_id}-{item["id"]}', 'label':item['label'],
            'confidence':item['confidence'], 'bbox_xyxy_norm':[
                left+x1*width, top+y1*height, left+x2*width, top+y2*height],
            'view_bbox_xyxy_norm':item['bbox'], 'source':'foreground_view',
        })
    return projected


def verify_region(source_path, request, runtime, folder, record, started_at):
    """Attach independent masked-view evidence without suppressing raw outputs."""
    if not record['instances']:
        record['consensus'] = {'protocol':'roi_foreground_consensus_v1', 'status':'skipped',
                               'reason':'PRIMARY_VIEW_EMPTY', 'notice':'No primary candidate to verify.'}
        return
    def remaining_budget():
        return runtime.config.region.budget_seconds - (time.perf_counter() - started_at)

    if remaining_budget() <= 0:
        record['consensus'] = {'protocol':'roi_foreground_consensus_v1', 'status':'needs_review',
                               'reason':'REGION_BUDGET_EXHAUSTED',
                               'notice':'The primary view used the region verification budget.'}
        record['review_required'] = True
        record['selected_instance_id'] = None
        return
    try:
        mask = runtime.run('region_mask', str(source_path), str(folder), list(request.bbox),
                           timeout_seconds=remaining_budget())['metadata']
    except InferenceError as error:
        record['consensus'] = {'protocol':'roi_foreground_consensus_v1', 'status':'needs_review',
                               'reason':error.code, 'notice':'Segmentation evidence was unavailable.'}
        record['review_required'] = True
        record['selected_instance_id'] = None
        return
    verification = {'mask':mask, 'foreground_instances':[]}
    if not mask.get('usable'):
        decision = decide(record['instances'], [], request.bbox, runtime.config, mask_ok=False)
    elif not mask.get('foreground_ref') or not mask.get('context_bbox_xyxy_norm'):
        decision = {'protocol':'roi_foreground_consensus_v1', 'status':'needs_review',
                    'reason':'MASK_METADATA_INCOMPLETE',
                    'notice':'Segmentation output was incomplete; no foreground model call was made.'}
    else:
        try:
            if remaining_budget() <= 0:
                raise InferenceError('REGION_BUDGET_EXHAUSTED')
            foreground = runtime.run('region_foreground', str(folder/mask['foreground_ref']), str(folder),
                                     timeout_seconds=remaining_budget())
            verification['foreground_metadata'] = foreground['metadata']
            verification['foreground_instances'] = _project(
                foreground['instances'], mask['context_bbox_xyxy_norm'], record['request_id'], 'fg')
            decision = decide(record['instances'], verification['foreground_instances'],
                              request.bbox, runtime.config, mask_ok=True)
        except InferenceError as error:
            decision = {'protocol':'roi_foreground_consensus_v1', 'status':'needs_review',
                        'reason':error.code, 'notice':'Foreground recognition was unavailable.'}
    record['verification'] = verification
    record['consensus'] = decision
    if decision['status'] == 'consistent':
        record['selected_instance_id'] = decision['selected_instance_id']
        record['review_required'] = False
    else:
        record['selected_instance_id'] = None
        record['review_required'] = True
