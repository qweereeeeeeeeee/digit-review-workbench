"""Independent evidence gate with observable image quality and local review."""
from .algorithms import align, canonical, iou


def pixel_region(box, image):
    import math
    width, height = image.size
    return (math.floor(box[0]*width), math.floor(box[1]*height),
            math.ceil(box[2]*width), math.ceil(box[3]*height))


def quality_signals(image, box):
    if image is None or box is None:
        return None
    crop = image.crop(pixel_region(box, image)).convert('L')
    histogram = crop.histogram()
    count = crop.width*crop.height
    return {'dark_fraction': sum(histogram[:24])/count,
            'bright_fraction': sum(histogram[245:])/count,
            'image_edge_contact': any(v <= .005 for v in box[:2]) or
                                  any(v >= .995 for v in box[2:])}


def verify(evidence, generated, config, image=None, reviews=None):
    alignment = align(evidence, generated, config)
    links = {m['right']: m for m in alignment['matches']}
    decisions = []
    accepted = []
    occupied = [item.bbox for item in evidence if item.bbox]
    review_map = {review['candidate_id']: review for review in reviews or []}
    for index, instance in enumerate(generated):
        link = links.get(index)
        quality = quality_signals(image, instance.bbox)
        if link is None:
            status, reason = 'unsupported', 'NO_MATCHING_FULL_IMAGE_EVIDENCE'
        elif link['ambiguous']:
            status, reason = 'ambiguous', 'SMALL_ASSOCIATION_MARGIN'
        elif evidence[link['left']].confidence < config.verification.evidence_threshold:
            status, reason = 'low_quality', 'LOW_DETECTOR_CONFIDENCE'
        elif quality and max(quality['dark_fraction'], quality['bright_fraction']) >= config.verification.clipped_fraction:
            status, reason = 'low_quality', 'LOCAL_EXPOSURE_CLIPPING'
        else:
            status, reason = 'supported', 'FULL_IMAGE_EVIDENCE'
        review = review_map.get(instance.id)
        if status == 'unsupported' and review:
            for candidate in review['detections']:
                category_match = canonical(candidate['label'], config.aliases) == canonical(instance.label, config.aliases)
                overlap = iou(candidate['bbox'], instance.bbox) or 0
                existing = any((iou(candidate['bbox'], box) or 0) >= .5 for box in occupied)
                if category_match and not existing and overlap >= config.verification.local_iou and candidate['confidence'] >= config.verification.evidence_threshold:
                    occupied.append(candidate['bbox'])
                    status, reason = 'supported', 'LOCAL_DETECTOR_EVIDENCE'
                    break
        if status == 'supported':
            accepted.append(instance.model_dump())
        decisions.append({'id': instance.id, 'status': status, 'reason': reason, 'quality': quality,
                          'evidence_id': evidence[link['left']].id if link else None,
                          'local_review': review})
    return {'accepted': accepted, 'decisions': decisions, 'alignment': alignment,
            'policy': 'Unsupported instances require review; detector misses can reject real objects.'}
