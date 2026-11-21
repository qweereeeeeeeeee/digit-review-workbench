"""Post-generation evidence gating, independent of the generative prompt."""
from .algorithms import align


def verify(evidence, generated, config):
    alignment = align(evidence,generated,config)
    links = {m['right']:m for m in alignment['matches']}
    decisions = []
    accepted = []
    for index, instance in enumerate(generated):
        link = links.get(index)
        if link is None:
            status = 'unsupported'
        elif link['ambiguous']:
            status = 'ambiguous'
        elif evidence[link['left']].confidence < config.verification.evidence_threshold:
            status = 'low_confidence'
        else:
            status = 'supported'
            accepted.append(instance.model_dump())
        decisions.append({'id':instance.id,'status':status,
                          'evidence_id':evidence[link['left']].id if link else None})
    return {'accepted':accepted,'decisions':decisions,'alignment':alignment,
            'policy':'Unsupported instances require review; detector misses can reject real objects.'}
