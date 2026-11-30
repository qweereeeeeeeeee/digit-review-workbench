"""Receipt reconciliation never feeds the manifest count into either model."""

FOCUS = ('本轮仅逐件清点可见瓶装容器，包括泵瓶和可重复使用的水瓶。'
         '从前排到后排检查可独立归属的瓶身和瓶口；同一瓶的瓶盖、标签、倒影均不另计。'
         '排除盒子、杯子、罐子和电器。输出每个确认瓶体的完整可见框，label 统一为 bottle。')


def reconciliation(branches, expected):
    if type(expected) is not int or not 0 <= expected <= 100:
        raise ValueError('INVALID_EXPECTED_COUNT')
    rows={}
    for key,result in branches.items():
        if result['status']!='succeeded':
            rows[key]=dict(count=None,delta=None,review=True)
            continue
        count=len(result['instances'])
        meta=result['metadata']
        uncertain=(any(d['status']=='uncertain' for d in meta['ownership']['decisions'])
                   or meta.get('vocabulary',{}).get('status')=='missing_weights') if key=='A' else (
                       bool(meta['unresolved']) or meta['initial']['partial'])
        rows[key]=dict(count=count,delta=count-expected,review=uncertain or count!=expected)
    agree=set(rows)=={'A','B'} and all(not row['review'] for row in rows.values())
    return dict(expected=expected,branches=rows,
                decision='双路账面一致' if agree else '需现场复点')
