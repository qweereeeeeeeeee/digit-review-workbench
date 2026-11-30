"""Render the frozen gallery benchmark without distributing the private photos."""
from html import escape
from .lost_found_web import shell


def rate(value):
    return '—' if value is None else f'{value:.1%}'


def draw_frames(items, truth):
    panels=[]
    for index in (0,1):
        boxes=[]
        for group, color in ((truth,'#257f66'),(items,'#bc5215')):
            for obj in group:
                if obj['photo']!=index:
                    continue
                x,y,r,b=obj['bbox']
                label=escape(obj['id'],quote=True)
                boxes.append(f'<rect x="{1000*x:.1f}" y="{1000*y:.1f}" width="{1000*(r-x):.1f}" height="{1000*(b-y):.1f}" fill="none" stroke="{color}" stroke-width="6"><title>{label}</title></rect>')
        panels.append(f'<figure style="margin:8px 0"><figcaption>照片 {index+1}</figcaption><svg role="img" aria-label="归一化框图，照片 {index+1}" viewBox="0 0 1000 1000" style="background:#f1f0eb;width:100%;max-height:180px">'+''.join(boxes)+'</svg></figure>')
    return ''.join(panels)


def render(report):
    out=['<h2>同图同描述检索评测</h2><p>两张授权照片，五条检索描述。绿框为固定标注，橙框为模型候选。归一化示意图可离线查看。</p>']
    out.append('<table><tr><th>方案</th><th>完成查询</th><th>Precision</th><th>Recall</th><th>F1</th><th>首选命中率</th></tr>')
    for key,title in [('A_class_only','A · 仅类别'),('A','A · 类别与掩码颜色'),('B','B · 直接视觉检索')]:
        m=report['summary'][key]
        out.append(f'<tr><td>{title}</td><td>{m["complete"]}</td>'+''.join(f'<td>{rate(m[k])}</td>' for k in ('precision','recall','f1','hit1'))+'</tr>')
    out.append('</table>')
    for row in report['rows']:
        out.append('<h2>'+escape(row['query'])+'</h2><div class="grid">')
        for key in ('A','B'):
            items=row['predictions'].get(key)
            out.append('<article><h3>方案 '+key+'</h3>')
            if items is None:
                out.append('<p>分支未完整返回</p></article>')
                continue
            m=row['metrics'][key]
            out.append(f'<p>{len(items)} 个候选 · 匹配 {m["tp"]} · 多报 {m["fp"]} · 漏报 {m["fn"]} · F1 {rate(m["f1"])}</p>')
            out.append(draw_frames(items,row['truth']))
            for o in row['observations']:
                if o['branch']==key:
                    seconds=o.get('seconds')
                    timing=f'{seconds:.2f} 秒' if seconds is not None else '无成功耗时'
                    cached='，复用检测' if o.get('cached') else ''
                    out.append(f'<small>照片 {1+o["photo"]} · {timing}{cached} · '+escape(' → '.join(o['attempts']))+'</small><br>')
            out.append('</article>')
        out.append('</div>')
    return shell(''.join(out))
