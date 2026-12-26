"""Lay out reviewed DAGs with Graphviz and render through the local nn_viz package."""
from html import escape
from pathlib import Path
import json
import subprocess
from nn_viz import paper_primitives as pen

BG = ['#e5f1ff','#fbeace','#e0f4ed','#efe9fd','#fce6e8']
INK='#425568'

def svg(w,h,label,body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" '
            f'role="img" aria-label="{escape(label)}"><title>{escape(label)}</title>'
            + pen.paper_defs() + ''.join(body) + '</svg>\n')

def route(entries):
    cmd=['node',str(Path(__file__).with_name('layout.cjs'))]
    result=subprocess.check_output(cmd,input=json.dumps([dict(nodes=g,horizontal=h) for g,h in entries]),text=True)
    for (nodes,horizontal),layout in zip(entries,json.loads(result)):
        height=layout['h']
        def point(xy):
            x,y=map(float,xy.split(','))
            return f'{x+12:g},{height-y+12:g}'
        parts=[]
        for e in layout['edges']:
            end,first,*rest=e.split()
            assert end.startswith('e,') and len(rest)%3==0
            d='M'+point(first)+' C'+' '.join(map(point,rest))+' L'+point(end[2:])
            parts.append(f'<path fill="none" d="{d}" stroke="#70879a" stroke-width="1.65" marker-end="url(#parr-gray)"/>')
        w,h=(142,56) if horizontal else (197,51)
        for i,(nid,name,desc,up) in enumerate(nodes):
            x,y=layout['nodes'][nid]
            color=BG[i%len(BG)] if horizontal else ('#f0f5f8' if not up else '#f7fafc')
            parts.append(pen.paper_box(x+12-w/2, height-y+12-h/2,w,h,[name,desc],
                                       border_color='#92a6b6',fill_color=color,node_id=nid,
                                       font_size=16 if not horizontal else 14,
                                       sub_font_size=13.4 if not horizontal else 12,stroke_w=1.25))
        yield svg(layout['w']+24,height+24,' · '.join(n[1] for n in nodes),parts)

def focus(steps,mode):
    parts=[]
    x=166
    for i,line in enumerate(steps):
        y=12+68*(len(steps)-1-i)
        port=i==0 or i==len(steps)-1
        color = '#f7fafb' if port else {'native':'#e5f1ff','assembled':'#dcf4ef','independent':'#fff2dd'}[mode]
        parts.append(pen.paper_box(12,y,308,46,[line],fill_color=color,border_color=INK if port else '#9eb3be',
                                    stroke_w=1.1,dashed=port,font_size=16.2,rx=7))
        if i:
            parts.append(f'<path d="M{x},{y+68} V{y+46}" stroke="#718696" stroke-width="1.6" marker-end="url(#parr-gray)"/>')
    return svg(x*2,68*len(steps)+2,' → '.join(steps),parts)
