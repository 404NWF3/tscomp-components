"""nn_viz paper plates for the reviewed model paths.

The per-model lanes are laid out bottom up. Each ID and every dependency
comes from the code review recipes. Insets explain what a repeated block
computes; they do not create extra nodes in the experiment.
"""
from html import escape
from nn_viz import paper_primitives as pen

INK='#243c4b'
TEAL='#09776c'

def svg(w,h,label,parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" '
            f'role="img" aria-label="{escape(label)}"><title>{escape(label)}</title>'
            + pen.paper_defs() + ''.join(parts) + '</svg>\n')

def arrow(points,light=False,skip=False):
    return pen.ortho_arrow(points,'#64748b' if light else INK,1.45 if light else 1.75,
                           dashed=skip,radius=6,marker='parr-gray' if light else 'parr-black')

def frame(x,y,w,h,fill='#f3f6fa',border='#c6d3dc',rx=13):
    return (f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
            f'fill="{fill}" stroke="{border}" stroke-width="1.35" rx="{rx}"/>')

def lanes(model,task,assembled):
    # Per column: whitespace is a row boundary; dots reserve a wire or inset.
    if task!='forecast':
        if task!='classification':
            return ['input head12 output'] if assembled else ['x emb enc proj result']
        return ['input head13 output','pad'] if assembled else ['x emb enc act masked flat logits','. . . mask']
    if model=='af13':
        return (['history enc3 enc4 enc1a enc5 enc1b enc7',
                 'init1 . . dec3 dec4 dec1a cross4 dec1b dec5 dec1c dec7 proj recon11',
                 'init2 . . . . . . . . delta t'] if assembled else
                ['x emb eac ed1 eff ed2 enorm',
                 'pre . . demb dac dd1 cross dd2 dff dd3 dnorm linear sum out',
                 'init . . . . . . . . trend acc'])
    if model in ('autoformer','fedformer'):
        side='xd' if model=='autoformer' else '.'
        return ['x . . ee enc eres memory'+(' . . length' if assembled and model=='autoformer' else ''),
                'marks avg season de . . dec dres proj sum out',
                side+' . trend'+(' . sync' if assembled and model=='fedformer' else ' . .')+' . . . acc']
    if model=='informer':
        return ['x '+('pass' if assembled else '.')+' ee att1 distil att2 memory',
                '. . . xd de causal cross proj out']
    if model=='crossformer':
        return ['x axis pad patch e0 e1 merge e2',
                '. . . . query d0 d1 . d2 sum layout out']
    if model=='nonstationary_transformer':
        return ['. raw factors','x stats norm ee enc','marks xd init de self cross proj '+('result ' if assembled else '')+'restore out']
    if model=='dlinear':
        return (['. . . s','x emb pre . dec post out','. . . t'] if assembled else
                ['. . . season s','x proj . . . add out','. . trend . t'])
    if model=='patchtst':
        return (['x pre emb enc dec head inv error','. state'] if assembled else
                ['x proj norm patch pos enc unfold head inv out'])
    if model=='itransformer':
        return [('x pre emb enc dec head cut error' if assembled else 'x norm invert proj enc ln head cut inv out'),'. mark']
    if model=='timesnet':
        return [('x pre emb first second dec head post out' if assembled else
                 'x norm emb expand block ln1 block2 ln head inv out'),'. m']
    if model=='timemixer':
        return (['x pre state emb enc dec pred sum denorm out'] if assembled else
                ['x pool norm fold emb pdm predict proj sum denorm','mark marks'])
    raise ValueError(model)

def semantic(key,label,desc,parents):
    if any(v in label+desc for v in ('中断','失败','未定义','缺少')):return 'fault'
    if '透传' in label or '原样' in desc:return 'bypass'
    if not parents:return 'input'
    if key in ('out','output','logits','recon11') or key=='result' and '字典' not in label:return 'output'
    if key in ('sum','add','acc') or (key=='post' and '求和' in desc):return 'sum'
    if key in ('dff','eff','enc5','dec5','block','block2','first','second','pdm','distil'):return 'ffn'
    if any(t in label for t in ['嵌入','embedding','Embedding','位置','切片','分段']):return 'embedding'
    if any(t in label for t in ['编码层','编码槽','解码层','解码槽','注意力','自相关','交叉相关','Encoder','编码器']):return 'attention'
    if any(t in label for t in ['归一','标准化','恢复','RevIN','残差','还原原始尺度']):return 'add_norm'
    if any(t in label for t in ['均','季节','趋势','初始化','分解','池化','统计','预处理']):return 'decomp'
    if any(t in label for t in ['投影','Linear','proj','Head','头','预测','前馈','线性']):return 'linear'
    return 'preprocess'

def spark(x,y,w,h):
    return pen.sparkline_waveform(x,y,w,h,dashed_box=False,stroke=TEAL)

def window_diagram(x,y,w,model):
    """Illustrate temporal patches or the inverted variable axis."""
    cx=x+w/2
    p=[frame(x,y,w,93,'#f6fafb')]
    if model=='patchtst':
        p.append(pen._text(cx,y+15,'Patching   ·   P = 16, S = 8',13,w-16,600,INK))
        for i in range(3):
            left=x+12+i*(w-24)/4
            p.append(frame(left,y+29+i*7,(w-24)/2,31,['#d8e7ff','#fde6c7','#d2efe3'][i],['#7091c4','#ce9145','#63a38d'][i],4))
        p+=[spark(x+13,y+32,w-26,37),pen._text(cx,y+82,'96 + 8   →   12 个重叠片段',12,w-18,color=INK)]
    else:
        p.append(pen._text(cx,y+15,'沿变量轴组织 token',13,w-12,600,INK))
        for i in range(3):
            p.append(spark(x+14,y+26+12*i,66,12))
        p.append(arrow([(x+88,y+45),(x+116,y+45)]))
        p.append(pen.token_cell_bar(x+125,y+30,w-139,30,[('',7,'#b1e4d8'),('',4,'#d6ccf7')],False))
        p.append(pen._text(cx,y+79,'7 个变量 + 4 个时间标记',12,w-18,color=INK))
    return ''.join(p)

def periods(x,y,w):
    # Schematic, since the frequencies vary by sample batch.
    cx=x+w/2
    p=[frame(x,y,w,285),pen._text(cx,y+21,'TimesBlock   ·   周期分支',15,w-18,600,INK)]
    p+=[pen.paper_box(x+24,y+229,w-48,36,['rFFT  ·  Top 3 频率'],'attention'),
        pen.paper_box(x+24,y+52,w-48,34,['加权聚合 + 残差'],'add_norm')]
    for i,n in enumerate((3,5,7)):
        center=cx+(i-1)*74
        p.append(arrow([(center,y+229),(center,y+207)]))
        for j in range(4):
            p.append(pen.token_cell_bar(center-28,y+174+j*8,56,8,[('',n,['#fad2bf','#c5e7fb','#bedfd2'][i])],False))
        p.append(arrow([(center,y+174),(center,y+144)]))
        p.append(pen.paper_box(center-32,y+111,64,33,['2D Conv'],'ffn',font_size=12))
        p.append(arrow([(center,y+111),(center,y+86)]))
    p.append(pen._text(cx,y+40,'周期由输入决定，网格为示意',11,w-14,color=INK))
    return ''.join(p)

def multiscale(x,y,w):
    p=[frame(x,y,w,308),pen._text(x+w/2,y+19,'PDM   ·   多尺度混合',15,w-20,600,INK)]
    for i,(caption,kind) in enumerate([('季节 · 下采样','embedding'),('趋势 · 上采样','decomp')]):
        cx=x+w*(.26+i*.48)
        p.append(pen._text(cx,y+46,caption,12,w*.46,600,INK))
        for j,n in enumerate([24,48,96]):
            y0=y+65+j*83
            p.append(pen.paper_box(cx-50,y0,100,49,[],kind))
            p.append(pen._text(cx,y0+15,str(n)+' 步',12))
            p.append(pen.token_cell_bar(cx-40,y0+27,80,11,[('',n//8,'#ffffff')],False))
            if j<2:
                points=[(cx,y0+83),(cx,y0+49)]
                p.append(arrow(points if i==0 else points[::-1]))
    return ''.join(p)

def inset(model,x,y,source,assembled):
    w=252
    bars=[f'<path d="M{source[0]:g} {source[1]-17:g} L{x:g} {y+10:g} M{source[0]:g} {source[1]+17:g} L{x:g} {y+248:g}" fill="none" stroke="#8d9fad" stroke-width="1.2" stroke-dasharray="4 4"/>']
    if model in ('patchtst','itransformer'):
        patch=model=='patchtst'
        ffn='Linear → GELU → Linear' if patch else 'Conv1d → GELU → Conv1d'
        tag='片段间自注意力' if patch else '变量间自注意力'
        stack,_,_=pen.vaswani_transformer_stack(x,y,w,attn_label=[tag,'4 heads'],ffn_label=['Feed Forward',ffn],repeat_label='2×',side='right')
        bars.extend([stack,window_diagram(x,y+282,w,model)])
    elif model=='timesnet':bars.append(periods(x,y,w))
    elif model=='timemixer':bars.append(multiscale(x,y,w))
    return ''.join(bars)

def overview(model,task,mode,nodes):
    assembled=mode=='assembled'
    side=model in ('patchtst','itransformer','timesnet','timemixer')
    history=model=='af13' and task=='forecast'
    spec=[col.split() for col in lanes(model,task,assembled)]
    # The inset has its own drawing area and never counts toward the layer depth.
    n=max(map(len,spec))
    width=184 if history else 209 if side else 177
    height=42 if history else 46
    pitch=61 if history else 70
    gap=48 if not side else 79
    X=lambda c:36+width/2+c*(width+gap)
    Y=lambda r:17+height/2+pitch*(n-1-r)
    coords={key:(X(c),Y(r)) for c,col in enumerate(spec) for r,key in enumerate(col) if key!='.'}
    assert set(coords)=={node[0] for node in nodes}, (model,set(coords)^{node[0] for node in nodes})
    w=X(len(spec)-1)+width/2+36 if not side else X(1)+185
    h=Y(0)+height/2+17
    back=[]; edges=[]; blocks=[]
    def band(first,last,color):
        x,y=coords[first];_,y1=coords[last]
        back.append(frame(x-width/2-12,y1-height/2-9,width+24,y-y1+height+18,color,'#bfceda',13))
    if side:
        key={'timesnet':'first' if assembled else 'block','timemixer':'enc' if assembled else 'pdm'}.get(model,'enc')
        x,y=coords[key]
        top=min(y-128,h-(410 if len(spec)==1 else 541))
        if model in ('timemixer','timesnet'):top=min(y-133,h-480)
        back.append(inset(model,X(1)-126,max(12,top),(x+width/2,y),assembled))
    elif history:
        band('enc4' if assembled else 'eac','enc1b' if assembled else 'ed2','#f1f6fc')
        band('dec4' if assembled else 'dac','dec1c' if assembled else 'dd3','#f6f3fc')
    elif model in ('autoformer','fedformer'):
        band('enc','memory','#f1f6fc');band('dec','proj','#f6f3fc')
    elif model=='informer':
        band('att1','memory','#f1f6fc');band('causal','proj','#f6f3fc')
    elif model=='crossformer':
        band('e0','e2','#f1f6fc');band('d0','d2','#f6f3fc')
    elif model=='nonstationary_transformer':
        band('self','proj','#f6f3fc')
    hw=width/2; hh=height/2
    def wire(src,dst):
        a,b=coords[src]; c,d=coords[dst]
        sign=1 if c>a else -1
        from_side=(a+sign*hw,b)
        to_side=(c-sign*hw,d)
        # Ports are placed on the inside of each lane. Keep long state and
        # residual connections outside the corresponding row of operators.
        def outer(s,margin=21):
            xx=a+s*(hw+margin)
            return [(a+s*hw,b),(xx,b),(xx,d),(c+s*hw,d)]
        def bend(offset=0):
            xx=a+sign*(hw+gap/2+offset)
            return [from_side,(xx,b),(xx,d),to_side]
        def lift(shift=0):
            yy=b-hh-(pitch-height)/2
            return [(a,b-hh),(a,yy),(c+shift,yy),(c+shift,d+hh)]
        lite=False
        if history and dst in ('init2','init') and src in ('history','x'):
            points=[(a,b+hh),(a,b+hh+11),(c,b+hh+11),(c,d+hh)]
        elif model=='nonstationary_transformer' and src=='marks':
            points=[(a+hw,b),(a+hw+25,b),(a+hw+25,d+hh+11),(c+40,d+hh+11),(c+40,d+hh)]
        elif model=='nonstationary_transformer' and src=='stats' and dst=='restore':
            points=[(a+hw,b),(a+hw+36,b),(a+hw+36,d),to_side]
        elif model=='nonstationary_transformer' and src=='factors' and dst in ('self','cross'):
            # The modulation factors and encoder memory have distinct cross-attention ports.
            xx=X(1)+hw+12
            yp=Y(5)-12
            points=[(a,b-hh),(a,yp),(xx,yp),(xx,d-12),(c-hw,d-12)]
        elif model=='nonstationary_transformer' and src=='enc' and dst=='cross':
            points=bend(1)
        elif model=='nonstationary_transformer' and src=='x' and dst=='norm':
            points=[(a+hw,b),(a+hw+14,b),(a+hw+14,d+12),(a+hw,d+12)]
        elif model=='nonstationary_transformer' and src=='stats' and dst=='factors':
            points=[from_side,(a-hw-31,b),(a-hw-31,d+11),(c+hw,d+11)]
        elif model=='nonstationary_transformer' and src=='factors' and dst=='enc':
            points=[(a+hw,b-12),(a+hw+25,b-12),(a+hw+25,d),to_side]
        elif model=='nonstationary_transformer' and src=='x' and dst=='raw':
            points=bend(-6)
        elif model=='nonstationary_transformer' and src=='norm' and dst=='init':
            points=[from_side,to_side]
        elif model in ('autoformer','fedformer') and src=='marks':
            xx=X(1)-hw-14
            points=[(a-hw,b),(xx,b),(xx,d+hh+10),(c+(34 if dst=='ee' else -48),d+hh+10),
                    (c+(34 if dst=='ee' else -48),d+hh)]
        elif model in ('autoformer','fedformer') and src=='x' and dst=='avg':
            points=lift(-44)
        elif model in ('autoformer','fedformer') and src=='x' and dst=='trend':
            yy=Y(1)-hh-11
            points=[(a,b-hh),(a,yy),(c-42,yy),(c-42,d+hh)]
        elif src=='avg' and dst=='trend':
            points=[from_side,(a+hw+14,b),(a+hw+14,d+10),(c-hw,d+10)]
        elif src=='dres' and dst=='acc':
            points=lift(-44)
        elif not history and src=='acc' and dst=='sum':
            points=lift(48)
        elif model=='patchtst' and src=='state' and dst=='inv':
            # In a compact panel route through the gap instead of crossing the inset.
            xx=c+hw+16
            points=[(a-hw,b-12),(xx,b-12),(xx,d),(c+hw,d)]
            lite=True
        elif src=='sync':
            xx=a-hw-14
            points=[(a-hw,b),(xx,b),(xx,d+hh+10),(c+55,d+hh+10),(c+55,d+hh)]
        elif model=='crossformer' and src.startswith('d') and dst=='sum' and src!='d2':
            xx=a+hw+(16 if src=='d1' else 30)
            yy=d+(11 if src=='d1' else -8)
            points=[(a+hw,b),(xx,b),(xx,yy),(c+hw,yy)]
        elif model=='dlinear' and dst in ('add','dec'):
            points=lift(-40 if src=='s' else 40)
        elif a==c and all(not(d<y<b and x==a) for x,y in coords.values()):
            points=[(a,b-hh),(c,d+hh)]
        elif a==c:
            direction=1 if src in ('init','init2','trend','de','d0','d1') else -1
            points=outer(direction,30 if src=='pre' and model=='timemixer' else 18)
            lite=True
        elif b==d:
            points=[from_side,to_side]
        elif abs(a-c)>width+gap+1 or abs(b-d)==pitch and model=='dlinear':
            points=lift()
        elif history and dst in ('delta','trend'):
            first=src in ('dd1','dec1a')
            xx=a+hw+(34 if first else 22)
            # Each trend contribution has its own port.
            yy=c+(32 if first else -32)
            dy=d+hh+(pitch-height)/2
            points=[from_side,(xx,b),(xx,dy if not first else dy+5),(yy,dy if not first else dy+5),(yy,d+hh)]
        elif model=='crossformer' and src.startswith('e') and dst.startswith('d'):
            points=bend(8 if src=='e0' else -6)
        elif model=='autoformer' and src=='xd':
            points=[from_side,(a-hw-12,b),(a-hw-12,d),(c+hw,d)]
        else:
            points=bend()
        # Keep the original endpoints machine-readable even for a folded path.
        return f'<g data-src="{src}" data-dst="{dst}">'+arrow(points,lite)+'</g>'

    for key,label,desc,parents in nodes:
        x,y=coords[key]
        kind=semantic(key,label,desc,parents)
        if key=='dec' and side:kind='bypass'
        if model=='dlinear' and key in ('s','t'):kind='linear'
        if history and key=='t':kind='sum'
        if key in ('ln','ln1','enorm','dnorm'):kind='add_norm'
        if model=='timemixer' and key=='enc':kind='ffn'
        if model=='crossformer' and key in ('d0','d1','d2'):kind='attention'
        for parent in parents:edges.append(wire(parent,key))
        # Tensor strips and miniature waveforms are schematic, not observations.
        colors={'fault':'#ffe1d6','input':'#f6fafb','output':'#d4f0e4','sum':'#e4f3ef','bypass':'#ffffff'}
        color=colors.get(kind)
        left=x-hw
        port=kind in ('input','output')
        plus=kind=='sum'
        border='#bb542f' if kind=='fault' else '#536f80' if port else INK
        block=pen.paper_box(left,y-hh,width,height,[],kind,rx=height/2 if port else 7,
                            border_color=border,stroke_w=1.5,fill_color=color,dashed=kind=='bypass')
        pad=0
        if key in ('x','history','out') and kind in ['input','output']:
            block+=spark(left+10,y-11,38,22);pad=41
        elif plus:
            block+=pen.op_circle(left+21,y,'+',10,stroke=INK);pad=30
        elif kind=='fault':
            block+=pen._text(left+14,y,'!',19,weight=700,color='#a9371c');pad=18
        if kind=='attention' and model not in ('timemixer','timesnet') and key!='enc7':
            # Staggered feature planes on the left of the transformer block.
            for i in range(3):
                block+=frame(left+10+i*3,y-6-i*3,17,17,'#fff8e8','#9f632c',2)
            pad=33
        measure=width-pad-14
        block+=pen._text(x+pad/2,y-(9 if desc else 0),label,15 if not history else 14.5,measure,600,INK)
        block+=pen._text(x+pad/2,y+10,desc,12.3,measure,450,'#92381f' if kind=='fault' else '#344e60')
        blocks.append(f'<g class="nn-node" data-node-id="{escape(key)}">'+block+'</g>')
    return svg(w,h,' · '.join(n[1] for n in nodes),back+edges+blocks)
