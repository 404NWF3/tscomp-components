"""Compact bottom-up panels for the component pool, drawn with nn_viz.

Each word in a plan names a drawing; :n binds n consecutive source annotations
to this drawing. In particular two descriptions of parallel computations do
not produce a spurious edge between the two branches. The marks are schematic,
never samples from an experiment. The captions retain the exact axis lengths.
"""
from html import escape
from math import erf, sin, sqrt

from nn_viz import paper_primitives as pen


# Plans are indexed by the same model, slot and site as the code recipes.
# Connector triples below are (source group, target group, type), zero-based.
def _plan(model, slot, site, mode):
    a, solo = mode == 'assembled', mode == 'independent'
    if slot == '1':
        return 'signal:2 pad transpose average trend minus split', [(0, 5, 'skip'), (4, 6, 'trend')]
    if slot == '2':
        return ('signal:3 split extend pair' if a else
                'signal:3 split extend:2 pair'), []
    if slot == '3':
        return 'signal:2 embed:2 add drop out', []
    if slot == '4':
        start = 'pair:2' if site == 'C' else 'in'
        if solo:
            return start + ' dims mismatch fail', []
        return start + ' corr qkv:2 spectrum inverse peaks weighted project out', [(2, 6, 'value')]
    if slot == '5':
        start = 'time:2' if a else 'time'
        end = 'wrong:2 badlayout' if solo else 'time:2'
        return start + ' channel expand gelu contract ' + end, []
    if slot == '6':
        if solo:
            return 'in corr decomp ffn decomp out', [(0, 2, 'skip'), (2, 4, 'skip')]
        return 'in corr season ffn season out', [(0, 1, 'skip'), (2, 3, 'skip')]
    if slot == '7':
        return 'in norm:2 mean broadcast minus', [(1, 4, 'skip')]
    if slot == '8':
        if a:
            return 'in:2 corr ffn stack norm out', [(0, 1, 'skip'), (1, 2, 'skip')]
        return ('in stack:2 heads norm out' if solo else 'in enc enc heads norm out'), []
    if slot == '9':
        return ('pair corr cross ffn sum pair' if solo else
                'pair corr cross ffn sum conv pair'), [(1, 4, 'trend'), (2, 4, 'trend'), (3, 5 if solo else 6, 'season')]
    if slot == '10':
        return ('pair cross ffn sum branches:2 pair' if a else 'pair dec branches:3 pair'), []
    if slot == '11':
        return 'pair add crop out', []
    if slot == '12':
        return 'in linear:2 out', []
    if slot == '13':
        return 'in gelu multiply flatten linear logits', [(0, 2, 'skip')]

    if slot == 'preprocessing':
        if model == 'autoformer':
            return 'signal:3 average split extend:2 ' + ('pair:2' if a else 'pair'), [(0, 2, 'skip')]
        if model == 'fedformer':
            return 'signal:2 average split extend:2 pair', [(0, 2, 'skip')]
        if model == 'dlinear':
            return ('signal:2 average trend minus split' if a else 'signal pad average minus split'), [(0, 3, 'skip'), (2, 4, 'trend')]
        if model == 'crossformer':
            return 'signal transpose exact:2 channel', []
        if model == 'informer':
            return 'signal identity:2 signal', []
        if model == 'itransformer':
            return ('signal mean norm stats out' if a else 'signal mean norm:2 stats out'), []
        if model == 'nonstationary_transformer':
            return 'signal:2 stats norm factors:3 extend ' + ('pair:2' if a else 'pair'), []
        if model == 'patchtst':
            return 'in linear stats norm ' + ('missing out' if a else 'affine out'), []
        if model == 'timemixer':
            if site == 'B':
                return 'in norm denorm out' if a else 'in norm affine denorm out', []
            return ('signal scales norm heads stats scales' if a else
                    'signal scales:2 subsample norm heads scales'), []
        if model == 'timesnet':
            return 'signal mean norm stats out' if a else 'signal mean norm:2 out', []

    if slot == 'embedding_tokenization':
        if model == 'dlinear':
            return 'signal:2 linear out', []
        if model == 'crossformer':
            return 'channel patches flatten linear position reshape position norm', []
        if model == 'itransformer':
            return 'pair transpose tokens linear out', []
        if model == 'patchtst':
            return 'signal pad overlap linear position out', []
        if model == 'timemixer':
            return 'scales:2 embed add scales' if a else 'scales:2 embed:2 add scales', []
        if model == 'timesnet':
            return ('pair embed position linear out' if a else 'in combined drop linear out'), []
        start = 'pair:3' if a else 'pair:2'
        end = 'add drop out' if model == 'autoformer' else 'position drop out'
        return start + ' embed:2 ' + end, []

    if slot == 'encoder':
        if model == 'autoformer':
            if a:
                return 'in qkv spectrum weighted add season fail static:2 absent', [(0, 4, 'skip'), (1, 3, 'value')]
            return 'in qkv spectrum weighted add season channel expand time decomp norm out', [
                (0, 4, 'skip'), (1, 3, 'value'), (5, 9, 'skip')]
        if model == 'fedformer':
            start = 'in qkv:2 query spectrum inverse project' if a else 'in qkv query spectrum inverse project'
            body = ' add season ffn:2 decomp norm out' if a else ' add season channel expand time decomp norm out'
            return start + body, [(0, 6, 'skip'), (7, 9 if a else 10, 'skip')]
        if model == 'dlinear':
            return ('pair:2 transpose parallel pair' if a else 'pair transpose parallel:3 pair'), []
        if model == 'crossformer':
            return ('in attention norm ' + ('transpose:2' if a else 'transpose') +
                    ' router norm merge scales:2'), [(0, 2, 'skip'), (3, 5, 'skip')]
        if model == 'informer':
            return 'in qkv sparse softmax norm conv pool sparse norm out', [
                (0, 4, 'skip'), (6, 8, 'skip'), (1, 3, 'value')]
        if model == 'itransformer':
            return 'in qkv attention norm ffn:2 norm out', [(0, 3, 'skip'), (3, 5, 'skip')]
        if model == 'nonstationary_transformer':
            return 'in qkv attention weighted norm ffn norm norm out', [
                (0, 4, 'skip'), (1, 3, 'value'), (4, 6, 'skip')]
        if model == 'patchtst':
            return 'in attention norm linear linear norm out', [(0, 2, 'skip'), (2, 5, 'skip')]
        if model == 'timemixer':
            return ('scales split mixing:2 ffn add scales' if a else
                    'scales split mixing:2 ffn:2 add scales'), [(0, 4, 'skip')]
        if model == 'timesnet':
            if a:
                return 'in spectrum periods grids kernels crop mixture out', [(0, 6, 'skip')]
            return 'in spectrum:2 periods grids kernels mixture norm', [(0, 6, 'skip')]

    if slot == 'decoder':
        if model in {'dlinear', 'itransformer', 'patchtst', 'timemixer', 'timesnet'}:
            port = {'dlinear':'pair', 'timemixer':'scales'}.get(model, 'in')
            return f'{port} identity{"" if a or model == "timesnet" else ":2"} {port}', []
        if model in {'autoformer', 'fedformer'}:
            start = 'pair:3 corr decomp cross:2 decomp'
            if model == 'fedformer':
                start = ('pair:4' if a else 'pair:3') + ' spectrum decomp cross:2 decomp'
            if model == 'autoformer' and a:
                return start + ' fail static:2 branches:2 absent', [(0, 2, 'skip'), (2, 4, 'skip')]
            return start + ' ffn decomp branches:2 pair', [
                (0, 2, 'skip'), (2, 4, 'skip'), (4, 6, 'skip'), (2, 7, 'trend'), (4, 7, 'trend'), (6, 7, 'trend')]
        if model == 'crossformer':
            return ('pair:2' if a else 'pair') + ' attention heads cross ffn linear add out', []
        if model == 'informer':
            return 'pair:2 causal:2 norm cross:2 norm linear out', [(0, 2, 'skip'), (2, 4, 'skip')]
        if model == 'nonstationary_transformer':
            return 'pair:2 causal norm cross norm norm linear out', [(0, 2, 'skip'), (2, 4, 'skip')]

    if slot == 'postprocessing':
        if model in {'autoformer', 'fedformer'}:
            if model == 'autoformer' and a:
                return 'pair:2 add crop:2 out', []
            return 'pair:2 add crop out' if a else 'pair add:2 crop out', []
        if model == 'dlinear':
            return ('pair:2 add out' if a else 'pair add transpose out'), []
        if model in {'crossformer', 'informer'}:
            return 'in:2 crop out', []
        if model == 'itransformer':
            return ('tokens linear tokens:2 mismatch fail' if a else
                    'tokens linear transpose select denorm out'), []
        if model == 'nonstationary_transformer':
            return ('in stats denorm missing fail' if a else 'in stats denorm crop out'), []
        if model == 'patchtst':
            return ('in reshape linear transpose affine missing fail' if a else
                    'in reshape flatten linear transpose denorm out'), []
        if model == 'timemixer':
            return ('scales:2 linear transpose sum out' if a else 'scales linear linear transpose sum out'), []
        if model == 'timesnet':
            return 'in linear stats denorm crop', []
    raise ValueError(f'No focus plan for {model}/{slot}/{site}/{mode}')


INK, SLATE = '#203854', '#53697c'
BLUE, TEAL, PURPLE, GOLD, RED = '#22669f', '#097866', '#7155af', '#a15317', '#b82b46'
SKY, MINT, LILAC, PEACH, ROSE = '#afd9f6', '#90dcca', '#d6c8f6', '#fccb93', '#fad0d6'
X = 75


def _path(d, color=SLATE, width=1.5, fill='none'):
    return (f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" '
            'stroke-linecap="round" stroke-linejoin="round"/>')


def _bar(x, y, w, groups, h=12):
    return pen.token_cell_bar(x-w/2, y-h/2, w, h, [('', n, c) for n, c in groups], show_labels=False)


def _box(x, y, w, text, kind='linear', border=PURPLE, h=26, size=13):
    return pen.paper_box(x-w/2, y-h/2, w, h, text, kind=kind, border_color=border,
                         stroke_w=1.3, rx=5, font_size=size)


def _grid(x, y, cols, rows, color=SKY, step=6, axis='v'):
    """A slice through a tensor. The tinted feature follows an axis swap."""
    parts = []
    for r in range(rows):
        for c in range(cols):
            mark = (c == 1 if axis == 'v' else r == 1)
            fill = (BLUE if color == SKY else PURPLE if color == LILAC else RED) if mark else color
            if axis in ['sparse', 'causal', 'attention']:
                weight = (2*c+r*r+3*r*c) % 5
                fill = ['#fff0db', '#ffdfb8', '#fdc27a', '#f69844', '#bb5c24'][weight]
                if (axis == 'sparse' and r in (1, 3)) or (axis == 'causal' and c > r*cols/rows):
                    fill = '#dde5ed'
            sx, sy = x+(c-cols/2)*step, y+(r-rows/2)*step
            parts.append(f'<rect x="{sx:g}" y="{sy:g}" width="{step-1}" height="{step-1}" rx="0.75" fill="{fill}"/>')
    return ''.join(parts)


def _wave(x, y, width, color, values=None, h=24):
    return pen.sparkline_waveform(x-width/2, y-h/2, width, h, values, dashed_box=False, stroke=color)


def _glyph(kind, y):
    x = X
    if kind in {'in','out','pair','embed','parallel','branches'}:
        if kind == 'in':
            return _bar(x, y, 90, [(3, SKY), (3, '#d2e8fb'), (3, SKY)], 17)
        if kind == 'out':
            return _bar(x, y, 90, [(3, MINT), (3, '#c8eee6'), (3, MINT)], 17)
        if kind == 'pair':
            return _bar(x-25, y, 42, [(4, SKY)], 16) + _bar(x+25, y, 42, [(4, MINT)], 16)
        labels = {'embed': ('Conv', 'Time'), 'parallel': ('Wₛ', 'Wₜ'), 'branches': ('s', 't')}[kind]
        return (_box(x-25, y, 44, labels[0], 'ffn', BLUE) +
                _box(x+25, y, 44, labels[1], 'decomp', TEAL))
    if kind in {'time', 'channel', 'expand', 'contract', 'wrong', 'badlayout'}:
        axis = pen._text(103, y, 'T × C' if kind == 'time' else 'C × T', 11, 33,
                         600, RED if kind in ('wrong', 'badlayout') else SLATE, 'start')
        if kind == 'time':
            return _grid(x, y, 4, 6, SKY, 6, 'v') + axis
        if kind == 'expand':
            return _grid(x, y, 6, 8, LILAC, 6, 'h') + axis
        if kind in {'wrong', 'badlayout'}:
            return _grid(x, y, 6, 4, ROSE, 6, 'h') + axis
        return _grid(x, y, 6, 4, SKY, 6, 'h') + axis
    if kind == 'transpose':
        return _grid(46, y, 3, 5) + _grid(103, y, 5, 3, SKY, 6, 'h') + pen.ortho_arrow(
            [(62, y), (82, y)], color=SLATE, marker='parr-gray')
    if kind == 'gelu':
        u = [i/10 for i in range(-30, 31)]
        return (_path(f'M43 {y+8}h64M75 {y+14}v-28', '#9eb9c2', 1) +
                _wave(75, y-1, 68, TEAL, [z*(1+erf(z/sqrt(2)))/2 for z in u], 28))
    if kind == 'season':
        return _wave(x, y, 88, BLUE, [sin(i/2.6) for i in range(56)], 25)
    if kind in {'signal', 'trend', 'inverse'}:
        trend = [sin(i/7)+i/16 for i in range(58)] if kind == 'trend' else None
        return _wave(x, y, 98, BLUE if kind == 'signal' else TEAL, trend, 28)
    if kind == 'split':
        a = [sin(i/2.6) for i in range(42)]
        b = [sin(i/8)+i/18 for i in range(42)]
        return (_wave(x-25, y, 44, BLUE, a, 21) + _wave(x+25, y, 44, TEAL, b, 20) +
                _path(f'M75 {y-9}v18', '#b4c9d9', 1))
    if kind in {'average', 'pool'}:
        return (_bar(x, y, 90, [(3, '#e5eff8'), (4, MINT), (3, '#e5eff8')]) +
                _path(f'M57 {y-9}v-4h36v4', TEAL))
    if kind in {'pad', 'exact', 'tokens', 'select', 'crop', 'flatten', 'patches', 'drop'}:
        groups = {
            'pad': [(2, PEACH), (6, SKY), (2, PEACH)], 'exact': [(8, SKY)],
            'tokens': [(7, SKY), (4, LILAC)], 'select': [(7, MINT), (4, '#ebeff3')],
            'crop': [(6, '#ebeff3'), (3, MINT)], 'flatten': [(4, SKY), (4, LILAC), (4, MINT)],
            'patches': [(2, SKY), (2, MINT), (2, SKY), (2, MINT)],
            'drop': [(2, SKY), (1, '#ffffff'), (2, SKY), (1, '#ffffff'), (2, SKY)]}
        return _bar(x, y, 94, groups[kind], 16)
    if kind == 'overlap':
        return ''.join(_bar(x-24+24*i, y-10+10*i, 48, [(2, a), (2, b)], 8)
                       for i, (a,b) in enumerate(((SKY,MINT),(MINT,LILAC),(LILAC,PEACH))))
    if kind == 'extend':
        return _bar(x, y-8, 84, [(6, SKY), (3, '#ffffff')]) + _bar(x, y+8, 84, [(6, MINT), (3, PEACH)])
    if kind in {'scales', 'subsample'}:
        return ''.join(_bar(x, y-11+11*i, 84//(2**i), [(8//(2**i), c)], 8)
                       for i,c in enumerate((SKY,LILAC,MINT)))
    if kind == 'mixing':
        return ''.join(_bar(47, y-11+11*i, 42//(2**(2-i)), [(2**i, SKY)], 7) +
                       _bar(103, y-11+11*i, 42//(2**i), [(4//(2**i), MINT)], 7)
                       for i in range(3))
    if kind in {'add','sum','minus','multiply'}:
        return pen.op_circle(x, y, {'minus':'−', 'multiply':'×'}.get(kind,'+'),
                             12, fill='#e3f8ef', stroke=TEAL)
    if kind == 'combined':
        return (_box(35, y, 35, 'Conv', 'ffn', BLUE, size=11) +
                _box(76, y, 35, 'Time', 'decomp', TEAL, size=11) +
                _box(117, y, 35, 'Pos', 'linear', PURPLE, size=11))
    if kind == 'position':
        return (_wave(x-33, y, 31, PURPLE, [sin(i/4) for i in range(36)], 19) +
                _path(f'M58 {y}h6', PURPLE) + pen.op_circle(x, y, '+', stroke=PURPLE))
    if kind == 'qkv':
        return ''.join(_box(tx, y, 26, t, k, c, 24) for tx,t,k,c in
                       ((42,'Q','ffn',BLUE),(75,'K','linear',PURPLE),(108,'V','decomp',TEAL)))
    if kind in {'spectrum','peaks','logits'}:
        bars = (6,11,24,14,7,9,17,11,5,7,21,10,7,5,4)
        return ''.join(_path(f'M{33+i*6} {y+12}v-{h}', GOLD if h>15 else '#89b6e1', 3.7)
                       for i,h in enumerate(bars))
    if kind in {'sparse', 'causal', 'attention'}:
        return _grid(x, y, 8, 5, step=7, axis=kind)
    if kind in {'grids', 'kernels'}:
        return ''.join(_grid(43+i*32, y, *shape, color=c, step=5)
                       for i,(shape,c) in enumerate(zip([(3,6),(4,4),(6,3)] if kind == 'grids' else
                                                         [(2,2),(4,4),(6,6)], (SKY,LILAC,ROSE))))
    if kind == 'identity':
        return pen.up_arrow(x, y+19, y-19, color=BLUE, marker=None)
    if kind in {'missing', 'mismatch', 'fail'}:
        return pen.op_circle(x, y, '×' if kind=='fail' else '!', 12, fill='#fff1f1', stroke=RED)
    if kind in {'absent', 'static'}:
        return pen.paper_box(30, y-12, 90, 24, '∅' if kind == 'absent' else '…', dashed=True,
                             font_size=15, border_color='#98a4b0', fill_color='#f7f8fa', stroke_w=1.2)
    operators = {
        'corr': ('AutoCorr','attention',GOLD), 'cross': ('Cross','attention',GOLD),
        'mixture': ('Σ wᵢ · Xᵢ','attention',GOLD), 'softmax': ('Softmax','attention',GOLD),
        'weighted': ('Σ wᵢ · Vᵢ','attention',GOLD), 'query': ('Q','attention',GOLD),
        'periods': ('T₁   T₂   T₃','attention',GOLD), 'router': ('Router','attention',GOLD),
        'mean': ('μ','add_norm',GOLD), 'stats': ('μ    σ','add_norm',GOLD),
        'norm': ('Norm','add_norm',GOLD), 'denorm': ('× σ + μ','add_norm',GOLD),
        'affine': ('Affine','add_norm',GOLD), 'factors': ('τ     δ','add_norm',GOLD),
        'broadcast': ('Repeat','decomp',TEAL), 'decomp': ('+   Decomp','decomp',TEAL),
        'linear': ('Linear','linear',PURPLE), 'conv': ('Conv1d','embedding',RED),
        'project': ('Projection','linear',PURPLE), 'ffn': ('FFN','ffn',BLUE),
        'enc': ('Encoder','ffn',BLUE), 'dec': ('Decoder','ffn',BLUE),
        'stack': ('Encoder ×2','ffn',BLUE), 'heads': ('Heads','ffn',BLUE),
        'merge': ('Merge','decomp',TEAL), 'reshape': ('Reshape','ffn',BLUE),
        'dims': ('shape','ffn',BLUE)}
    return _box(x, y, 92, *operators[kind])


# Vertical extents of the ink, same coordinates as the native nn_viz strokes.
HEIGHTS = {
    'in': 17, 'out': 17, 'pair': 16, 'time': 36, 'channel': 24, 'expand': 48,
    'contract': 24, 'wrong': 24, 'badlayout': 24, 'transpose': 30, 'signal': 24,
    'average': 24, 'split': 20, 'season': 22, 'scales': 30, 'subsample': 30,
    'mixing': 30, 'overlap': 28, 'extend': 28, 'sparse': 35, 'causal': 35,
    'attention': 35, 'grids': 30, 'kernels': 30, 'position': 22, 'gelu': 28,
    'qkv': 24, 'identity': 38, 'add': 24, 'minus': 24, 'multiply': 24, 'sum': 24,
    **{k:16 for k in 'pad exact tokens select crop flatten patches drop'.split()},
}
DOUBLE = {'pair', 'embed', 'parallel', 'branches', 'split', 'mixing'}
WARN = {'wrong', 'badlayout', 'mismatch', 'missing', 'fail'}


def _connect(before, after, bypass=''):
    """Route a matching fork/join instead of arrows into empty space."""
    src, y0, _ = before
    dst, y1, _ = after
    bottom, top = y0-HEIGHTS.get(src,26)/2, y1+HEIGHTS.get(dst,26)/2
    if dst == 'identity' or src == 'identity':
        return pen.up_arrow(X, bottom, top, color=BLUE, marker='parr-blue' if src == 'identity' else None)
    if dst == 'qkv':
        return pen.qkv_split_arrow(X, bottom, 26.5, top, 97)
    if src == 'combined' or dst == 'combined':
        ports = (35, 76, 117)
        if src == 'combined':
            split = bottom - 6
            return (''.join(pen.ortho_arrow([(tx, bottom), (tx, split), (X, split)], color=SLATE,
                                            marker=None) for tx in ports) +
                    pen.up_arrow(X, split, top, color=SLATE, marker='parr-gray'))
        return pen.qkv_split_arrow(X, bottom, 16, top, 118)
    if src == 'qkv':
        ports = [42] if dst == 'query' else [42, 75] if bypass == 'value' else [42, 75, 108]
        return ''.join(pen.ortho_arrow([(tx, bottom), (X+(tx-X)*.66, top)], color=SLATE,
                                       marker='parr-gray') for tx in ports)
    static = src in {'fail','static'} or dst == 'absent'
    color, marker = (RED, 'parr-crimson') if dst in WARN else (SLATE, 'parr-gray')
    def route(points, head=True):
        return pen.ortho_arrow(points, color=color, stroke_w=1.5, dashed=static,
                               radius=4, marker=marker if head else None)
    if bypass in ('trend', 'season'):
        target = 50 if bypass == 'trend' else 100
        return route([(X, bottom), (X, top+12), (target, top+12), (target, top)])
    start = (50,100) if src in DOUBLE else (X,)
    end = (50,100) if dst in DOUBLE else (X,)
    mid = top + (bottom-top)*.62
    if start == end:
        return ''.join(route([(p, bottom), (p, top)]) for p in start)
    if len(start) == 1:
        return ''.join(route([(X,bottom),(X,mid),(p,mid),(p,top)]) for p in end)
    return (''.join(route([(p,bottom),(p,mid),(X,mid)], False) for p in start) +
            route([(X,mid),(X,top)]))


def _bypass(rows, source, target, branch):
    op, start, _ = rows[source]
    dest, end, _ = rows[target]
    left = branch in ('skip', 'season')
    outer = 10 if left else 139
    s = X - (25 if op in DOUBLE else 0) if left else (108 if branch == 'value' else X)
    if branch == 'trend':
        s = X + (25 if op in DOUBLE else 0)
    edge = 12 if dest in ('add','sum','minus','multiply') else 46
    if dest in ('split','pair') and branch in ('trend','season'):
        tx = 50 if branch == 'season' else 100
        top = end + HEIGHTS[dest]/2
        y = start - HEIGHTS.get(op,26)/2 - 6
        return pen.ortho_arrow([(s,y), (outer,y), (outer,top+12), (tx,top+12), (tx,top)],
                               color=TEAL if tx == 100 else BLUE, stroke_w=1.5, radius=5,
                               marker='parr-gray')
    color = SLATE if left else TEAL
    y = start - HEIGHTS.get(op,26)/2 - 5
    source_path = [(s,start-12), (s,y)] if branch == 'value' else [(s,y)]
    return pen.ortho_arrow(source_path + [(outer,y), (outer,end), (X-edge if left else X+edge,end)],
                           color=color, stroke_w=1.5, radius=6, marker='parr-gray')


def focus(steps, mode, model='', component='', site='A'):
    """Return a self-contained, sanitized-by-build SVG. No model is executed."""
    if model and component:
        plan, branches = _plan(model, str(component), site, mode)
    else:
        plan, branches = 'in ' + 'reshape '*(len(steps)-2) + 'out', []
    groups = []
    offset = 0
    for token in plan.split():
        kind, _, n = token.partition(':')
        count = int(n or 1)
        groups.append((kind, range(offset, offset+count)))
        offset += count
    if offset != len(steps):
        raise ValueError(f'Focus recipe drift: {model}/{component}/{site}/{mode} expected {offset}, got {len(steps)}')
    rows = []
    height = 11
    for kind, indices in reversed(groups):
        line_height = max(HEIGHTS.get(kind,26), len(indices)*21)
        rows.append((kind, height+line_height/2, indices))
        height += line_height + (24 if kind in DOUBLE or kind in ('qkv','combined') else 18)
    height = int(rows[-1][1]+max(HEIGHTS.get(rows[-1][0],26),len(rows[-1][2])*21)/2+11)
    rows.reverse()
    label = escape(' → '.join(steps))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 390 {height}" role="img" '
             f'aria-label="{label}"><title>{label}</title>',
             '<desc>张量网格和曲线为示意，维度以注释为准。</desc>', pen.paper_defs()]
    for i, (before, after) in enumerate(zip(rows,rows[1:])):
        bypass = next((edge for source, target, edge in branches if
                       (edge == 'value' and source == i) or
                       (edge in ('season', 'trend') and target == i+1 and after[0] in ('pair','split'))), '')
        parts.append(_connect(before, after, bypass))
    for args in branches:
        parts.append(_bypass(rows, *args))
    for row, (kind, y, indices) in enumerate(rows):
        parts.append(_glyph(kind, y))
        warning = kind in WARN
        port = row == 0 or row == len(rows)-1
        color = RED if warning else SLATE if kind in ('absent','static') else INK
        for j, i in enumerate(indices):
            cy = y+((len(indices)-1)/2-j)*21
            line = pen._text(151, cy, steps[i], size=15.3, width=232, weight=600 if port else 500,
                             color=color, anchor='start')
            parts.append(line.replace('<text ', f'<text data-step="{i}" ', 1))
    return ''.join(parts) + '</svg>\n'
