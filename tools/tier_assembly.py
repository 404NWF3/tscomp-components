"""Reviewed, bottom-up Tier 2 forecast diagrams.

Read against 02_models_components/*/components/assembled_model.py and sub_*.py.
Sizes illustrate the 96 -> 24 example in verify_coarse.build_native_model,
which run_tier2_fine_equiv_loop.py calls. No model code runs during export.
A numbered block is a file's contribution at a particular location, not a
claim that a new module was instantiated. Letters distinguish repeated uses.
Plain blocks show inputs, saved values and glue in the assembly itself.
"""
from html import escape
from nn_viz import paper_primitives as pen

INK = '#243c4b'
MUTED = '#456071'
H, PITCH = 44, 67
COLORS = {'input': '#f5fafb', 'output': '#d4f0e4', 'state': '#eff5fa',
          'skip': '#ffffff', 'sum': '#e1f5ef', 'glue': '#f7f8fb'}


def _id(k):
    value = str(k)
    if not value[0].isdigit():
        return value
    digits = value.rstrip('bcd')
    return 's' + digits.zfill(2) + value[len(digits):]


class _Plate:
    """Grid coordinates count upward. Routes use ports on the actual boxes."""
    def __init__(self, title, width=178, gap=46):
        self.title, self.w, self.pitch = title, width, width + gap
        self.boxes, self.wires, self.bands = {}, [], []

    def node(self, k, col, row, kind, title, detail):
        key = _id(k)
        assert key not in self.boxes
        self.boxes[key] = (col, row, kind, title, detail)

    def start(self, col=0, shape='[B, 96, 7]'):
        self.node('x', col, 0, 'input', '历史序列', shape)

    def end(self, col, row):
        self.node('y', col, row, 'output', '未来 24 步', '[B, 24, 7]')

    def chain(self, *keys):
        for a, b in zip(keys, keys[1:]):
            self.link(a, b)

    def link(self, a, b, route='auto', *, start=0, end=0, rail=22, state=False):
        # start/end shift a port along the box edge. A rail is measured from
        # the outer edge, never the centre, so changes in width preserve gaps.
        self.wires.append((_id(a), _id(b), route, start, end, rail, state))

    def band(self, first, last, color='#f0f5fc', *, twice=False, include=()):
        self.bands.append(([_id(k) for k in (first, last, *include)], color, twice))

    def _points(self, a, b, route, start, end, rail):
        x, y = self.centres[a]
        u, v = self.centres[b]
        w, h = self.w/2, H/2
        sign = 1 if u > x else -1
        if route == 'auto':
            if x == u:
                return [(x+start, y-h), (u+end, v+h)]
            if y == v:
                return [(x+sign*w, y+start), (u-sign*w, v+end)]
            route = 'lift' if y-v == PITCH else 'side'
        if route == 'lift':
            t = y - PITCH/2
            return [(x+start, y-h), (x+start, t), (u+end, t), (u+end, v+h)]
        if route == 'side':
            t = x + sign*(w+rail)
            return [(x+sign*w, y+start), (t, y+start), (t, v+end), (u-sign*w, v+end)]
        if route == 'elbow':
            return [(x+start, y-h), (x+start, v+end), (u-sign*w, v+end)]
        if route == 'turn':
            return [(x+sign*w, y+start), (u+end, y+start), (u+end, v+h)]
        if route in ('left', 'right'):
            side = 1 if route == 'right' else -1
            t = (max(x,u)+w+rail) if side > 0 else (min(x,u)-w-rail)
            return [(x+side*w, y+start), (t, y+start), (t, v+end), (u+side*w, v+end)]
        raise ValueError(route)

    def _block(self, key, kind, title, detail):
        x, y = self.centres[key]
        left = x - self.w/2
        port = kind in ('input', 'output')
        edge = '#587280' if kind in COLORS else INK
        block = pen.paper_box(left, y-H/2, self.w, H, [], kind, rx=H/2 if port else 7,
                              stroke_w=1.45, border_color=edge, fill_color=COLORS.get(kind),
                              dashed=kind == 'skip')
        pad = 0
        if key.startswith('s') and key[1:3].isdigit():
            pad = 31
            block += f'<circle cx="{left+19:g}" cy="{y:g}" r="12" fill="#ffffff" fill-opacity=".82"/>'
            block += pen._text(left+19, y, key[1:3], 13.5, 21, 650, INK)
        elif port:
            pad = 40
            block += pen.sparkline_waveform(left+11, y-10, 34, 20, dashed_box=False, stroke='#09776c')
        elif kind == 'sum':
            pad = 26
            block += pen.op_circle(left+18, y, '+', 10, stroke=INK)
        usable = self.w-pad-14
        block += pen._text(x+pad/2, y-9, title, 15, usable, 600, INK)
        block += pen._text(x+pad/2, y+10, detail, 12.8, usable, 450, MUTED)
        return f'<g class="nn-node" data-node-id="{key}">{block}</g>'

    def render(self):
        top = max(r for _, r, *_ in self.boxes.values())
        self.centres = {k: (42+self.w/2+c*self.pitch, 16+H/2+(top-r)*PITCH)
                        for k, (c, r, *_) in self.boxes.items()}
        width = max(x for x, y in self.centres.values()) + self.w/2 + 42
        height = 32 + H + PITCH*top
        title = escape(self.title + ' · 预测路径自下而上 · 数字对应 sub 文件')
        chunks = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {height:g}" '
                  f'role="img" aria-label="{title}"><title>{title}</title>', pen.paper_defs()]
        badges = []
        for keys, color, repeated in self.bands:
            xs, ys = zip(*(self.centres[k] for k in keys))
            left, top = min(xs)-self.w/2-10, min(ys)-H/2-9
            w, h = max(xs)-min(xs)+self.w+20, max(ys)-min(ys)+H+18
            chunks.append(pen.paper_box(left, top, w, h, [], rx=13, fill_color=color,
                                        border_color='#cdd9e3', stroke_w=1.1))
            if repeated:
                x, y = left+w-16, top+2
                badges.append(pen.paper_box(x-14, y-9, 28, 18, [], rx=9, fill_color=INK, stroke_w=0))
                badges.append(pen._text(x, y, '2×', 13, 22, 650, '#ffffff'))
        for a, b, route, start, end, rail, state in self.wires:
            points = self._points(a, b, route, start, end, rail)
            line = pen.ortho_arrow(points, '#64748b' if state else INK, 1.5 if state else 1.75,
                                   dashed=state, radius=5, marker='parr-gray' if state else 'parr-black')
            if self.title == 'Nonstationary Transformer' and (a, b) in (
                ('s01', 's16'), ('s02', 's11'), ('s02', 's12')
            ):
                # Knock out the line behind a crossing, so it is not read as a junction.
                line = pen.ortho_arrow(points, '#ffffff', 5.5, radius=5, marker='') + line
            chunks.append(f'<g data-src="{a}" data-dst="{b}">{line}</g>')
        for key, (_, _, kind, label, detail) in self.boxes.items():
            chunks.append(self._block(key, kind, label, detail))
        chunks.extend(badges)
        return ''.join(chunks) + '</svg>\n'


def _dlinear():
    p = _Plate('DLinear')
    n = p.node
    p.start(.5)
    n(1, .5, 1, 'linear', '输入投影', 'Linear · 7 → 7')
    n(2, .5, 2, 'decomp', '移动平均分解', '窗口 25 · 残差与趋势')
    p.chain('x', 1, 2)
    # sub_03 and sub_04 take / return tuples. Each branch here is one
    # member of the pair flowing through the same function call.
    for c, name, a, b, dx in [(0, '季节', 3, 4, -42), (1, '趋势', '3b', '4b', 42)]:
        n(a, c, 3, 'preprocess', name+'项换轴', '[B, 7, 96] · 逐通道')
        n(b, c, 4, 'linear', name+'线性层', '96 → 24 · 通道共享')
        p.link(2, a, start=dx)
        p.link(a, b)
        p.link(b, 5, end=dx)
    n(5, .5, 5, 'skip', '解码透传', '保留两路预测')
    n(6, .5, 6, 'sum', '双路重构', '季节 + 趋势 · 换轴')
    p.end(.5, 7)
    p.chain(5, 6, 'y')
    return p


def _patchtst():
    p = _Plate('PatchTST')
    n = p.node
    p.start(shape='[B, 96, 64]')
    n(1, 0, 1, 'linear', '输入投影', 'Linear · 64 → 7')
    n(2, 0, 2, 'add_norm', 'RevIN', '逐变量标准化 + 仿射')
    n('stats', 1, 2, 'state', '保存归一化状态', '均值、标准差与仿射参数')
    n(3, 0, 3, 'preprocess', '末端复制', '换轴后补齐 · 96 → 104')
    n(4, 0, 4, 'embedding', '滑窗投影', '窗长 16 · 步长 8')
    n('shape', 1, 4, 'state', '片段形状', '7 个变量 × 12 个片段')
    n(5, 0, 5, 'embedding', '通道独立分组', '[B × 7, 12, 64]')
    n(6, 0, 6, 'embedding', '片段位置编码', '加入可学习位置向量')
    n(7, 0, 7, 'attention', '片段自注意力 ×2', '4 头 · 残差 + 前馈')
    n('reshape', 0, 8, 'glue', '还原变量轴', '[B, 7, 12, 64]')
    n(8, 0, 9, 'skip', '解码透传', '保留全部片段')
    n(9, 0, 10, 'linear', '展平预测头', '共享线性层 · 768 → 24')
    n(10, 0, 11, 'add_norm', 'RevIN 逆变换', '逆仿射 · 还原尺度')
    p.end(0, 12)
    p.chain('x', 1, 2, 3, 4, 5, 6, 7, 'reshape', 8, 9, 10, 'y')
    p.link(2, 'stats', state=True)
    p.link('stats', 10, 'right', state=True)
    p.link(4, 'shape', state=True)
    p.link('shape', 'reshape', 'elbow', start=-42, state=True)
    return p


def _autoformer():
    p = _Plate('Autoformer', 173)
    n = p.node
    p.start()
    n(1, 1, 1, 'decomp', '序列分解', '季节残差 + 移动平均')
    n('dec', 2, 1, 'input', '解码输入', '仅读取张量形状')
    n(2, 1, 2, 'decomp', '补齐解码窗口', '季节补零 · 趋势补均值')
    n('trend', 2, 3, 'state', '趋势初值', '[B, 72, 7]')
    for c, a, b, role, length in [(0, 3, 4, '编码', 96), (1, '3b', '4b', '解码', 72)]:
        n(a, c, 3, 'embedding', role+'数值卷积', f'Conv1d · {length} 步')
        n(b, c, 4, 'embedding', role+'时间嵌入', '加时间特征 · Dropout')
    n(5, 0, 5, 'attention', '编码自相关', 'FFT · 时延聚合')
    n(6, 0, 6, 'decomp', '渐进分解', '两次分解 + 卷积前馈')
    n(7, 0, 7, 'add_norm', '季节归一化', 'LayerNorm 后去均值')
    n(8, 1, 5, 'attention', '解码自相关', '季节序列 · 时延聚合')
    n(10, 1, 6, 'decomp', '自相关后分解', '保留季节项与趋势 1')
    n(9, 1, 7, 'attention', '交叉相关', '读取编码器输出')
    n('10b', 1, 8, 'decomp', '交叉后分解', '前馈 · 汇总三次趋势')
    n(11, 2, 8, 'linear', '趋势残差投影', 'Conv1d · 64 → 7')
    n('acc', 2, 9, 'sum', '趋势累加', '初值 + 趋势残差')
    n(12, 1, 9, 'linear', '季节项预测', '季节归一化 + Linear')
    n(13, 1, 10, 'sum', '双路重构', '两项相加 · 末 24 步')
    p.end(1, 11)
    p.chain('x', 3, 4, 5, 6, 7, 9)
    p.link('x', 1, 'turn')
    p.link('x', 2, 'side', start=-11, state=True)
    p.chain(1, 2, '3b', '4b', 8, 10, 9, '10b', 12, 13, 'y')
    p.link('dec', 2, 'side', end=10, state=True)
    p.link(2, 'trend', 'turn', start=-10)
    p.link('trend', 'acc', 'right')
    p.chain('10b', 11, 'acc')
    p.link('acc', 13, end=48)
    p.link(4, 6, 'left')
    p.link('4b', 10, 'right', rail=16, end=8)
    p.link(10, '10b', 'right', rail=16, start=-8, end=10)
    p.band(5, 6, twice=True)
    p.band(8, '10b', '#f6f3fc')
    return p


def _timesnet():
    p = _Plate('TimesNet', 168)
    n = p.node
    p.start(1)
    n(1, 1, 1, 'add_norm', '逐变量标准化', '保存均值与标准差')
    n(2, 1, 2, 'embedding', '数值卷积', 'Conv1d · 7 → 64')
    n(3, 0, 3, 'embedding', '固定位置编码', '按数值序列长度截取')
    n('calendar', 2, 2, 'input', '时间标记', '[B, 96, 4]')
    n(4, 2, 3, 'embedding', '时间嵌入', '时间特征投影')
    n(5, 1, 4, 'embedding', '三路相加', '数值 + 位置 + 时间')
    n(6, 1, 5, 'linear', '扩展时间轴', 'Linear · 96 → 120')
    n(7, 0, 6, 'attention', '周期检测', 'rFFT · 选择 3 个频率')
    n('split', 1, 6, 'glue', '按周期分支', '共享 120 步输入')
    p.chain('x', 1, 2, 5, 6, 'split')
    p.link(2, 3, 'turn', state=True)
    p.link(3, 5, end=-45)
    p.chain('calendar', 4)
    p.link(4, 5, end=45)
    p.link(6, 7, 'turn')
    p.link(7, 'split')
    for c, a, b in [(0, 8, 9), (1, '8b', '9b'), (2, '8c', '9c')]:
        n(a, c, 7, 'preprocess', f'第 {c+1} 路折叠', '补齐 · 一维转二维')
        n(b, c, 8, 'ffn', 'Inception 2D', '多核卷积 · 展平裁剪')
        p.link('split', a, start=(c-1)*43)
        p.link(a, b)
        p.link(b, 10, end=(c-1)*43)
    n(10, 1, 9, 'attention', '周期加权融合', 'Softmax · 幅度权重')
    n(11, 1, 10, 'add_norm', '残差与归一化', '相加 · LayerNorm')
    n(12, 1, 11, 'skip', '解码透传', '保留 120 步')
    n(13, 1, 12, 'linear', '特征投影', 'Linear · 64 → 7')
    n(14, 1, 13, 'add_norm', '还原尺度', '取末 24 步 · 乘 σ 加 μ')
    p.end(1, 14)
    p.chain(10, 11, 12, 13, 14, 'y')
    p.link(7, 10, 'left', rail=17, state=True)
    p.link(6, 11, 'right', rail=p.pitch+20)
    p.link(1, 14, 'left', rail=p.pitch+34, state=True)
    p.band(7, 11, twice=True, include=('9c',))
    return p


def _timemixer():
    # In channel_independence=1, sub_04's second output is None. Its first
    # output is discarded. Embeddings read organized_values directly.
    p = _Plate('TimeMixer')
    n = p.node
    p.start(shape='96 步 · 数值与时标')
    n(1, 0, 1, 'decomp', '多尺度下采样', '均值池化 · 96 / 48 / 24')
    n(2, 0, 2, 'add_norm', '逐尺度标准化', '各自保留统计量')
    n(3, 0, 3, 'embedding', '通道独立展开', '并入批次 · 重复时标')
    n(4, 1, 3, 'skip', '预分解透传', '通道独立 · 趋势为 None')
    n(5, 0, 4, 'embedding', '逐尺度数值卷积', '共享 Conv1d · 1 → 64')
    n(6, 0, 5, 'embedding', '叠加时间嵌入', '三尺度 · Dropout')
    n(7, 0, 6, 'decomp', 'PDM 序列分解', '移动平均 · 季节与趋势')
    n(8, 0, 7, 'skip', '跨变量混合透传', '两组尺度分别保留')
    n(9, 0, 8, 'ffn', '季节向下混合', '96 → 48 → 24')
    n(10, 1, 8, 'ffn', '趋势向上混合', '24 → 48 → 96')
    n(11, 0, 9, 'add_norm', '同尺度重组', '两路相加 · MLP + 残差')
    n(12, 0, 10, 'linear', '多尺度预测', '投影至 24 步 · 还原变量')
    n(13, 0, 11, 'skip', '趋势重构透传', '保留三尺度预测')
    n(14, 0, 12, 'sum', '尺度求和', '堆叠后沿尺度轴求和')
    n(15, 0, 13, 'add_norm', '还原原始尺度', '逆仿射 · 原尺度统计量')
    p.end(0, 14)
    p.chain('x', 1, 2, 3, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 'y')
    p.link(1, 3, 'right', end=13, state=True)
    p.link(3, 4)
    p.link(3, 6, 'right', rail=16, start=-13, state=True)
    p.link(4, 13, 'right', state=True)
    p.link(6, 11, 'left', rail=16)
    p.link(8, 10, start=40)
    p.link(10, 11, end=40)
    p.link(2, 15, 'left', rail=33, state=True)
    p.band(7, 11, twice=True, include=(10,))
    return p


def _itransformer():
    p = _Plate('iTransformer', 164)
    n = p.node
    p.start(1)
    n(1, 1, 1, 'add_norm', '逐变量标准化', '保存均值和标准差')
    n('marks', 2, 2, 'input', '时间标记', '[B, 96, 4]')
    n(2, 1, 2, 'embedding', '变量轴前置', '数值与时标各自换轴')
    n(3, 1, 3, 'embedding', '拼接变量与时标', '7 + 4 个 token')
    n(4, 1, 4, 'linear', '时间窗投影', '96 → 64 · Dropout')
    n(5, 1, 5, 'attention', '多头投影', '逐变量生成 Q K V')
    for c, name in enumerate(('Q', 'K', 'V')):
        n(name, c, 6, 'state', name, '[B, 11, 4, 16]')
        p.link(5, name, start=(c-1)*44)
        p.link(name, 6, end=(c-1)*44)
    n(6, 1, 7, 'attention', '变量间自注意力', '权重聚合 + 输出投影')
    n(7, 1, 8, 'ffn', '残差前馈', '卷积 · 两次归一化')
    n(8, 1, 9, 'add_norm', '编码器末端', 'LayerNorm')
    n(9, 1, 10, 'skip', '解码透传', '保留 11 个 token')
    n(10, 1, 11, 'linear', '时间预测头', '64 → 24 · 留 7 项')
    n(11, 1, 12, 'add_norm', '还原尺度', '乘标准差 · 加回均值')
    p.end(1, 13)
    p.chain('x', 1, 2, 3, 4, 5)
    p.link('marks', 2)
    p.chain(6, 7, 8, 9, 10, 11, 'y')
    p.link(4, 7, 'right', rail=p.pitch+21)
    p.link(1, 11, 'left', rail=p.pitch+21, state=True)
    p.band(5, 7, twice=True, include=('Q', 'V'))
    return p


def _embed_pair(p, branch, row, source, keys):
    """Two mirrored embeddings. Position reads length, time reads x_mark."""
    direction = -1 if branch == '编码' else 1
    c = 1 if direction == -1 else 2
    side = c+direction
    length = 96 if c == 1 else 72
    val, pos, time, add = keys
    p.node(val, c, row, 'embedding', branch+'数值卷积', 'Conv1d · 7 → 64')
    p.node(pos, side, row, 'embedding', branch+'位置编码', f'正余弦表 · {length} 步')
    p.node(time, side, row+1, 'embedding', branch+'时间嵌入', 'x_mark_enc → 64' if c == 1 else 'x_mark_dec → 64')
    p.node(add, c, row+2, 'embedding', branch+'嵌入合成', '三路相加 · Dropout')
    p.chain(source, val, add)
    p.link(source, pos, start=direction*44, state=True)
    p.link(pos, add, 'left' if c == 1 else 'right', rail=15)
    p.link(time, add, end=direction*43)


def _nonstationary_transformer():
    p = _Plate('Nonstationary Transformer', 153, 38)
    n = p.node
    p.start(1)
    n(1, 1, 1, 'add_norm', '实例标准化', '保存均值、标准差')
    n('dec', 2, 0, 'input', '解码输入', '仅用于零占位')
    n(10, 2, 1, 'preprocess', '构造解码上下文', '48 步 + 24 个零')
    p.chain('x', 1, 10)
    p.link('dec', 10, state=True)
    _embed_pair(p, '编码', 2, 1, (3, 5, 4, 6))
    _embed_pair(p, '解码', 2, 10, ('3b', '5b', '4b', '6b'))
    n(2, 0, 5, 'attention', '去平稳因子', '卷积 + MLP → τ, δ')
    n(7, 1, 6, 'attention', '编码自注意力', 'τ 缩放 · δ 偏移')
    n(8, 1, 7, 'ffn', '逐点前馈', '残差 + LayerNorm')
    n(9, 1, 8, 'add_norm', '编码器末端', 'LayerNorm')
    n(11, 2, 7, 'attention', '因果自注意力', '因果掩码 · 仅用 τ')
    n(12, 2, 8, 'attention', '交叉注意力', '编码记忆 · τ 和 δ')
    n(13, 2, 9, 'ffn', '解码前馈', '残差 + LayerNorm')
    n(14, 2, 10, 'add_norm', '解码器末端', 'LayerNorm')
    n(15, 2, 11, 'linear', '预测投影', 'Linear · 64 → 7')
    n(16, 2, 12, 'add_norm', '反标准化', '裁剪后乘 σ 加 μ')
    p.end(2, 13)
    p.link('x', 2, 'left', rail=29, end=-8)
    p.link(1, 2, 'left', rail=20, start=-10, end=8, state=True)
    p.chain(6, 7, 8, 9, 12)
    p.chain('6b', 11, 12, 13, 14, 15, 16, 'y')
    p.link(2, 7, 'elbow')
    p.link(2, 11, 'side', rail=p.pitch+25, end=6)
    p.link(2, 12, 'side', rail=p.pitch+13, start=-11, end=12)
    p.link(1, 16, 'left', rail=p.pitch+37, start=11, state=True)
    p.band(7, 8, twice=True)
    p.band(11, 13, '#f6f3fc')
    return p


def _informer():
    p = _Plate('Informer', 153, 38)
    n = p.node
    p.start(1)
    n('dec', 2, 0, 'input', '解码输入', '[B, 72, 7]')
    n(1, 1, 1, 'skip', '编码预处理', '透传历史序列')
    n('1b', 2, 1, 'skip', '解码预处理', '透传解码输入')
    p.link('x', 1)
    p.link('dec', '1b')
    _embed_pair(p, '编码', 2, 1, (2, 3, 4, 5))
    _embed_pair(p, '解码', 2, '1b', (6, 7, 8, 9))
    n(10, 1, 5, 'attention', '稀疏编码层 1', 'ProbSparse + 前馈')
    n(11, 1, 6, 'decomp', '卷积蒸馏', '最大池化至 49 步')
    n('10b', 1, 7, 'attention', '稀疏编码层 2', 'ProbSparse + 前馈')
    n(12, 1, 8, 'skip', '保留时间轴', '无跨变量注意力')
    n(13, 1, 9, 'add_norm', '编码器末端', 'LayerNorm')
    n(14, 2, 8, 'attention', '因果自注意力', 'ProbSparse + 残差')
    n(15, 2, 9, 'attention', '稀疏交叉注意力', '读取 49 步编码记忆')
    n(16, 2, 10, 'ffn', '卷积前馈', '残差 + LayerNorm')
    n('norm', 2, 11, 'glue', '解码器末端', '装配器 · decoder_norm')
    n(17, 2, 12, 'linear', '输出投影', '64 → 7 · 末 24 步')
    p.end(2, 13)
    p.chain(5, 10, 11, '10b', 12, 13, 15)
    p.chain(9, 14, 15, 16, 'norm', 17, 'y')
    p.band(10, '10b')
    p.band(14, 16, '#f6f3fc')
    return p


def _fedformer():
    # sub_05 and sub_06 are injected into sub_07.DecoderLayer. The two
    # sub_02 instances have distinct weights. Only the encoder uses the
    # property named sub_02, the decoder calls dec_embedding.value_embedding.
    p = _Plate('FEDformer', 173)
    n = p.node
    p.start()
    n(1, 1, 1, 'decomp', '分解与初始化', '季节补零 · 趋势补均值')
    n('trend', 2, 1, 'state', '趋势初值', '[B, 72, 7]')
    n(2, 0, 2, 'embedding', '编码多通道卷积', 'Conv1d · 7 → 64')
    n('2b', 1, 2, 'embedding', '解码多通道卷积', 'Conv1d · 7 → 64')
    n(3, 0, 3, 'embedding', '编码嵌入合成', '数值 + 位置 + 时间')
    n('3b', 1, 3, 'embedding', '解码嵌入合成', '数值 + 位置 + 时间')
    n(4, 0, 6, 'attention', '傅里叶编码器 ×2', '频域变换 · 分解与前馈')
    n(5, 1, 4, 'attention', '频域自交互', 'FourierBlock')
    n(7, 1, 5, 'decomp', '残差分解', '季节项 + 趋势 1')
    n(6, 1, 6, 'attention', '频域交叉注意力', 'FourierCrossAttention')
    n('7b', 1, 7, 'decomp', '交叉后分解', '前馈 · 三次趋势求和')
    n('7c', 2, 7, 'sum', '趋势更新', '卷积投影后加初值')
    n('7d', 1, 8, 'add_norm', '季节归一化', 'LayerNorm 后去均值')
    n(8, 1, 9, 'linear', '季节预测头', 'Linear · 64 → 7')
    n(9, 1, 10, 'sum', '双路重构', '两项相加 · 末 24 步')
    p.end(1, 11)
    p.chain('x', 2, 3, 4, 6)
    p.link('x', 1, 'turn')
    p.chain(1, '2b', '3b', 5, 7, 6, '7b', '7d', 8, 9, 'y')
    p.chain(1, 'trend', '7c')
    p.link('3b', 7, 'right', rail=17)
    p.link(7, '7b', 'right', rail=17, start=-6, end=10)
    p.link('7b', '7c')
    p.link('7c', 9, 'elbow')
    p.band(5, '7d', '#f6f3fc', include=('7c',))
    return p


def _crossformer():
    p = _Plate('Crossformer', 170)
    n = p.node
    p.start()
    n(1, 0, 1, 'preprocess', '分段补齐', '换轴 · 96 步已对齐')
    n(2, 0, 2, 'embedding', '非重叠片段', '8 段 · 每段 12 → 64')
    n(3, 0, 3, 'embedding', '两级位置嵌入', '正余弦 + 可学习位置')
    p.chain('x', 1, 2, 3)
    for i, suffix in enumerate(('', 'b')):
        a, b, c = ('4'+suffix, '5'+suffix, '6'+suffix)
        row = 4+3*i
        n(a, 0, row, 'decomp' if i else 'skip', f'第 {i+1} 层片段合并',
          '相邻两段合并 · 8 → 4' if i else '首层保留 8 段')
        n(b, 0, row+1, 'attention', '跨时间注意力', '片段自注意力 + 前馈')
        n(c, 0, row+2, 'attention', '跨变量路由', '路由收集 · 分发与前馈')
        p.chain(6 if i else 3, a, b, c)
        p.band(a, c)
    n(7, 1, 1, 'embedding', '解码位置查询', '每个变量 2 个输出片段')
    p.link(1, 7, state=True)
    for i, suffix in enumerate(('', 'b', 'c')):
        a, b, c = ('8'+suffix, '9'+suffix, '10'+suffix)
        row = 2+3*i
        n(a, 1, row, 'attention', f'双轴自注意力 {i+1}', '先跨时间 · 后跨变量')
        n(b, 1, row+1, 'attention', '交叉注意力', ['初始嵌入', '第 1 层输出', '第 2 层输出'][i])
        n(c, 2, row+1, 'linear', f'第 {i+1} 路预测', '每段 Linear · 64 → 12')
        p.chain((7, 9, '9b')[i], a, b, c)
        p.link((3, 6, '6b')[i], b)
        p.band(a, b, '#f6f3fc')
    n(11, 2, 10, 'sum', '逐层求和', '三路相加 · 还原时间轴')
    n(12, 2, 11, 'preprocess', '截取预测窗口', '保留末 24 步')
    p.end(2, 12)
    p.link(10, 11, 'right', rail=34, end=-10)
    p.link('10b', 11, 'right', rail=17, end=10)
    p.chain('10c', 11, 12, 'y')
    return p


_PLANS = {f.__name__[1:]: f for f in (
    _dlinear, _patchtst, _autoformer, _timesnet, _timemixer, _itransformer,
    _nonstationary_transformer, _informer, _fedformer, _crossformer)}


def _plan(model):
    key = model.lower()
    if key[:2].isdigit() and key[2:3] == '_':
        key = key[3:]
    return _PLANS[key]()


def nodes_for(model, number):
    """All occurrences of a given one-based sub file in rendering order."""
    prefix = f's{number:02d}'
    return [key for key in _plan(model).boxes if key[:3] == prefix]


def assembly(model):
    return _plan(model).render()
