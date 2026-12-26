"""Tier 2 forward diagrams. Entries follow final sub_NN modules, not plan IDs.

B batch, L sequence length, C channels, D hidden width, P forecast length,
H heads, E head width. Other dimensions are local. Sizes stay symbolic when
they depend on configuration. A colon groups consecutive captions on ONE
glyph, e.g. alternative modes or parallel paths, not sequential operators.
"""
from html import escape

LOCAL = {}
_DRAW = {}


def _add(model, number, title, layout, captions, *arcs):
    key = model, number
    steps = captions.split('|')
    groups = []
    start = 0
    for entry in layout.split():
        kind, _, n = entry.partition(':')
        stop = start + int(n or 1)
        groups.append((kind, range(start, stop)))
        start = stop
    if key in LOCAL or start != len(steps) or not all(steps):
        raise ValueError(f'{key} {title}: {start} labels expected, got {len(steps)}')
    LOCAL[key] = title, steps
    _DRAW[key] = groups, arcs


def _features(m):
    _add(m, 1, '输入特征投影', 'in linear out',
         '输入特征 [B,L,D]|逐时间步 Linear D → C|输出通道序列 [B,L,C]')


def _moving_average(m, n):
    _add(m, n, '移动平均分解', 'signal pad average minus split',
         '输入 x [B,L,C]|首尾各复制 ⌊(k−1)/2⌋ 步|换轴池化，窗口 k，步长 1|换回得趋势 m，季节项 x − m|输出季节、趋势各 [B,L,C]',
         (0, 3, 'skip'), (2, 4, 'trend'))


def _identity(m, n, title, data, note='原样返回输入'):
    _add(m, n, title, 'in identity in', f'输入 {data}|{note}|输出 {data}')


def _final_norm(m, n, title, shape='[B,L,D]'):
    _add(m, n, title, 'in norm out', f'输入 {shape}|在末维 D 做 LayerNorm|输出 {shape}')


def _time_tokens(m, n, title, source):
    _add(m, n, title, 'pair timed:2 add drop out',
         f'{source}与可选时间标记|timeF 用线性投影|否则将日历字段嵌入相加|与数值相加，无标记则跳过|Dropout|输出 [B,L,D]')


def _linear_head(m, n, title='输出通道投影'):
    _add(m, n, title, 'in linear out', '输入隐藏态 [B,L,D]|逐时点 Linear D → 输出通道|输出 [B,L,C_out]')


def _reconstruct(m, n):
    _add(m, n, '双路重构与截取', 'pair add crop out',
         '输入季节预测和趋势预测|两路逐元素相加|取时间轴末 P 步|输出预测 [B,P,C_out]')


# 01 DLinear
m = 'dlinear'
_features(m)
_moving_average(m, 2)
_add(m, 3, '分通道路由', 'pair twin pair',
     '季节、趋势各 [B,L,C]|两路各按通道 i 取 [:,:,i]|输出两个含 C 个 [B,L] 的元组')
_add(m, 4, '双路线性外推', 'pair parallel:3 pair',
     '两组逐通道序列 [B,L]|季节与趋势各用一组 L → P 投影|独立模式逐通道使用不同权重|共享模式堆为 [B,C,L] 再投影|输出两组逐通道预测 [B,P]')
_add(m, 5, '解码透传', 'pair twin pair',
     '输入两个逐通道预测元组|不变换，直接返回 state|输出原有两组 [B,P] 预测')
_add(m, 6, '逐通道双路重构', 'pair add merge transpose out',
     '输入两组逐通道预测 [B,P]|逐通道相加季节与趋势|沿通道堆叠为 [B,C,P]|交换预测轴和通道轴|输出 [B,P,C]')

# 02 PatchTST
m = 'patchtst'
_features(m)
_add(m, 2, '可逆实例归一化', 'signal modes:5 out:2',
     '输入 x [B,L,C] 和模式|正向以均值或末值为基准|减基准，除以 √(总体方差 + ε)|按配置再做逐通道仿射变换|逆向需已有 _runtime_state|可选逆仿射，再乘标准差加基准|正向返回序列和统计量字典|逆向仅返回还原序列')
_add(m, 3, '末值复制填充', 'channel tail:2 out',
     '输入 [B,C,L]|补长 p = 片长 − 步长|开启且 p > 0 时复制末值 p 次|输出补齐或原长序列 [B,C,L′]')
_add(m, 4, '滑窗分片投影', 'in overlap linear out',
     '输入 [B,C,L′]|末轴 unfold，片长 K，步长 S|逐片 Linear K → D|输出 [B,C,N,D] 和片数 N')
_add(m, 5, '通道并入批次', 'in reshape out',
     '输入 [B,C,N,D]|合并批次 B 与通道 C|输出 [B·C,N,D]')
_add(m, 6, '可学习分片位置', 'in position out',
     '输入 [B·C,N,D]|加上可学习位置表的前 N 行|输出 [B·C,N,D]')
_add(m, 7, '分片自注意力编码', 'in attention norm ffn:2 norm out',
     '分片词元 [B·C,N,D] 与可选掩码|逐层自注意力，Q、K、V 同源|Dropout、残差加与 LayerNorm|线性扩维、GELU 或 ReLU|Dropout、线性回投、Dropout|再加残差并做 LayerNorm|输出 [B·C,N,D]',
     (0, 2, 'skip'), (2, 4, 'skip'))
_identity(m, 8, '解码透传', '编码词元 [B,C,N,D]')
_add(m, 9, '展平预测头', 'in flatten linear drop out',
     '输入 [B,C,N,D]|每个变量展平 N × D|共享或逐变量 Linear → P|Dropout，独立模式再堆叠|输出 [B,C,P]')
_add(m, 10, '显式状态反归一化', 'in affine denorm:2 out',
     '预测 [B,P,C] 与统计量字典|权重和偏置都存在时逆仿射|乘以 state 中的标准差|有 last 加末值，否则加均值|输出 [B,P,C]')

# 03 Autoformer
m = 'autoformer'
_moving_average(m, 1)
_add(m, 2, '解码初值补齐', 'pair extend:3 pair:2',
     '季节、趋势、x_enc 与 x_dec|趋势末段拼接 P 步历史均值|季节末段拼接 P 步零值|零值批量和通道取自 x_dec|输出季节初值、趋势初值|另返回均值序列 [B,P,C]')
_add(m, 3, '无位置数值卷积', 'in:2 conv transpose out',
     '输入 [B,L,C] 与流标识|按编码或解码端选择卷积|换轴后做宽 3 的环形卷积|换回时间轴，不加位置表|输出 [B,L,D]')
_time_tokens(m, 4, '时间嵌入与随机失活', '所选流的数值')
for n, title in [(5, '编码自相关'), (8, '解码自相关'), (9, '解码交叉相关')]:
    first = '解码查询与编码记忆，按层选择' if n == 9 else '输入 [B,L,D] 与层号'
    projection = '查询投影 Q，记忆投影 K、V' if n == 9 else '同源投影 Q K V 为 H 个头'
    _add(m, n, title, 'in qkv:2 spectrum inverse peaks:2 weighted project out',
         f'{first}|{projection}|K、V 补零或截到查询长度 L|rFFT(Q) × 共轭 rFFT(K)|irFFT 得相关，平均头与通道|选 ⌊factor · ln L⌋ 个时延|训练批内共享，推理逐样本选取|Softmax 加权移位后的 V|拼接所有头并线性投影|输出 [B,L,D] 与 None',
         (1, 5, 'value'))
_add(m, 6, '编码渐进分解', 'pair add season ffn:2 decomp out',
     '输入 x、相关层输出与层号|x 加上 Dropout 后的相关输出|移动平均分解，保留季节项|换轴，1×1 卷积、激活、Dropout|第二次卷积，换回并 Dropout|残差相加后再次分解|输出季节项 [B,L,D]', (2, 4, 'skip'))
_add(m, 7, '季节项归一化', 'in norm mean minus out',
     '输入 [B,L,D]|末维 LayerNorm|沿时间轴求均值并复制 L 步|从归一化结果中减去该均值|输出 [B,L,D]', (1, 3, 'skip'))
_add(m, 10, '解码渐进分解', 'pair modes:5 pair:2',
     '输入 x、相关输出、层号及模式|self 将相关输出失活后加回 x|分解得到季节项和趋势 t₁|cross 另接收 t₁，残差分解得 t₂|双卷积前馈、残差分解得 t₃|合并趋势 t₁ + t₂ + t₃|输出更新后的季节项和趋势|两路均为 [B,L,D]')
_add(m, 11, '趋势卷积投影', 'in transpose conv out',
     '趋势增量 [B,L,D] 与层号|换轴到 [B,D,L]|宽 3 环形卷积 D → 输出通道|换回并输出 [B,L,C_out]')
_add(m, 12, '季节归一化投影', 'in norm mean minus linear out',
     '季节项 [B,L,D]|末维 LayerNorm|求时间均值并复制 L 步|从归一化结果中减去均值|线性映射 D → 输出通道|输出 [B,L,C_out]', (1, 3, 'skip'))
_reconstruct(m, 13)

# 04 TimesNet
m = 'timesnet'
_add(m, 1, '实例标准化', 'signal stats:2 norm out',
     '输入 [B,L,C]|基准取时间均值或末值|标准差取 √(总体方差 + ε)|减基准再除标准差|输出同形序列和两组统计量')
_add(m, 2, '环形卷积嵌入', 'in transpose conv out',
     '输入 [B,L,C]|换轴到 [B,C,L]|宽 3 的环形卷积 C → D|换回并输出 [B,L,D]')
_add(m, 3, '正弦位置查表', 'in sine out',
     '从输入取序列长度 L|截取正弦余弦表前 L 行|输出位置张量 [1,L,D]')
_add(m, 4, '时间标记嵌入', 'in calendar:2 out',
     '输入时间标记或 None|timeF 线性投影到 D 维|否则将日历字段嵌入相加|输出 [B,L,D]，无标记返回 None')
_add(m, 5, '嵌入相加与失活', 'pair add drop out',
     '数值、位置及可选时间嵌入|数值加位置，有时间项则一并加|Dropout|输出 [B,L,D]')
_add(m, 6, '时间轴延长', 'in transpose linear out',
     '输入 [B,L,D]|交换时间轴与特征轴|沿时间投影 L → L + P|换回并输出 [B,L+P,D]')
_add(m, 7, '主周期检测', 'in spectrum peaks periods:2 out',
     '输入 [B,T,D]|沿时间 rFFT，幅值跨批和通道平均|直流幅值置零，选前 K 个索引 i|周期为 ⌊T/i⌋|各样本取这些频点的通道均幅|输出周期数组和权重 [B,K]')
_add(m, 8, '按周期折叠', 'in tail reshape grids',
     '输入 [B,T,D] 和周期 p ≥ 1|补零到 M·p，M = ⌈T/p⌉|分成 M 段再把特征轴移到前面|输出 [B,D,M,p] 和补齐长度')
_add(m, 9, '多核二维卷积', 'grids kernels gelu kernels grids',
     '输入 [B,D,M,p] 和层号|并行奇数边长卷积，结果取均值|GELU|再做一组多核卷积并取均值|输出 [B,D,M,p]')
_add(m, 10, '周期自适应融合', 'pair fusion:2 mixture out',
     'K 路周期输出与权重 [B,K]|各路沿末轴堆为 [B,T,D,K]|权重按周期做 Softmax 并扩展|逐样本加权，沿周期轴求和|输出 [B,T,D]')
_add(m, 11, '周期块残差相加', 'pair add out:2',
     '块输出和原输入各 [B,T,D]|forward 仅做逐元素相加|输出 [B,T,D]|装配时另调 normalize 做层归一化')
_identity(m, 12, '解码透传', '编码结果 [B,T,D]')
_linear_head(m, 13)
_add(m, 14, '截取后还原尺度', 'in crop denorm:2 out',
     '预测 [B,T,C] 和统计量|先截取时间轴末 P 步|若统计量完整，乘标准差加基准|否则直接返回截取结果|输出 [B,P,C]')

# 05 TimeMixer
m = 'timemixer'
_add(m, 1, '多尺度下采样', 'signal pool:2 subsample scales',
     '历史 [B,L,C] 和可选时间标记|保留原尺度，换轴后逐级采样|最大池化、均值池化或步幅卷积|时间标记按相同步长切片|输出各尺度序列和可选标记列表')
_add(m, 2, '逐尺度标准化', 'scales stats norm:2 scales',
     '各尺度输入 [B,Lᵢ,C]|逐尺度计算时间均值与标准差|启用时标准化再做仿射变换|禁用时保留原值，仍记录状态|输出序列列表和各尺度状态')
_add(m, 3, '多尺度通道重排', 'scales reshape:3 pair',
     '多尺度数值与可选时间标记|独立模式换轴为 [B·C,Lᵢ,1]|标记按批次整组重复 C 次|联合模式保持原布局|输出数值列表与可选标记列表')
_add(m, 4, '按通道模式分解', 'scales average:2 split',
     '输入多尺度数值列表|联合模式各尺度做端点复制和均池|趋势取均值，季节取残差|输出双列表，独立时原值与 None')
_add(m, 5, '数值卷积嵌入', 'in transpose conv out',
     '单尺度序列，通道为 1 或 C|交换时间轴和通道轴|宽 3 环形卷积，不叠加位置表|换回并输出 [B′,Lᵢ,D]')
_time_tokens(m, 6, '时间嵌入与失活', '单尺度数值')
_add(m, 7, '逐尺度季节趋势分解', 'scales modes:4 split',
     '输入编码列表与块号|均池模式取移动均值和残差|频域模式沿时间做 rFFT|首个样本幅值清零，末维取前 K|用全局最小阈值筛频再逆变换|输出季节与趋势列表，和为原值')
_add(m, 8, '双路特征混合', 'pair twin:3 pair',
     '季节列表、趋势列表与块号|联合模式共享同一前馈层|两次线性变换，中间用 GELU|独立模式原样返回|输出两路同形列表')
for n, title, first, direction, order in [
    (9, '季节项由细到粗', '季节', '保留最细尺度，逐级缩短时间轴', '输出由细到粗的季节列表'),
    (10, '趋势项由粗到细', '趋势', '反转列表，从最粗尺度逐级扩展', '反转回原顺序，输出趋势列表')]:
    _add(m, n, title, 'scales transpose ffn add scales',
         f'输入{first}列表与块号|{direction}|时间轴线性投影、GELU、再投影|换回后加到相邻尺度，继续传递|{order}')
_add(m, 11, '季节趋势残差融合', 'pair add ffn add select scales',
     '原始、季节、趋势列表与块号|同尺度季节项与趋势项相加|线性变换、GELU、线性回投|加回同尺度原始输入|保留原长的前缀|输出融合后的编码列表')
_add(m, 12, '逐尺度预测', 'scales linear:2 project:2 scales',
     '输入批大小及各尺度编码|各尺度换轴后独立投影 Lᵢ → P|换回 [B′,P,D]|独立模式再投影至 1 维并重排|得到 [B,P,C_out]，联合模式保留 D|输出各尺度预测列表')
_add(m, 13, '多尺度趋势回加', 'pair parallel:3 add out',
     '解码与趋势列表，独立模式直返|联合模式将解码特征投影至输出维|趋势换轴后做两次时间投影|长度 Lᵢ → Lᵢ → P 后换回|同尺度两路相加|输出预测列表 [B,P,C_out]')
_add(m, 14, '跨尺度求和', 'scales merge sum out',
     '输入各尺度预测 [B,P,C]|沿新增末轴堆叠 [B,P,C,S]|沿尺度轴求和|输出 [B,P,C]')
_add(m, 15, '原尺度反归一化', 'in:2 affine denorm out',
     '预测 [B,P,C] 和归一化状态|读取尺度 0，未启用时直接返回|可选减偏置并除以 (权重 + ε²)|乘标准差并加均值|输出 [B,P,C]')

# 06 iTransformer
m = 'itransformer'
_add(m, 1, '逐变量实例标准化', 'signal mean norm out',
     '输入 [B,L,C]|减去断开梯度的时间均值|除以 √(总体方差 + ε)|输出标准化序列和均值、标准差')
_add(m, 2, '变量轴前置', 'pair twin pair',
     '输入 [B,L,C] 与可选 [B,L,F]|两路分别交换时间轴和特征轴|输出 [B,C,L] 与可选 [B,F,L]')
_add(m, 3, '追加时间词元', 'pair merge tokens',
     '变量 [B,C,L] 与可选时间词元|时间词元接在变量之后，无则透传|输出 [B,N,L]，N 为总词元数')
_add(m, 4, '整段历史投影', 'tokens linear drop out',
     '变量和时间词元 [B,N,L]|每个词元沿历史轴 Linear L → D|Dropout|输出 [B,N,D]')
_add(m, 5, '多头查询键值投影', 'in qkv:2',
     '输入 [B,N,D] 与层号|三组线性投影，各拆为 H 头|输出 Q、K、V 各 [B,N,H,E]')
_add(m, 6, '跨变量注意力', 'qkv attention softmax weighted project out',
     'Q、K、V 各 [B,N,H,E] 与层号|沿词元轴计算 QKᵀ / √E|Softmax 后 Dropout|按权重聚合 V|合并头并线性回投|输出 [B,N,D] 与 None', (0, 3, 'value'))
_add(m, 7, '残差卷积前馈', 'pair norm ffn:2 norm out',
     '输入 x、注意力输出与层号|Dropout 后加 x，再做 LayerNorm|换轴，1×1 卷积、激活、Dropout|再次卷积，换回并 Dropout|残差相加再做 LayerNorm|输出 [B,N,D]', (1, 3, 'skip'))
_final_norm(m, 8, '编码末端归一化', '[B,N,D]')
_identity(m, 9, '解码透传', '编码词元 [B,N,D]', '忽略可选解码上下文')
_add(m, 10, '逐变量预测与筛选', 'tokens linear transpose select out',
     '编码词元 [B,N,D]|逐词元线性投影 D → P|换轴到 [B,P,N]|只取前 C 个变量，移除时间词元|输出 [B,P,C]')
_add(m, 11, '逐变量反标准化', 'in broadcast denorm out',
     '预测 [B,P,C] 和统计量|均值和标准差各复制 P 步|乘标准差再加均值|输出 [B,P,C]')


def _conv_ff(m, n, title):
    _add(m, n, title, 'in conv:2 conv norm out',
         '输入 x [B,L,D]|换轴后 1×1 卷积 D → 隐层|激活并做 Dropout|再次卷积，换回并做 Dropout|加回 x 后做 LayerNorm|输出 [B,L,D]', (0, 3, 'skip'))


def _fusion(m, n, title):
    _add(m, n, title, 'pair add drop out',
         '数值、位置和可选时间嵌入|叠加数值与位置，有时间项则加入|Dropout|输出 [B,L,D]')


# 07 Nonstationary Transformer
m = 'nonstationary_transformer'
_add(m, 1, '实例标准化', 'signal stats norm out',
     '输入 [B,L,C]|时间均值和标准差均断开梯度|减均值，除以 √(总体方差 + 10⁻⁵)|输出同形序列和统计量字典')
_add(m, 2, '非平稳因子学习', 'in factors:3 pair',
     '原始输入 [B,L,C] 与统计量|两路卷积均把时间当作通道 L → 1|拼标准差，展平后经 MLP 取指数|另一路拼均值，展平后经 MLP|返回 τ [B,1] 和 δ [B,L]')
_add(m, 3, '跨通道卷积嵌入', 'in transpose conv out',
     '输入 [B,L,C] 与端别|按编码或解码端选权重，换轴|宽 3 环形卷积 C → D|换回并输出 [B,L,D]')
_add(m, 4, '分支时间嵌入', 'in calendar:2 out',
     '时间标记与编码或解码端别|timeF 用线性投影|否则将日历字段嵌入相加|字典 temporal 为嵌入或 None')
_add(m, 5, '分支位置查表', 'in sine out',
     '序列长度 L 与端别|取对应端正弦余弦表前 L 行|输出 [1,L,D]')
_fusion(m, 6, '嵌入融合与失活')
for n, title, source, rule in [
    (7, '非平稳编码注意力', '编码 x [B,L,D]、τ、δ 和层号', 'τ QKᵀ + δ，不做掩码'),
    (11, '非平稳因果注意力', '解码 x [B,L,D]、τ 和层号', 'τ QKᵀ，默认屏蔽未来位置'),
    (12, '非平稳交叉注意力', '解码 x、编码记忆、τ、δ 和层号', 'τ QKᵀ + δ，可选交叉掩码')]:
    project = 'x 投影 Q，记忆投影 K 与 V' if n == 12 else 'x 同源投影 Q、K、V 并分头'
    score = 'causal' if n == 11 else 'attention'
    _add(m, n, title, f'in qkv {score} softmax weighted project norm out',
         f'{source}|{project}|{rule}|除以 √E，Softmax 后 Dropout|加权聚合 V|合并头并线性回投|Dropout 后加回 x 并归一化|输出 [B,L,D] 与 None',
         (0, 6, 'skip'), (1, 4, 'value'))
_conv_ff(m, 8, '编码逐位置前馈')
_final_norm(m, 9, '编码末端归一化')
_add(m, 10, '解码上下文拼接', 'pair extend:2 merge out',
     '标准化历史和解码输入|截取历史末 R 步|按解码输入末 P 步形状造零|沿时间轴依次拼接|输出 [B,R+P,C]')
_conv_ff(m, 13, '解码逐位置前馈')
_final_norm(m, 14, '解码末端归一化')
_linear_head(m, 15)
_add(m, 16, '预测段反标准化', 'in denorm out',
     '已截取的预测 [B,P,C] 和统计量|广播乘标准差再加均值|输出预测 [B,P,C]')

# 08 Informer
m = 'informer'
_identity(m, 1, '预处理透传', 'state')
for n, role in [(2, '编码'), (6, '解码')]:
    _add(m, n, role + '数值卷积', 'in transpose conv out',
         f'从张量或字典取{role}序列|[B,L,C] 换轴为 [B,C,L]|宽 3 的环形卷积 C → D|换回并输出 [B,L,D]')
    _add(m, n+1, role + '位置查表', 'in sine out',
         f'从{role}输入取长度 L|截取正弦余弦位置表前 L 行|返回 [1,L,D]，不在此处相加')
    _add(m, n+2, role + '时间投影', 'in linear out',
         f'从{role}输入取可选时间标记|按采样频率选输入维度，线性投影|输出 [B,L,D]，无标记返回 None')
    _fusion(m, n+3, role + '嵌入融合')
_add(m, 10, '稀疏注意力编码层', 'in qkv sparse:2 weighted project norm ffn norm out',
     '输入 [B,L,D]|同源投影 Q、K、V 并分头|随机抽键，按稀疏度筛选查询|对入选查询计算全部键的分数|以 V 均值初始化，用注意力更新|直接 view 为 [B,L,−1] 后投影|Dropout、残差加、LayerNorm|换轴、双卷积前馈、换回|再次残差相加并归一化|输出 [B,L,D]',
     (0, 5, 'skip'), (1, 3, 'value'), (5, 7, 'skip'))
_add(m, 11, '卷积蒸馏下采样', 'in conv norm pool out',
     '输入 [B,L,D]|换轴，环形卷积使 L → L + 2|BatchNorm1d 后接 ELU|最大池化，宽 3，步长 2|换回并输出 [B,⌈(L+2)/2⌉,D]')
_identity(m, 12, '跨变量层透传', '隐藏态 [B,L,D]', '不执行额外的跨变量注意力')
_final_norm(m, 13, '编码末端归一化')
_add(m, 14, '因果稀疏自注意力', 'in qkv sparse causal weighted project norm out',
     '解码输入 [B,L,D]|同源多头 Q、K、V|随机抽键，选取高稀疏度查询|按查询位置构造因果掩码|以 V 累积和初始化并更新选中位置|直接 view 后线性回投|Dropout 后加残差并归一化|输出 [B,L,D]',
     (0, 6, 'skip'), (1, 4, 'value'))
_add(m, 15, '稀疏交叉注意力', 'in qkv sparse softmax weighted project norm out',
     '解码查询与编码记忆|查询投影 Q，记忆投影 K、V|随机抽键，选取高稀疏度查询|缩放打分，Softmax 后 Dropout|以 V 均值初始化并更新选中位置|直接 view 后线性回投|Dropout 后加残差并归一化|输出 [B,L,D]',
     (0, 6, 'skip'), (1, 4, 'value'))
_conv_ff(m, 16, '解码卷积前馈')
_add(m, 17, '解码投影与截取', 'in linear crop out',
     '解码输出 [B,L,D]|逐时点线性投影至输出维|截取最后 P 步|输出 [B,P,C_out]')

# 09 FEDformer
m = 'fedformer'
_add(m, 1, '趋势季节初值分解', 'signal average split extend:2 pair',
     '从张量或映射中取历史 [B,L,C]|端点复制，换轴均池后换回|趋势为滑动均值，季节为残差|趋势末段补 P 步历史均值|季节末段补 P 步零|字典返回均值序列和两路初值')
_add(m, 2, '联合通道卷积', 'in transpose conv out',
     '从张量或映射取数值 [B,L,C]|时间与通道换轴|宽 3 环形卷积 C → D|换回并输出 [B,L,D]')
_add(m, 3, '位置时间嵌入融合', 'in position add drop out',
     '数值嵌入、时间标记与端别|叠加对应端正弦余弦位置表|有标记时再加线性时间投影|Dropout|输出 [B,L,D]')
_add(m, 4, '傅里叶编码与分解', 'in qkv query spectrum inverse project decomp ffn decomp norm out',
     '输入 [B,L,D]|逐层同源投影 Q、K、V|频域块只读取 Q|时间 rFFT，选频并乘复权重|顺序写入频谱后做 irFFT|[B,H,E,L] 直接 view 再投影|Dropout、残差加、季节分解|双卷积前馈，含激活与失活|残差相加后再次取季节项|装配时做层归一化并减时间均值|输出 [B,L,D] 和各层 None 列表',
     (0, 6, 'skip'), (6, 8, 'skip'))
_add(m, 5, '解码傅里叶自交互', 'in qkv query spectrum inverse project out',
     '输入查询、键和值|分别线性投影并拆成 H 头|傅里叶块只读取 Q|沿时间 rFFT，选频并乘复权重|按序写入频谱，irFFT 到原长|[B,H,E,L] 直接 view 再投影|输出 [B,L,D] 与 None')
_add(m, 6, '傅里叶交叉相关', 'in qkv spectrum cross:2 inverse project out',
     '解码查询与编码记忆|分别投影 Q、K、V|仅取 Q、K，分别做 rFFT 和选频|频域相乘后做 tanh 或 Softmax|用相关性聚合 K，再乘复权重|按 Q 的频点回填，缩放后 irFFT|直接 view 再线性回投|输出 [B,L,D] 与 None',
     (1, 2, 'qk'))
_add(m, 7, '渐进双路解码', 'in decomp decomp ffn decomp branches:3 pair',
     '解码隐藏态、编码记忆与趋势初值|每层自交互、残差加、分解得 t₁|交叉交互、残差加、分解得 t₂|季节项做双卷积前馈|残差相加并分解得 t₃|趋势 t₁ + t₂ + t₃ 经卷积投影|逐层加到已有趋势上|季节项末尾归一化并减去时间均值|输出季节隐藏态与累计趋势',
     (1, 5, 'trend'), (2, 5, 'trend'), (4, 5, 'trend'), (2, 4, 'skip'))
_linear_head(m, 8, '季节解码投影')
_add(m, 9, '全长与预测双输出', 'pair add crop out:2',
     '输入季节和趋势两路预测|逐元素相加得全长序列|截取末 P 步|字典同时保留完整序列|以及预测切片 [B,P,C_out]')

# 10 Crossformer
m = 'crossformer'
_add(m, 1, '序列分段补齐', 'in transpose tail out',
     '校验输入 [B,L,C] 的长度和变量数|换轴到 [B,C,L]|复制末值补到段长 K 的整数倍|输出 [B,C,L′] 和分段状态')
_add(m, 2, '分通道无重叠分片', 'in patches reshape linear out',
     '补齐序列与分段状态|末轴按长度 K、步长 K 切 N 段|合并批次通道为 [B·C,N,K]|每片线性投影 K → D|输出 [B·C,N,D] 和变量数 C')
_add(m, 3, '双位置嵌入', 'in position drop reshape position norm out',
     '分片 [B·C,N,D]、变量数与状态|叠加正弦余弦位置表|Dropout|恢复 [B,C,N,D]|加可学习的编码位置向量|末维 LayerNorm|输出 [B,C,N,D]')
_add(m, 4, '分层片段合并', 'in:2 tail merge norm linear out',
     '输入 [B,C,N,D] 与可选层级|首层或窗口 W ≤ 1 时透传|否则复制末段补齐窗口|窗口内各段沿特征拼为 W·D 维|LayerNorm|线性投影 W·D → D|合并后 [B,C,⌈N/W⌉,D]')
_add(m, 5, '时间片段全注意力', 'in reshape attention norm ffn norm out',
     '输入 [B,C,N,D]|合并批次和变量为 [B·C,N,D]|沿 N 个片段做多头自注意力|Dropout、残差加、LayerNorm|MLP 后 Dropout|再次加残差并归一化|恢复并输出 [B,C,N,D]',
     (1, 3, 'skip'), (3, 5, 'skip'))
_add(m, 6, '路由跨变量混合', 'in reshape router attention norm ffn norm out',
     '输入 [B,C,N,D]|按片段重排为 [B·N,C,D]|路由向量作查询，汇聚变量信息|变量反向查询路由缓存|Dropout、残差加、LayerNorm|MLP 后 Dropout|再次加残差并归一化|恢复并输出 [B,C,N,D]',
     (1, 4, 'skip'), (4, 6, 'skip'))
_add(m, 7, '解码位置查询', 'in broadcast out',
     '批大小 B 与可选分段状态|将可学习位置参数沿批次复制 B 次|输出 [B,C,N_out,D]')
_add(m, 8, '双轴解码注意力', 'in attention norm:2 reshape router:2 norm:2 out',
     '解码输入 [B,C,N,D]|每个变量沿片段做全注意力|残差相加并归一化|MLP 后再次残差归一化|重排成 [B·N,C,D]|路由向量查询各变量|变量反查路由缓存|残差相加并归一化|MLP 后再次残差归一化|恢复并输出 [B,C,N,D]',
     (0, 2, 'skip'), (3, 5, 'skip'))
_add(m, 9, '分变量交叉注意力', 'pair reshape cross norm ffn norm out',
     '解码状态与对应层的编码记忆|各自合并批次和变量轴|解码作 Q，编码提供 K、V|Dropout、残差加、LayerNorm|逐位置 MLP|再次残差相加并归一化|输出 [B,C,N_out,D]')
_add(m, 10, '片段线性预测', 'in linear reshape out',
     '解码状态 [B,C,N,D]|逐段线性投影 D → 段长 K|合并变量轴和片段轴|输出 [B,C·N,K]')
_add(m, 11, '逐层预测累加', 'in sum reshape:2 transpose out',
     '各层预测 [B,C·N,K] 与可选状态|按层依次逐元素相加|依据状态还原变量数和片段数|无状态按单变量展开|拼合时间轴，再交换时间与变量轴|输出 [B,N·K,C]')
_add(m, 12, '预测长度截取', 'in crop out',
     '完整预测和可选状态|检查目标长度，截取最后 P 步|输出 [B,P,C]')


# These marks share the port geometry of equivalent nn_viz primitives.
# Keep the rendering imports local so the catalog itself needs no export tools.
_PORTS = {'modes': 'linear', 'calendar': 'linear', 'tail': 'exact', 'sine': 'signal',
          'twin': 'parallel', 'timed': 'parallel', 'fusion': 'parallel', 'extend': 'pair'}


def _glyph(f, kind, y, key):
    if kind == 'sine':
        from math import sin
        return f._wave(75, y, 93, f.PURPLE, [sin(i/4) for i in range(60)], 26)
    if kind == 'tail':
        return f._bar(75, y, 94, [(7, f.SKY), (2, f.PEACH)], 16)
    if kind == 'twin':
        return ''.join(f.pen.up_arrow(x, y+13, y-13, color=c, marker=None)
                       for x, c in ((50, f.BLUE), (100, f.TEAL)))
    if kind == 'modes':
        options = {('patchtst', 2): ('norm', 'denorm'), ('autoformer', 10): ('self', 'cross'),
                   ('timemixer', 7): ('MA', 'DFT')}
        a, b = options[key]
        return (f._box(75, y+24, 86, a, 'ffn', f.BLUE) +
                f._box(75, y-24, 86, b, 'decomp', f.TEAL) +
                f.pen._text(75, y, '或', size=11, color=f.SLATE))
    if kind == 'timed':
        return (f.pen.up_arrow(50, y+13, y-13, color=f.BLUE, marker=None) +
                f._box(100, y, 42, 'Time', 'embedding', f.RED))
    if kind == 'calendar':
        return f._box(75, y, 92, 'Time', 'embedding', f.RED)
    if kind == 'fusion':
        return f._box(50, y, 45, 'Stack', 'ffn', f.BLUE) + f._box(100, y, 45, 'Softmax', 'decomp', f.TEAL, size=10)
    if kind == 'extend':
        left = f._bar(50, y, 42, [(4, f.SKY), (2, '#ffffff')], 16)
        right = f._bar(100, y, 42, [(4, f.MINT), (2, f.PEACH)], 16)
        return left + right
    return f._glyph(kind, y)


def local_svg(model, number):
    """Draw exactly the current tier2 annotations without dispatching to old slots."""
    import focus as f
    key = model, number
    title, steps = LOCAL[key]
    groups, arcs = _DRAW[key]
    rows = []
    height = 10
    for kind, indices in reversed(groups):
        port = _PORTS.get(kind, kind)
        block = max(f.HEIGHTS.get(port, 26), 22*len(indices))
        rows.append((port, height+block/2, indices))
        height += block + (25 if port in f.DOUBLE or port == 'qkv' else 20)
    rows.reverse()
    height -= 15 if rows[0][0] in f.DOUBLE or rows[0][0] == 'qkv' else 10
    label = escape(title + ' · ' + ' → '.join(steps))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 390 {height}" '
             f'role="img" aria-label="{label}"><title>{label}</title>',
             '<desc>从下往上读图。曲线与网格仅示意结构，尺寸以标注为准。</desc>', f.pen.paper_defs()]
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        bypass = ''
        for source, target, kind in arcs:
            if source == i and kind in ('value', 'qk'):
                bypass = 'value'
            if target == i + 1 and kind == 'trend' and b[0] == 'split':
                bypass = 'trend'
        if groups[i][0] == 'modes':
            a = (a[0], a[1]-24, a[2])
        if groups[i+1][0] == 'modes':
            b = (b[0], b[1]+24, b[2])
        parts.append(f._connect(a, b, bypass))
    for source, target, kind in arcs:
        if kind != 'qk':
            parts.append(f._bypass(rows, source, target, kind))
    for i, (_, y, indices) in enumerate(rows):
        parts.append(_glyph(f, groups[i][0], y, key))
        for j, n in enumerate(indices):
            cy = y + (len(indices)-1-2*j)*11
            weight = 600 if n in (0, len(steps)-1) else 500
            line = f.pen._text(151, cy, steps[n], 15.3, 232, weight, f.INK, 'start')
            parts.append(line.replace('<text ', f'<text data-step="{n}" ', 1))
    return ''.join(parts) + '</svg>\n'
