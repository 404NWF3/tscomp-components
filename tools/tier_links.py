"""Manual crosswalk between the Tier 2 mechanism pool and final sub_NN files.

Slot and mechanism names follow 03_mechanism_dedup_pool. Numbers are local to
each model in 02_models_components. Check the model's 02_plan.json, SLOT_MAP.md,
components/sub_NN_*.py and assembled_model.py together when revising these links.
Links identify code to inspect, not equivalence or coverage in a given run.
Two nonstationary_transformer expansion rows share the same conv_pos key.
"""

TITLES = {}
LINKS = {}


def _add(slot, mechanism, title, sources):
    key = slot, mechanism
    if key in TITLES:
        raise ValueError(f'Duplicate mechanism {key}')
    TITLES[key] = title
    for model, (numbers, note) in sources.items():
        LINKS[slot, mechanism, model] = numbers, note


_PRE = 'preprocessing'
_EMB = 'embedding_tokenization'
_ENC = 'encoder'
_DEC = 'decoder'
_POST = 'postprocessing'
_NST = 'nonstationary_transformer'


_add(_PRE, 'destationary_norm', '去平稳因子估计', {
    _NST: ([1, 2], '01 提供均值和标准差，02 用原序列及这些统计量分别学习缩放因子 τ 和偏置 Δ。'),
})
_add(_PRE, 'instance_norm', '逐实例标准化', {
    'itransformer': ([1], ''),
    _NST: ([1], ''),
    'timemixer': ([2], '各尺度分别标准化，use_norm 关闭时跳过。'),
    'timesnet': ([1], '类名含 RevIN，实际使用逐变量统计量，不含可学习的仿射参数。'),
})
_add(_PRE, 'ma_decomp', '输入序列移动平均分解', {
    'autoformer': ([1, 2], '01 分解序列，02 用零和历史均值补齐解码器的季节、趋势初值。编码器仍读原序列。'),
    'dlinear': ([2], '先投影输入特征，再对每个通道做移动平均分解。'),
    'fedformer': ([1], '分解和解码初值构造合在 01 中。编码器读取原序列。'),
    'timemixer': ([4], '仅关闭通道独立时分解。装配器把趋势交给 13，嵌入仍读取分解前的序列。'),
})
_add(_PRE, 'multiscale_downsample', '多尺度输入下采样', {
    'timemixer': ([1], '按尺度生成短序列，有时间标记时同步抽取。'),
})
_add(_PRE, 'none', '预处理透传', {
    'informer': ([1], '长期预测中，编码与解码输入均原样传递。'),
})
_add(_PRE, 'revin', '可逆实例归一化', {
    'patchtst': ([2], '预测末端的 10 复用 02 保存的统计量和可选的仿射参数。'),
})
_add(_PRE, 'seg_padding', '序列补齐与预测占位', {
    'crossformer': ([1], '复制末值，将输入长度补齐到片段长度的整数倍。'),
    'fedformer': ([1], '01 给历史季节项右侧补零，预留解码预测窗口。这里没有分段对齐操作。'),
})


_add(_EMB, 'channel_dependent', '多通道联合嵌入', {
    'informer': ([2, 6], '02 和 06 分别对编码、解码输入的所有通道做联合卷积。'),
})
_add(_EMB, 'channel_indep', '通道独立重排', {
    'timemixer': ([3], '启用通道独立时将变量并入批次维，并同步复制时间标记。'),
})
_add(_EMB, 'conv_pos', '卷积值嵌入与位置编码', {
    'fedformer': ([2, 3], '02 的卷积类在编码、解码两端分别实例化，解码卷积由装配器直接调用。两端均用 03 加入位置和可选时间特征。'),
    'informer': ([2, 3, 5, 6, 7, 9], '编码端由 02 卷积、03 生成位置、05 融合。解码端对应 06、07、09。'),
    _NST: ([3, 5, 6], '汇总中的两条实例分别指 03 数值卷积和 05 位置编码，由 06 相加。编码与解码均使用这组文件。'),
    'timesnet': ([2, 3, 5], '02 对数值做卷积，03 生成正弦位置编码，05 将各路嵌入相加。'),
})
_add(_EMB, 'conv_wo_pos', '无位置编码的卷积嵌入', {
    'autoformer': ([3], '编码与解码的数值嵌入均在 03 中实现，时间标记在 04 中加入。'),
    'timemixer': ([5], ''),
})
_add(_EMB, 'inverted_var', '以变量为 Token', {
    'itransformer': ([2], '02 交换变量轴与时间轴，后续由 04 投影每个变量的完整历史。'),
})
_add(_EMB, 'linear_time', '时间或特征线性投影', {
    'dlinear': ([1], '沿特征维投影到变量通道，各时间步共享权重。'),
    'itransformer': ([4], '沿时间维把每个变量的整段历史投影到隐藏维。'),
    'patchtst': ([1], '在 RevIN 之前逐时点投影输入特征，分段投影另见 04。'),
    'timesnet': ([6], '汇总归入嵌入，拆解文件归入编码器。06 沿时间维将历史序列扩展至历史长度与预测长度之和。'),
})
_add(_EMB, 'patch_ci', '通道独立分段嵌入', {
    'crossformer': ([2], '逐变量切分不重叠片段并投影，后续编码器仍通过路由器混合变量。'),
    'patchtst': ([4, 5], '04 切片并投影，05 将变量并入批次维。可选的末尾补齐在 03 中完成。'),
})
_add(_EMB, 'timestamp_embed', '时间标记与位置嵌入', {
    'autoformer': ([4], '编码与解码分别加入对应的时间标记。'),
    'crossformer': ([3, 7], '无日历时间戳嵌入。汇总收录的是位置编码，03 处理输入片段，解码器的 07 生成可学习的输出位置查询。'),
    'fedformer': ([3], '时间特征投影与位置融合共用 03。装配器使用 TimeFeatureEmbedding，有时间标记时才加入。'),
    'informer': ([4, 8], '04 处理编码时间标记，08 处理解码时间标记。'),
    'itransformer': ([3, 4], '无独立时间嵌入层。03 把时间标记作为额外变量拼接，04 对所有变量统一投影。'),
    _NST: ([4], '编码与解码在 04 中分别处理时间标记，位置编码另见 05。'),
    'patchtst': ([6], '无日历时间戳嵌入。汇总收录的是按片段索引查取的可学习位置编码。'),
    'timemixer': ([6], '有时间标记时才将其加入数值嵌入。'),
    'timesnet': ([4], ''),
})


_add(_ENC, 'autocorr', '编码自相关与时延聚合', {
    'autoformer': ([5], ''),
})
_add(_ENC, 'cross_var_mix', '跨变量特征混合', {
    'timemixer': ([8], '仅关闭通道独立时执行。两层前馈网络处理联合表示的隐藏维，没有显式的变量间注意力。'),
})
_add(_ENC, 'destationary_attn', '编码去平稳注意力', {
    _NST: ([7], '用 τ 缩放注意力分数，再加上逐时间步的偏置 Δ。'),
})
_add(_ENC, 'dft_decomp', '离散傅里叶分解', {
    'timemixer': ([7], '仅在 decomp_method=dft_decomp 时使用。07 沿时间维做 FFT，topk 实际沿末维取值并计算统一阈值。'),
})
_add(_ENC, 'dual_axis_attn', '编码双阶段注意力', {
    'crossformer': ([5, 6], '05 在变量内部沿片段轴做注意力，06 通过路由器在变量间聚合和分发信息。'),
})
_add(_ENC, 'fourier_attn', '编码频域增强块', {
    'fedformer': ([4], '计划将 04 命名为 FourierEncoderStack，装配器实际使用该文件的 Encoder，内部的 FourierBlock 负责频域混合。'),
})
_add(_ENC, 'linear_temporal', '时间维线性映射', {
    'dlinear': ([4], '季节和趋势分支各自将历史长度映射到预测长度，可按通道独立或共享权重。'),
    _NST: ([8], '08 仅供对照。汇总所指的逐位置前馈网络以 1×1 卷积变换特征，未实现沿时间轴的线性投影。'),
})
_add(_ENC, 'ma_decomp', '编码层内移动平均分解', {
    'timemixer': ([7], '仅在 decomp_method=moving_avg 时使用，与 07 中的傅里叶分解二选一。'),
})
_add(_ENC, 'multiscale_downsample', '编码层间下采样', {
    'crossformer': ([4], '第一级保持片段数量，后续级别合并相邻片段并投影。'),
    'informer': ([11], '在编码层间依次执行卷积、批归一化、ELU 和最大池化。'),
})
_add(_ENC, 'pdm_multiscale_mix', '多尺度季节与趋势混合', {
    'timemixer': ([7, 8, 9, 10, 11], '07 分解，08 仅在关闭通道独立时混合特征。09 将季节项由细到粗混合，10 将趋势项由粗到细混合，11 重组。'),
})
_add(_ENC, 'prob_sparse_attn', '编码概率稀疏注意力', {
    'informer': ([10], '10 实现完整编码层，包含注意力、残差、前馈与归一化。'),
})
_add(_ENC, 'timesnet_2d', '周期折叠与二维卷积', {
    'timesnet': ([7, 8, 9, 10], '07 检测周期，08 按周期折叠，09 执行二维卷积并展开，10 按周期权重融合。'),
})
_add(_ENC, 'transformer_attn', '多头自注意力', {
    'itransformer': ([5, 6], '05 投影查询、键和值，06 在变量 Token 之间做注意力。'),
    'patchtst': ([7], '每个变量独立计算片段之间的自注意力，07 还包含残差、归一化和前馈网络。'),
})


_add(_DEC, 'autocorr', '解码自相关与时延聚合', {
    'autoformer': ([8], ''),
})
_add(_DEC, 'cross_attn', '编解码交叉注意力', {
    'autoformer': ([9], '以解码状态查询编码输出，使用自相关和时延聚合实现跨序列交互。'),
    'crossformer': ([9], '每个解码层读取对应尺度的编码结果。'),
    'informer': ([15], '以无因果掩码的概率稀疏注意力读取编码结果。'),
    _NST: ([12], '交叉注意力同时接收 τ 和 Δ。'),
})
_add(_DEC, 'destationary_attn', '解码去平稳自注意力', {
    _NST: ([11], '汇总提及 τ 和 Δ。装配器给 11 的因果自注意力只传入 τ，12 的交叉注意力才同时接收两者。'),
})
_add(_DEC, 'dual_axis_attn', '解码双阶段注意力', {
    'crossformer': ([8], '08 先沿时间轴做自注意力，再通过路由器混合变量。跨编码尺度的查询另见 09。'),
})
_add(_DEC, 'fourier_attn', '解码频域自交互', {
    'fedformer': ([5], '05 的频域块由 07 的解码层调用，外层投影沿用父类 AutoCorrelationLayer 的前向方法。'),
})
_add(_DEC, 'fourier_cross_dec', '频域交叉注意力', {
    'fedformer': ([6], '06 嵌在 07 的解码层中。频域匹配后实际聚合的是键的频谱，值投影未参与这一步。'),
})
_add(_DEC, 'multiscale_future_dec', '多尺度未来投影', {
    'timemixer': ([12], '各尺度分别投影到预测长度，启用通道独立时还会映射回变量空间。'),
})
_add(_DEC, 'no_op', '解码透传', {
    'dlinear': ([5], '两路预测原样传给重构模块。'),
    'itransformer': ([9], '编码结果直接送往预测头。'),
    'patchtst': ([8], '装配器先恢复批次与变量维，08 原样传递。'),
    'timesnet': ([12], '编码结果直接送往预测头。'),
})
_add(_DEC, 'prob_sparse_attn', '解码概率稀疏自注意力', {
    'informer': ([14], '解码自注意力使用因果掩码。'),
})
_add(_DEC, 'prog_decomp_dec', '逐层分解与趋势累加', {
    'autoformer': ([10, 11], '10 分三次提取趋势，归入后处理的 11 投影趋势残差。装配器在解码循环中逐层累加。'),
    'fedformer': ([7], '07 包含层内分解、趋势投影和逐层累加，趋势初值来自 01。'),
})


_add(_POST, 'channel_indep_head', '通道独立预测头', {
    'timemixer': ([12], '没有独立文件。解码器的 12 在通道独立模式下将每个隐藏向量投影为一个数值，再恢复变量维。'),
})
_add(_POST, 'denorm_head', '反归一化', {
    'itransformer': ([11], ''),
    _NST: ([16], '装配器先截取预测窗口，16 再用 01 保存的统计量恢复尺度。'),
    'patchtst': ([10], '复用 02 保存的统计量，启用仿射变换时还会读取同一组权重与偏置。'),
    'timemixer': ([15], '使用第零尺度保存的统计量恢复融合后的预测。'),
    'timesnet': ([14], '14 先截取预测窗口，再恢复原始尺度。'),
})
_add(_POST, 'dual_branch_recon', '双分支预测重构', {
    'autoformer': ([13], ''),
    'dlinear': ([6], ''),
    'fedformer': ([9], '季节和趋势预测相加后，在 09 中截取最终预测窗口。'),
    'timemixer': ([13], '文件归入解码器。关闭通道独立时将主预测与 04 的趋势经回归后的结果相加，开启时透传。'),
})
_add(_POST, 'linear_head', '线性预测头', {
    'autoformer': ([12], '对季节分支归一化后投影，趋势分支另行累加。'),
    'crossformer': ([10, 11], '两份文件均归入解码器。每层的 10 预测片段，11 累加各层预测并重排，最后由 12 截取预测窗口。'),
    'fedformer': ([8], '08 投影季节表示，截取预测窗口在 09 中完成。'),
    'informer': ([17], ''),
    'itransformer': ([10], '计划称为通道独立预测头。每个变量共享同一线性投影，额外的时间标记 Token 随后被裁去。'),
    _NST: ([15], ''),
    'patchtst': ([9], '先展平每个变量的片段特征，再投影到预测长度。'),
    'timemixer': ([12], '文件归入解码器。12 的 predict_layers 为各尺度分别学习历史长度到预测长度的线性投影。'),
    'timesnet': ([13], '13 投影到输出变量，截取预测窗口在 14 中完成。'),
})
_add(_POST, 'multiscale_future_mix', '多尺度预测求和', {
    'timemixer': ([14], '14 将各尺度预测堆叠后直接沿尺度维求和，没有可学习的融合权重。'),
})
