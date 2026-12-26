"""Short reading notes for the source figures. Page numbers refer to the PDFs."""

INSIGHTS = {
    # Autoformer, pp. 3–6, Figs. 1–2.
    "autoformer": (
        "**渐进式分解**把移动平均放进网络内部。编码器逐层提取季节项，解码器把每次分解出的趋势累加到初值上。"
        "**自相关机制**找出重复模式对应的时延，按时延平移并加权聚合整段序列。最终预测由季节项与累计趋势相加得到。"
    ),
    # Crossformer, pp. 3–6, Figs. 1–3. The experiment uses e_layers=2.
    "crossformer": (
        "**DSW 嵌入**沿每个变量的时间轴分段。**双阶段注意力（TSA）**先关联同一变量的不同时段，再通过少量路由向量在变量之间交换信息。"
        "编码器逐级合并相邻片段，解码器将各尺度的预测相加。图 3 示意三层编码、四层解码，本次实验用两层编码、三层解码。"
    ),
    # Are Transformers Effective for Time Series Forecasting?, p. 4, §4.
    "dlinear": (
        "移动平均提取趋势，原序列减去趋势得到季节残差。**两条线性分支**各自沿时间轴把整段历史直接映射到未来各步，再把预测逐点相加。"
        "本次实验的实现还在分解前加入了输入投影，可在每个时刻混合通道。"
    ),
    # FEDformer, pp. 3–6, §§3.1–3.4.
    "fedformer": (
        "**频域增强**让模型在傅里叶或小波表示上提取特征，并在编码与解码之间传递信息。"
        "论文的 **MOE 分解**按输入加权组合多个窗口的移动平均，以适应不同周期。"
        "本次实验使用傅里叶分支，分解只用一个窗口。"
    ),
    # Informer, pp. 3–4, query sparsity, distilling and decoder.
    "informer": (
        "**ProbSparse 注意力**通过抽样估计哪些查询的注意力分布偏离均匀分布最远，集中计算这些查询与全部键的关系。"
        "编码器用卷积和池化逐层缩短序列。解码器接收一段已知历史和未来占位，一次输出整个预测窗口。"
    ),
    # iTransformer, pp. 4–5, Fig. 4 and Eq. (1).
    "itransformer": (
        "iTransformer 把每个变量的整段历史映射成一个 **变量 token**，再沿变量轴计算自注意力。"
        "注意力矩阵的每个元素对应一对变量。共享的前馈网络逐个处理这些向量，最后为每个变量投影出完整的未来序列。"
    ),
    # Non-stationary Transformers, pp. 4–6, Fig. 2 and Eq. (6).
    "nonstationary_transformer": (
        "**序列平稳化**按窗口和变量标准化输入，预测后再恢复原量纲。"
        "为保留标准化削弱的波动信息，**去平稳注意力**从原序列及其统计量学习缩放因子 τ 和偏移向量 Δ，在 Softmax 前调整注意力分数。"
    ),
    # PatchTST, pp. 4–5, Fig. 1(a–c). The archived test uses FlattenHead.
    "patchtst": (
        "**Patching** 将相邻时间点组成片段，每个片段作为一个 token，保留局部变化并缩短注意力序列。"
        "**通道独立（CI）**让各通道分别计算注意力，共享嵌入和编码器参数。"
        "论文还研究了掩盖并重构不重叠片段的**自监督预训练**。本次实验只核对带预测头的监督预测路径。"
    ),
    # TimeMixer, pp. 4–5, Eqs. (3)–(6).
    "timemixer": (
        "同一段历史经下采样形成多个时间尺度。**PDM** 在各尺度分解历史序列，把季节细节从细尺度传向粗尺度，把趋势信息从粗尺度传回细尺度。"
        "**多预测器混合（FMM）**让每个尺度分别预测同一段未来，再将各路结果相加。"
    ),
    # TimesNet, pp. 4–5, Fig. 3 and Eqs. (4)–(6).
    "timesnet": (
        "**TimesBlock** 从频谱中选出多个主要周期，按每个周期分别折叠序列。"
        "二维卷积由此能同时观察一个周期内部的变化，以及不同周期间相同位置的变化。"
        "各路结果展开回时间轴，再按归一化的频谱振幅加权合并。"
    ),
}


# Yunhao Zhang and Junchi Yan, Crossformer, ICLR 2023, Fig. 3 (HED), p. 5.
# https://openreview.net/pdf?id=vSVLM2j9eie#page=5
# The authors published the standalone figure in the official README.
# Save this PNG verbatim as papers/crossformer.png, without cropping or scaling:
# https://raw.githubusercontent.com/Thinklab-SJTU/Crossformer/c10c8eadb153d1dd9798250967747ca3ebb81383/pic/HED.PNG
# SHA-256 e5edc510fc0e1ddf59e816ca5cd2aa3b4403c1b74766712a8b7529f141389116
# Mark the visible front faces of the overlapping plates. The drawing groups
# encoder layers 2–3 and decoder layers 2–3 by role, not experimental depth.
def _boxes(*rects):
    """Convert measured pixel rectangles (x, y, w, h) to top-left fractions."""
    return [(x / 1219, y / 792, w / 1219, h / 792) for x, y, w, h in rects]


CROSSFORMER = ("Fig. 3", 5, {
    "x": _boxes((23, 718, 70, 38)),
    "dsw": _boxes((514, 575, 148, 58)),
    "tsa": _boxes((128, 592, 301, 27)),
    "s": _boxes((128, 506, 301, 27), (128, 420, 301, 27)),
    "q": _boxes((622, 643, 524, 136)),
    "d1": _boxes((669, 572, 295, 28)),
    "d2": _boxes((669, 479, 295, 28)),
    "d3": _boxes((669, 382, 295, 28), (669, 290, 295, 27)),
    "sum": _boxes((1175, 162, 31, 32), (1175, 275, 31, 29), (1175, 371, 31, 29)),
})
