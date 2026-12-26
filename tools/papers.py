"""Independently drawn, conceptual paper maps. An empty mapping means no paper box."""
# Consecutive stages describe functional correspondence, never experiment lineage.
PAPERS = {
    "autoformer": ("Fig. 1 · p. 4", 4, [
        ("x","历史输入","Encoder input",""),
        ("ac","Auto-Correlation","编码器 × N","x"),
        ("ed1","残差相加与分解","季节分支","ac x"),
        ("ef","Feed Forward","编码器 FFN","ed1"),
        ("ed2","残差相加与分解","编码记忆","ef ed1"),
        ("init","序列分解与初始化","季节项 / 趋势项","x"),
        ("self","Auto-Correlation","解码器 × M","init"),
        ("dd1","残差相加与分解","趋势 1","self init"),
        ("cross","Auto-Correlation","编码器与解码器","dd1 ed2"),
        ("dd2","残差相加与分解","趋势 2","cross dd1"),
        ("df","Feed Forward","解码器 FFN","dd2"),
        ("dd3","残差相加与分解","趋势 3","df dd2"),
        ("trend","趋势累加","初始趋势 + 残差","init dd1 dd2 dd3"),
        ("pred","相加预测","季节项 + 趋势项","dd3 trend"),
    ], ["init","","ac ed1 ef ed2","self dd1 cross dd2 df dd3 trend","pred"]),
    "crossformer": ("作者项目 · Fig. 1–3", None, [
        ("x","多变量输入","时间 × 维度",""),
        ("dsw","DSW 嵌入","维度内分段","x"),
        ("tsa","双阶段注意力","跨时间 / 跨维度","dsw"),
        ("s","分段合并 + TSA","多尺度编码","tsa"),
        ("q","可学习的位置","解码查询",""),
        ("d1","解码层","细尺度","dsw q"),
        ("d2","解码层","跨尺度","tsa d1"),
        ("d3","解码层","粗尺度","s d2"),
        ("sum","分尺度预测相加","最终预测","d1 d2 d3"),
    ], ["","dsw","tsa s","d1 d2 d3 sum",""]),
    "dlinear": ("方法说明 · p. 4",4,[
        ("x","历史序列","X",""), ("ma","移动平均","趋势分量","x"),
        ("r","去除趋势","季节分量","x ma"),("t","趋势映射","Linear","ma"),
        ("s","季节映射","Linear","r"),("y","逐元素相加","预测序列","s t")
    ], ["ma r","","s t","","y"]),
    "fedformer": ("Fig. 2 · p. 3",3,[
        ("x","历史输入","时间序列",""),("feb","频域增强块","Encoder · FEB","x"),
        ("ed1","MOE Decomp","编码残差分解 1","feb x"),
        ("ef","Feed Forward","编码器前馈","ed1"),
        ("ed","MOE Decomp","编码残差分解 2","ef ed1"),
        ("init","分解初始化","季节 / 趋势","x"),
        ("db","频域增强块","Decoder · FEB","init"),
        ("d1","MOE Decomp","解码趋势 1","db init"),
        ("att","频域增强注意力","FEA","d1 ed"),
        ("d2","MOE Decomp","解码趋势 2","att d1"),
        ("ff","Feed Forward","解码器前馈","d2"),
        ("d","MOE Decomp","解码趋势 3","ff d2"),
        ("t","趋势累加","初值与三项趋势","init d1 d2 d"),
        ("y","预测","季节项 + 趋势项","d t")
    ],["init","","feb ed1 ef ed","db d1 att d2 ff d t","y"]),
    "informer": ("Fig. 2 · p. 2",2,[
        ("x","长序列输入","历史窗口",""),("emb","输入表示","数值、时间和位置","x"),
        ("a","ProbSparse","稀疏自注意力","emb"),("ds","蒸馏与堆栈","缩短序列","a"),
        ("q","解码输入","起始段 + 预测占位",""),("m","掩码注意力","Masked attention","q"),
        ("d","交叉注意力","生成式解码器","m ds"),("y","全连接输出","一次预测多步","d")
    ],["","emb q","a ds","m d y",""]),
    "itransformer": ("Fig. 4 · p. 4",4,[
        ("x","多变量历史","时间 × 变量",""),("inv","反转维度","每个变量一条序列","x"),
        ("emb","序列嵌入","每个变量一个 token","inv"),("att","多变量自注意力","变量间交互","emb"),
        ("norm","残差与归一化","LayerNorm","att emb"),
        ("ff","共享前馈网络","逐变量处理","norm"),
        ("norm2","残差与归一化","Encoder × L","ff norm"),
        ("y","投影","各变量的未来序列","norm2")
    ],["","inv emb","att norm ff norm2","","y"]),
    "nonstationary_transformer": ("Fig. 2 · p. 4",4,[
        ("x","非平稳序列","原始信号",""),("stat","统计量","均值 / 标准差","x"),
        ("norm","序列平稳化","标准化","x stat"),("project","因子学习","τ、Δ","x stat"),
        ("emb","序列嵌入","Embedding","norm"),
        ("enc","编码器","去平稳注意力","emb project"),("dec","解码器","去平稳注意力","emb project enc"),
        ("denorm","反归一化","恢复尺度","dec stat"),("y","预测序列","原量纲","denorm")
    ],["stat norm project","emb","enc","dec","denorm"]),
    "patchtst": ("Fig. 1(a–b) · p. 4 · 反归一化见 p. 5",4,[
        ("x","多变量序列","通道独立",""),("n","实例归一化","每个通道","x"),
        ("p","切分为 Patch","滑动窗口","n"),("e","线性映射","位置编码","p"),
        ("a","Transformer","共享编码器","e"),("h","展平与映射","预测头","a"),
        ("r","反归一化","预测序列","h n")
    ],["n","p e","a","","h r"]),
    "timemixer": ("Fig. 1 与式 (3) · p. 4",4,[
        ("x","原始序列","历史窗口",""),("down","多尺度采样","逐级下采样","x"),
        ("emb","嵌入","多尺度表示","down"),("dec","季节趋势分解","PDM","emb"),
        ("s","季节混合","细 → 粗","dec"),("t","趋势混合","粗 → 细","dec"),
        ("ff","逐尺度相加与前馈","Feed Forward","s t"),
        ("res","残差相加","PDM × L","ff emb"),
        ("p","多预测器","FMM","res"),("sum","混合预测","各尺度相加","p")
    ],["down","emb","dec s t ff res","","p sum"]),
    "timesnet": ("Fig. 3 · p. 5 · 式 (4–6) 见 pp. 4–5",5,[
        ("x","时间序列","一维变化",""),("emb","嵌入","特征表示","x"),
        ("fft","频谱分析","选取主要周期","emb"),
        ("weight","振幅归一化","Softmax","fft"),
        ("reshape","补齐并按周期折叠","多组二维变化","emb fft"),
        ("inc","二维卷积","Inception 模块","reshape"),("flat","展开至一维","返回原长度","inc"),
        ("sum","自适应聚合","按振幅加权","weight flat"),
        ("res","残差相加","TimesBlock × L","sum emb"),
        ("y","任务头","预测序列","res")
    ],["","emb","fft weight reshape inc flat sum res","","y"])
}

HISTORY = ["init ed1 ed2 dd1 dd2 dd3","init","","ac self cross","ef df","ac ed1 ef ed2","",
           "ac ed1 ef ed2","self dd1 cross dd2 df dd3","self dd1 cross dd2 df dd3 trend","pred","",""]
