"""Reviewed Autoformer graph recipes for the historical thirteen definitions.

The two overviews describe separate programs. The prediction case uses the
report configuration (96/48/24, 7 variables, d_model 64, two encoder layers,
one decoder layer, eval). Other tasks only have static, symbolic shapes.
A node can include an adjacent operation to keep the full graph legible.
The focused steps define the exact boundary, excluding those operations.
"""

MODEL = "Autoformer.py:"
LAYER = "Autoformer_EncDec.py:"
TEST = "verify_autoformer_composability.py:"

# Model.forecast 88–109 and Model.forward 143–146. The encoder group from
# eac to ed2 repeats twice. The decoder receives encoder memory only at cross.
NATIVE = [
    ("x", "历史序列", "x_enc [B,96,7]", []),
    ("pre", "series_decomp", "季节与趋势", ["x"]),
    ("init", "双路初始化", "均值与零 · x_dec", ["pre", "x"]),
    ("emb", "编码嵌入", "+ x_mark_enc", ["x"]),
    ("eac", "编码层 ×2 · 自相关", "→ Dropout", ["emb"]),
    ("ed1", "残差加与分解 1", "保留季节项", ["emb", "eac"]),
    ("eff", "编码前馈", "conv1 → conv2", ["ed1"]),
    ("ed2", "残差加与分解 2", "保留季节项", ["ed1", "eff"]),
    ("enorm", "my_Layernorm", "编码记忆 [B,96,64]", ["ed2"]),
    ("demb", "季节项解码嵌入", "+ x_mark_dec", ["init"]),
    ("dac", "解码自相关", "→ Dropout", ["demb"]),
    ("dd1", "残差加与分解 1", "季节项与趋势 1", ["demb", "dac"]),
    ("cross", "交叉相关", "K,V 来自编码器", ["dd1", "enorm"]),
    ("dd2", "Dropout 后加残差", "分解 2 · 趋势 2", ["dd1", "cross"]),
    ("dff", "解码前馈", "conv1 → conv2", ["dd2"]),
    ("dd3", "残差加与分解 3", "季节项与趋势 3", ["dd2", "dff"]),
    ("trend", "三路趋势求和", "Conv1d 64 → 7", ["dd1", "dd2", "dd3"]),
    ("acc", "趋势累加", "+ trend_init", ["trend", "init"]),
    ("dnorm", "my_Layernorm", "解码季节项", ["dd3"]),
    ("linear", "季节投影", "Linear 64 → 7", ["dnorm"]),
    ("sum", "两路相加", "forecast", ["linear", "acc"]),
    ("out", "截取末 24 步", "forward [B,24,7]", ["sum"]),
]

# TestF, lines 389–400. init_comp calls #1 internally. Helpers 209–214 and
# 303–312 add the residual directly, with no extra attention-output dropout.
# The trend convolution and final projection are constructed by the verifier.
TEST_F = [
    ("history", "历史序列", "x_enc [B,96,7]", []),
    ("init1", "#1 序列分解", "在 #2 内部调用", ["history"]),
    ("init2", "#2 双路初始化", "均值与零 · x_dec", ["init1", "history"]),
    ("enc3", "#3 编码嵌入", "+ x_mark_enc", ["history"]),
    ("enc4", "#4* 自相关", "编码叶子组 ×2", ["enc3"]),
    ("enc1a", "残差加 → #1", "丢弃趋势 1", ["enc3", "enc4"]),
    ("enc5", "#5* 前馈", "编码 [B,96,64]", ["enc1a"]),
    ("enc1b", "残差加 → #1", "丢弃趋势 2", ["enc1a", "enc5"]),
    ("enc7", "#7 季节归一化", "编码记忆 e_out", ["enc1b"]),
    ("dec3", "#3 季节初值嵌入", "+ x_mark_dec", ["init2"]),
    ("dec4", "#4* 自相关", "Q,K,V 来自解码", ["dec3"]),
    ("dec1a", "残差加 → #1", "季节项与趋势 1", ["dec3", "dec4"]),
    ("cross4", "#4* 交叉相关", "K,V 来自 e_out", ["dec1a", "enc7"]),
    ("dec1b", "残差加 → #1", "季节项与趋势 2", ["dec1a", "cross4"]),
    ("dec5", "#5* 前馈", "解码 [B,72,64]", ["dec1b"]),
    ("dec1c", "残差加 → #1", "季节项与趋势 3", ["dec1b", "dec5"]),
    ("delta", "三路趋势求和", "t_proj · Conv1d", ["dec1a", "dec1b", "dec1c"]),
    ("t", "累加初始趋势", "t_init + Δtrend", ["delta", "init2"]),
    ("dec7", "#7 季节归一化", "解码季节项", ["dec1c"]),
    ("proj", "季节投影", "dec_out_proj", ["dec7"]),
    ("recon11", "#11 相加与截尾", "预测 [B,24,7]", ["proj", "t"]),
]


def head_graph(task):
    """The historical run has an isolated head, not a forecast continuation."""
    marked = task == "imputation"
    classify = task == "classification"
    native = [
        ("x", "历史序列", "x_enc [B,L,C]", []),
        ("emb", "无位置嵌入", "传入 x_mark_enc" if marked else "时间特征为 None", ["x"]),
        ("enc", "Encoder", "编码输出 [B,L,D]", ["emb"]),
    ]
    assembled = [("input", "独立输入端", "无整模装配记录", [])]
    if classify:
        native.extend([
            ("act", "GELU → Dropout", "保留序列布局", ["enc"]),
            ("mask", "填充掩码", "x_mark_enc [B,L]", []),
            ("masked", "填充位置清零", "逐位置相乘", ["act", "mask"]),
            ("flat", "展平时间与特征", "[B,L × D]", ["masked"]),
            ("logits", "分类投影", "[B,num_class]", ["flat"]),
        ])
        assembled.extend([
            ("pad", "独立掩码输入", "x_mark_enc [B,L]", []),
            ("head13", "#13 分类头", "encoder_hidden", ["input", "pad"]),
            ("output", "分类输出", "[B,num_class]", ["head13"]),
        ])
    else:
        native.extend([
            ("proj", "线性投影", "D → c_out", ["enc"]),
            ("result", "插补输出" if marked else "异常检测重构", "[B,L,c_out]", ["proj"]),
        ])
        assembled.extend([
            ("head12", "#12 输出投影", "encoder_hidden", ["input"]),
            ("output", "逐时间步输出", "[B,L,c_out]", ["head12"]),
        ])
    return {"native": native, "assembled": assembled}


def site(key, label, native, assembled, *, layers=1, task="forecast", independent=None):
    entry = dict(id=key, label=label, layers=layers, task=task,
                 native=native, assembled=assembled)
    if independent is not None:
        entry["independent"] = independent
    return entry


def item(role, note, *sites):
    return dict(role=role, note=note, sites=list(sites))


def decomposition(key, label, node, reference, leaf, call, length, channels, layers=1):
    shape = f"[B,{length},{channels}]"
    steps = [
        "首尾各复制 12 个时间步",
        "交换时间轴与通道轴",
        "AvgPool1d · 窗口 25，步长 1",
        "换回原轴序，得到趋势 m",
        "季节 s = x − m",
        f"输出 s、m 各 {shape}",
    ]
    return site(key, label,
                ([node], reference + " · " + LAYER + "31–53",
                 [f"输入 x {shape}", "series_decomp → moving_avg", *steps]),
                ([leaf], call + " · series_decomposition.py:17–34",
                 [f"输入 x {shape}", "#1 → _MovingAverage", *steps]),
                layers=layers)


def embedding(key, label, native, name, line, leaf, call, length):
    data = "x_enc" if key == "A" else "seasonal_init"
    mark = "x_mark_enc" if key == "A" else "x_mark_dec"
    steps = [
        f"输入 {data} [B,{length},7]",
        "换轴 → 环形卷积 7 → 64 → 换回",
        f"{mark} → Linear 4 → 64",
        "数值特征与时间特征相加",
        "Dropout，不叠加位置编码",
        f"输出 [B,{length},64]",
    ]
    return site(key, label,
                ([native], MODEL + line + " · Embed.py:146–162",
                 [steps[0], "DataEmbedding_wo_pos", *steps[1:]]),
                ([leaf], TEST + call + " · data_embedding_without_position.py:27–48,91–100",
                 [steps[0], f"#3 · {name} 权重", *steps[1:]]))


def correlation(key, label, native, lines, leaf, call, length, layers=1):
    cross = key == "C"
    inputs = ([f"输入 Q [B,{length},64]", "编码 K,V [B,96,64]"] if cross else
              [f"输入 Q=K=V [B,{length},64]"])
    common = [
        "Q,K,V 投影为 4 头，每头 16 维",
        "K,V 取前 72 步与 Q 对齐" if cross else "Q,K,V 等长",
        "rFFT(Q) × conj(rFFT(K))",
        "irFFT → 对头与通道求均值",
        f"每个样本取前 {13 if length == 96 else 12} 个时延",
        "Softmax 加权聚合移位的 V",
        "拼接多头 → Linear",
        f"输出 [B,{length},64] 与 None",
    ]
    return site(key, label,
                ([native], LAYER + lines + " · AutoCorrelation.py:102–128,146–163",
                 [*inputs, "AutoCorrelationLayer", *common]),
                ([leaf], TEST + call + ",189 · auto_correlation_block.py:29–56,75–91",
                 [*inputs, "#4* 修补后按三维读取 V", *common]),
                layers=layers,
                independent=([], "auto_correlation_block.py:29–35",
                             [*inputs, "第 31 行读取 values.shape",
                              "期望四个维度，实际只有三个", "解包失败，无输出张量"]))


def feed_forward(key, label, native, lines, leaf, call, length, layers):
    shape = f"[B,{length},64]"
    start = [
        f"输入 x {shape}",
        f"transpose(-1,1) → [B,64,{length}]",
        f"conv1 · 1×1 → [B,128,{length}]",
        "GELU → Dropout",
        f"conv2 · 1×1 → [B,64,{length}]",
    ]
    output = f"输出 {shape}"
    return site(key, label,
                ([native], LAYER + lines,
                 [*start, "transpose(-1,1) → Dropout", output]),
                ([leaf], TEST + call + ",194 · conv_feed_forward.py:21–24",
                 [start[0], "#5* · TestF 内存修补版", *start[1:],
                  "transpose(-1,1) → Dropout", output]),
                layers=layers,
                independent=([], "conv_feed_forward.py:21–24",
                             [*start, "transpose(-1,2) · 同一轴",
                              "Dropout，未恢复时间轴",
                              f"静态输出 [B,64,{length}]"]))


def seasonal_norm(key, label, native, line, leaf, call, length):
    shape = f"[B,{length},64]"
    steps = [
        f"输入 x {shape}",
        "沿末维执行 LayerNorm",
        "对归一化结果沿时间轴求均值",
        f"把均值复制到 {length} 个时间步",
        f"输出 去均值季节项 {shape}",
    ]
    return site(key, label,
                ([native], LAYER + line + " · " + LAYER + "15–18",
                 [steps[0], "my_Layernorm", *steps[1:]]),
                ([leaf], TEST + call + " · seasonal_layer_norm.py:16–19",
                 [steps[0], "#7 · SeasonalLayerNorm", *steps[1:]]))


# Match a functional span of the helper, never a call to a public composite.
ENC_LAYER = ["eac", "ed1", "eff", "ed2"]
ENC_LEAVES = ["enc4", "enc1a", "enc5", "enc1b"]
DEC_LAYER = ["dac", "dd1", "cross", "dd2", "dff", "dd3", "trend"]
DEC_LEAVES = ["dec4", "dec1a", "cross4", "dec1b", "dec5", "dec1c", "delta"]


def projection_site(key, label, task, line):
    return site(key, label,
                (["proj"], MODEL + line,
                 ["输入 enc_out [B,L,D]", "self.projection · Linear",
                  "逐时间步映射 D → c_out", "输出 [B,L,c_out]"]),
                (["head12"], "imputation_anomaly_projection.py:11–15",
                 ["输入 encoder_hidden [B,L,D]", "#12 · 独立 Linear",
                  "逐时间步映射 D → c_out", "输出 [B,L,c_out]"]),
                task=task)


ITEMS = {
    "1": item("序列分解", "初始化保留两路输出，编码层舍弃趋势，解码层把三路趋势相加。各层的残差加法在分解前完成。",
              decomposition("A", "初始化", "pre", MODEL + "94", "init1",
                            "forecast_dual_initialization.py:27", 96, 7),
              decomposition("B", "编码 · 自相关后", "ed1", LAYER + "101", "enc1a", TEST + "211", 96, 64, 2),
              decomposition("C", "编码 · 前馈后", "ed2", LAYER + "105", "enc1b", TEST + "213", 96, 64, 2),
              decomposition("D", "解码 · 自相关后", "dd1", LAYER + "166", "dec1a", TEST + "305", 72, 64),
              decomposition("E", "解码 · 交叉相关后", "dd2", LAYER + "171", "dec1b", TEST + "307", 72, 64),
              decomposition("F", "解码 · 前馈后", "dd3", LAYER + "175", "dec1c", TEST + "309", 72, 64)),
    "2": item("季节与趋势初始化", "季节初值送入解码嵌入，趋势初值绕过编码器，直接参与解码端的趋势累加。",
              site("A", "预测初始化",
                   (["pre", "init"], MODEL + "90–99",
                    ["输入 x_enc [B,96,7] 与 x_dec", "历史均值复制 24 步",
                     "用 x_dec 的批量和通道数造零", "self.decomp 分解 x_enc",
                     "趋势末 48 步拼接均值", "季节末 48 步拼接零序列",
                     "输出两路，各 [B,72,7]"]),
                   (["init1", "init2"], TEST + "389 · forecast_dual_initialization.py:21–30",
                    ["输入 x_enc [B,96,7] 与 x_dec", "#2 复制均值并构造零序列",
                     "零序列沿用 x_enc 的数据类型", "调用 #1 得到季节项和趋势项",
                     "各取末 48 步，补零或补均值",
                     "输出 s_init、t_init 各 [B,72,7]"]))),
    "3": item("无位置编码嵌入", "同一定义在两路使用独立权重。编码侧读历史输入，解码侧读季节初值。",
              embedding("A", "编码嵌入", "emb", "enc_embedding", "101", "enc3", "390", 96),
              embedding("B", "解码嵌入", "demb", "dec_embedding", "104", "dec3", "396", 72)),
    "4": item("多头自相关与交叉相关", "原始实现将三维输入按四维解包。TestF 使用修补版，省略了原生层在相关输出之后的 Dropout。这里只对照评估态。",
              correlation("A", "编码 · 自相关", "eac", "96–99", "enc4", "210", 96, 2),
              correlation("B", "解码 · 自相关", "dac", "162–165", "dec4", "304", 72),
              correlation("C", "解码 · 交叉相关", "cross", "167–170", "cross4", "306", 72)),
    "5": item("卷积前馈", "原文件第 23 行把同一轴与自身交换。TestF 恢复了时间轴。残差相加和下一次分解都留在调用方。",
              feed_forward("A", "编码器", "eff", "103–104", "enc5", "212", 96, 2),
              feed_forward("B", "解码器", "dff", "173–174", "dec5", "308", 72, 1)),
    "6": item("单层渐进式编码", "TestF 未调用此类。每层用公开叶子拼装，独立的 #6 则使用私有自相关类并内联两次卷积。",
              site("A", "编码层",
                   (ENC_LAYER, LAYER + "95–106",
                    ["输入 x [B,96,64]", "自相关 → Dropout → 加残差",
                     "分解 1，保留季节项", "内联前馈卷积 → 加残差",
                     "分解 2，保留季节项", "输出 [B,96,64] 与注意力"]),
                   (ENC_LEAVES, TEST + "209–214",
                    ["输入 x [B,96,64]", "#4* 自相关 → 加残差", "#1 分解，保留季节项",
                     "#5* 前馈 → 加残差", "#1 再分解，保留季节项", "输出 [B,96,64] 与 None"]),
                   layers=2,
                   independent=([], "progressive_encoder_layer.py:19–35",
                                ["输入 x [B,96,64]", "_AutoCorrelationLayer",
                                 "Dropout → 加残差 → 私有分解",
                                 "内联 conv1 → GELU → conv2",
                                 "加残差 → 第二次私有分解",
                                 "输出 [B,96,64] 与注意力"]))),
    "7": item("季节项归一化", "两侧归一化各有一套参数。解码末端的线性投影在本组件之后。",
              seasonal_norm("A", "编码器末端", "enorm", "134–135", "enc7", "394", 96),
              seasonal_norm("B", "解码器末端", "dnorm", "198–199", "dec7", "398", 72)),
    "8": item("编码器堆栈", "TestF 未调用此类。#8 内部使用私有编码层与归一化，TestF 在两层叶子接线后调用 #7。",
              site("A", "完整编码器",
                   ([*ENC_LAYER, "enorm"], MODEL + "102 · " + LAYER + "129–137",
                    ["输入 enc_out [B,96,64]", "EncoderLayer · 第 1 层",
                     "EncoderLayer · 第 2 层", "每层收集注意力", "my_Layernorm",
                     "输出 [B,96,64] 与注意力列表"]),
                   ([*ENC_LEAVES, "enc7"], TEST + "391–394,209–214",
                    ["输入 e_in [B,96,64]", "逐层构造叶子，分别迁移权重",
                     "每层 #4* → 残差加 → #1", "再经 #5* → 残差加 → #1",
                     "共两层，丢弃注意力", "#7 季节归一化", "输出 e_out [B,96,64]"]),
                   independent=([], "autoformer_encoder.py:18–30,45–52",
                                ["输入 x [B,96,64]", "私有 _EncoderLayer ×2",
                                 "各层内联自相关、分解和前馈",
                                 "收集注意力，隐藏态另行归一化",
                                 "_SeasonalLayerNorm",
                                 "输出 [B,96,64] 与注意力列表"]))),
    "9": item("单层渐进式解码", "TestF 未调用此类。该范围含趋势增量的卷积投影，初始趋势的累加在层外。",
              site("A", "解码层",
                   (DEC_LAYER, LAYER + "161–179",
                    ["输入 [B,72,64] 与编码记忆", "自相关 → Dropout → 残差与分解",
                     "交叉相关 → Dropout → 残差与分解", "内联前馈 → 残差与分解",
                     "三路趋势求和 → 换轴", "Conv1d 64 → 7 → 换回",
                     "输出 [B,72,64]、增量 [B,72,7]"]),
                   (DEC_LEAVES, TEST + "303–312",
                    ["输入 d_in 与 e_out", "#4* 自相关 → 残差加 → #1",
                     "#4* 交叉相关 → 残差加 → #1", "#5* 前馈 → 残差加 → #1",
                     "趋势 1 + 趋势 2 + 趋势 3", "换轴 → t_proj 卷积 → 换回",
                     "输出 [B,72,64]、增量 [B,72,7]"]),
                   independent=([], "progressive_decoder_layer.py:19–41",
                                ["输入 x 与 cross", "私有自相关 → 残差与分解",
                                 "私有交叉相关 → 残差与分解", "内联卷积前馈 → 残差与分解",
                                 "三路趋势求和 → 卷积投影",
                                 "输出 [B,72,64]、增量 [B,72,7]"]))),
    "10": item("解码器堆栈", "TestF 未调用此类。叶子接线另建卷积和线性投影，季节项经线性投影，趋势增量与初值相加。",
               site("A", "完整解码器",
                    ([*DEC_LAYER, "acc", "dnorm", "linear"], MODEL + "105–106 · " + LAYER + "193–203",
                     ["输入 解码嵌入、编码记忆与趋势初值",
                      "DecoderLayer → 季节项与增量", "趋势初值加增量",
                      "季节项 → my_Layernorm", "Linear 64 → 7",
                      "输出两路，各 [B,72,7]"]),
                    ([*DEC_LEAVES, "dec7", "proj", "t"], TEST + "397–399,303–312",
                     ["输入 d_in、e_out、t_init", "自相关与交叉相关各用一份 #4*",
                      "#5* 前馈，共三次 #1 分解", "三路趋势求和 → t_proj",
                      "季节项 → #7 → dec_out_proj", "趋势项 = t_init + 趋势增量",
                      "输出 d_s、d_t 各 [B,72,7]"]),
                    independent=([], "autoformer_decoder.py:18–31,43–48",
                                 ["输入 x、cross、trend", "私有 _DecoderLayer ×1",
                                  "趋势分支加上卷积投影的增量",
                                  "季节项 → _SeasonalLayerNorm",
                                  "Linear 64 → 7", "输出两路，各 [B,72,7]"]))),
    "11": item("双路重构与截取", "原模型在 forecast 相加，在 forward 截尾。#11 将这两步放在一个组件内。",
               site("A", "预测输出",
                    (["sum", "out"], MODEL + "108,146",
                     ["输入两路，各 [B,72,7]", "forecast · 趋势项加季节项",
                      "forward · 取末 24 步", "输出 [B,24,7]"]),
                    (["recon11"], TEST + "400 · dual_branch_reconstruction.py:15–17",
                     ["输入 d_s、d_t 各 [B,72,7]", "#11 · 季节项加累计趋势",
                      "切片 [:,-24:,:]", "输出 [B,24,7]"]))),
    "12": item("插补与异常检测投影", "插补时传入时间特征，异常检测时传入 None。两个任务共用投影定义，历史拆解只保留独立头部。",
               projection_site("A", "插补", "imputation", "116"),
               projection_site("B", "异常检测", "anomaly_detection", "124")),
    "13": item("分类头", "分类时编码嵌入不接时间特征。x_mark_enc 在头部充当填充掩码。历史拆解只保留独立头部。",
               site("A", "分类",
                    (["act", "masked", "flat", "logits"], MODEL + "133–141",
                     ["输入编码表示与掩码 [B,L]", "GELU → Dropout",
                      "乘以 x_mark_enc.unsqueeze(-1)", "展平为 [B,L × D]",
                      "self.projection", "输出 logits [B,num_class]"]),
                    (["head13"], "classification_head.py:13–17",
                     ["输入 encoder_hidden 与填充掩码", "#13 · GELU → Dropout",
                      "掩码扩为 [B,L,1] 后相乘", "reshape → [B,L × D]",
                      "Linear → 类别分数", "输出 logits [B,num_class]"]),
                    task="classification")),
}

RECIPES = {"af13": {"graphs": {
    "forecast": {"native": NATIVE, "assembled": TEST_F},
    **{task: head_graph(task) for task in ("imputation", "anomaly_detection", "classification")},
}, "items": ITEMS}}
