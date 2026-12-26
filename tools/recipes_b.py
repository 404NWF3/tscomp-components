"""Reviewed forecast paths for the fixed-slot experiment.

Dimensions follow verify_coarse.py (batch size 2). The assembly paths follow
verify_coarse_two_layer.py, including its explicit identity calls and failures.
A graph node can represent multiple operations. Its two zoom sequences keep the
source boundary separate from the component interface.
"""


def _site(key, label, native, assembled, layers=1):
    return dict(id=key, label=label, layers=layers, task="forecast",
                native=native, assembled=assembled)


def _item(role, note, native, assembled, label="预测路径", layers=1, extra=()):
    return dict(role=role, note=note,
                sites=[_site("A", label, native, assembled, layers), *extra])


# verify_dlinear, lines 192–196. Input projection precedes decomposition.
DLINEAR = {
    "graphs": {"forecast": {
        "native": [
            ("x", "历史输入", "[2,96,7]", []),
            ("proj", "input_proj", "Linear 7 → 7", ["x"]),
            ("trend", "趋势", "MovingAvg · 25", ["proj"]),
            ("season", "季节残差", "投影值 − 趋势", ["proj", "trend"]),
            ("s", "Linear_Seasonal", "96 → 24", ["season"]),
            ("t", "Linear_Trend", "96 → 24", ["trend"]),
            ("add", "逐元素相加", "[2,7,24]", ["s", "t"]),
            ("out", "换轴后返回", "[2,24,7] 和 None", ["add"]),
        ],
        "assembled": [
            ("x", "历史输入", "[2,96,7]", []),
            ("emb", "嵌入槽位", "输入投影 7 → 7", ["x"]),
            ("pre", "预处理槽位", "移动平均分解", ["emb"]),
            ("s", "编码器 · 季节", "96 → 24", ["pre"]),
            ("t", "编码器 · 趋势", "96 → 24", ["pre"]),
            ("dec", "解码器 · 透传", "保留两个张量", ["s", "t"]),
            ("post", "后处理", "求和并交换轴", ["dec"]),
            ("out", "预测张量", "[2,24,7]", ["post"]),
        ],
    }},
    "items": {
        "embedding_tokenization": _item(
            "逐时点输入投影", "投影在分解之前。输入和输出均为 7 维，权重仍会混合变量。",
            (["proj"], "dlinear.py:97,137", [
                "输入 x [2,96,7]",
                "各时点共用 input_proj",
                "Linear 7 → 7，含偏置",
                "输出 [2,96,7] → 分解",
            ]),
            (["emb"], "embedding_tokenization.py:12–28", [
                "输入 x [2,96,7]",
                "检查三维输入与末轴宽度",
                "input_proj · Linear 7 → 7",
                "输出 p1 [2,96,7] → pre",
            ])),
        "preprocessing": _item(
            "趋势与季节分解", "两路输出均保留时间轴，换轴和时间外推归入编码器。",
            (["trend", "season"], "dlinear.py:35–40,61–63,140", [
                "输入 投影值 [2,96,7]",
                "首尾各复制 12 步 → 长度 120",
                "换轴 → AvgPool1d(25,1) → 换回",
                "趋势为均值，季节为输入减趋势",
                "输出 季节、趋势 各 [2,96,7]",
            ]),
            (["pre"], "preprocessing.py:19–23,33–36,47–54", [
                "输入 projected_x [2,96,7]",
                "检查维数 → SeriesDecomposition",
                "两端各填充 12 步，换轴后池化",
                "25 步均值换回原轴 → 趋势",
                "季节 = projected_x − 趋势",
                "输出 s1、t1 各 [2,96,7]",
            ])),
        "encoder": _item(
            "双路线性外推", "两支使用不同权重，各自跨变量共享。逐槽位检查只对比两支合成后的预测。",
            (["s", "t"], "dlinear.py:111–112,143–144,160–161", [
                "输入 季节、趋势 各 [2,96,7]",
                "两路 permute(0,2,1) → [2,7,96]",
                "季节走 Linear_Seasonal",
                "趋势走 Linear_Trend",
                "分别沿时间轴做 Linear 96 → 24",
                "输出 两路预测 各 [2,7,24]",
            ]),
            (["s", "t"], "encoder.py:29–32,43–54,75–78", [
                "输入 s1、t1 各 [2,96,7]",
                "检查双路同形、长度和通道数",
                "换轴 → [2,7,96]",
                "季节与趋势分别投影 96 → 24",
                "输出 s2、t2 各 [2,7,24]",
            ])),
        "decoder": _item(
            "双路透传", "原模型在线性外推后直接相加。拆解器为固定槽位保留两路透传。",
            (["s", "t", "add"], "dlinear.py:160–164", [
                "输入 双路预测 各 [2,7,24]",
                "此处没有独立解码层",
                "原值直接送入相加操作",
                "交接 两路各 [2,7,24]",
            ]),
            (["dec"], "decoder.py:11–12", [
                "输入 s2、t2 各 [2,7,24]",
                "按原顺序返回两个张量",
                "输出 s3、t3 各 [2,7,24]",
            ])),
        "postprocessing": _item(
            "双路重构与换轴", "原模型额外返回空注意力占位。回装验收只对比预测张量。",
            (["add", "out"], "dlinear.py:164–169", [
                "输入 双路预测 各 [2,7,24]",
                "季节预测 + 趋势预测",
                "permute(0,2,1) → 时间轴居中",
                "输出 [2,24,7] 和 None",
            ]),
            (["post", "out"], "postprocessing.py:11–23", [
                "输入 s3、t3 各 [2,7,24]",
                "检查同形与三维布局",
                "逐元素相加 → permute(0,2,1)",
                "输出 预测张量 [2,24,7]",
            ])),
    },
}


# verify_patchtst, lines 230–259. Each envelope carries the same RevINState.
# The assembled forecast terminates at the attempted read of subtract_last.
PATCHTST = {
    "graphs": {"forecast": {
        "native": [
            ("x", "历史输入", "[2,96,64]", []),
            ("proj", "input_proj", "Linear 64 → 7", ["x"]),
            ("norm", "RevIN · 正向", "均值、标准差、仿射", ["proj"]),
            ("patch", "PatchEmbedding", "补 8 步 · 12 片", ["norm"]),
            ("pos", "叠加位置编码", "[14,12,64]", ["patch"]),
            ("enc", "EncoderLayer × 2", "4 头自注意力", ["pos"]),
            ("unfold", "还原批次和通道", "[2,7,12,64]", ["enc"]),
            ("head", "FlattenHead", "768 → 24", ["unfold"]),
            ("inv", "换轴与逆 RevIN", "复用正向状态", ["head", "norm"]),
            ("out", "预测输出", "[2,24,7] 和 None", ["inv"]),
        ],
        "assembled": [
            ("x", "历史输入", "[2,96,64]", []),
            ("pre", "预处理", "投影 → RevIN", ["x"]),
            ("state", "RevINState", "统计量与仿射参数", ["pre"]),
            ("emb", "切片与嵌入", "12 片 · 位置编码", ["pre"]),
            ("enc", "EncoderSlot", "两层 · 独立通道", ["emb"]),
            ("dec", "DecoderSlot", "原样返回封装对象", ["enc"]),
            ("head", "后处理 · 预测头", "还原通道 → 投影", ["dec"]),
            ("inv", "后处理 · 恢复", "逆仿射后乘标准差", ["head", "state"]),
            ("error", "状态读取失败", "缺少 subtract_last", ["inv"]),
        ],
    }},
    "items": {
        "preprocessing": _item(
            "投影与可逆归一化", "原模型在 RevIN 实例内缓存状态。拆解版将统计量和仿射参数装入 RevINState，未保存 subtract_last。",
            (["proj", "norm"], "patchtst.py:45–74,281–284,337–341", [
                "输入 x [2,96,64]",
                "逐时点 Linear 64 → 7",
                "按时间缓存均值与标准差",
                "减均值，除以 √(方差 + 1e−5)",
                "逐变量仿射缩放与平移",
                "输出 [2,96,7]，状态留在 RevIN",
            ]),
            (["pre", "state"], "patchtst_slots.py:19–33,59–93", [
                "输入 x [2,96,64]",
                "input_proj 64 → 7",
                "按时间缓存均值、标准差",
                "中心化 → 除标准差 → 仿射",
                "记录仿射参数，未记录模式开关",
                "输出 value [2,96,7] 与 state",
            ])),
        "embedding_tokenization": _item(
            "分片与位置编码", "末端复制 8 步得到 12 个窗口。变量并入批次，后续注意力只在单变量的片段间计算。",
            (["patch", "pos"], "patchtst.py:110–125,135–137,344–354", [
                "输入 归一化序列 [2,96,7]",
                "换轴 → [2,7,96]，末尾补 8 步",
                "unfold · 片长 16，步长 8",
                "12 片分别投影 16 → 64",
                "合并批次和通道，加可学位置编码",
                "输出 [14,12,64]",
            ]),
            (["emb"], "patchtst_slots.py:134–155,178–197,205–211", [
                "输入 value [2,96,7] 与 state",
                "转为 [2,7,96]，复制末值 8 次",
                "unfold(16,8) → [2,7,12,16]",
                "Linear 16 → 64，检查位置表容量",
                "合并批次与通道，加位置编码",
                "输出 [14,12,64]，保留 state",
            ])),
        "encoder": _item(
            "通道独立编码", "按配置展开两层。残差在归一化之前相加，层间保留片段顺序。",
            (["enc"], "patchtst.py:206–229,299–308,357–358", [
                "层输入 [14,12,64]",
                "4 头自注意力，Q/K/V 均取输入",
                "Dropout → 加残差 → LayerNorm",
                "Linear 64 → GELU → Dropout",
                "Linear 64 → Dropout",
                "再加残差 → LayerNorm",
                "层输出 [14,12,64]",
            ]),
            (["enc"], "patchtst_slots.py:241–252,265–299", [
                "层输入 envelope.value [14,12,64]",
                "沿 12 个片段做 4 头自注意力",
                "norm1(x + Dropout(注意力输出))",
                "Linear → GELU → Dropout",
                "Linear → Dropout",
                "norm2(x + ff(x))",
                "层输出 [14,12,64]，保留状态",
            ]), "片段编码层", 2),
        "decoder": _item(
            "片段与状态透传", "原模型直接还原通道。拆解版连同归一化状态一起传递，逐槽位验收仅检查 value。",
            (["enc", "unfold"], "patchtst.py:357–361", [
                "输入 最后一层输出 [14,12,64]",
                "没有独立解码层",
                "原值直接交给后续 reshape",
                "交接 [14,12,64]",
            ]),
            (["dec"], "patchtst_slots.py:302–311", [
                "输入 env3 · value [14,12,64]",
                "直接返回原 SlotEnvelope",
                "输出 env4 · value 和 state 不变",
            ])),
        "postprocessing": _item(
            "预测头与逆归一化", "回装在读取 state.subtract_last 时中断。预测头又在权重迁移后动态创建，修补字段后的数值一致性尚未验证。",
            (["unfold", "head", "inv", "out"], "patchtst.py:76–84,187–191,361–384", [
                "输入 [14,12,64] 和 RevIN 状态",
                "还原 [2,7,12,64]，按需建头",
                "每个变量展平 12 × 64 → 768",
                "共享 Linear 768 → 24，Dropout",
                "换轴 → [2,24,7]",
                "逆仿射 → 乘标准差 → 加均值",
                "输出 [2,24,7] 和 None",
            ]),
            (["head", "inv", "error"], "patchtst_slots.py:338–386,428–430", [
                "输入 env4 · [14,12,64] 与状态",
                "按片数建头，还原 [2,7,12,64]",
                "展平 → Linear 768 → 24",
                "Dropout → 换轴 [2,24,7]",
                "逆仿射 → 乘 state.std",
                "访问 state.subtract_last 失败",
                "无预测输出 · AttributeError",
            ])),
    },
}


# verify_itransformer, lines 484–516. The adapter in the exception handler
# belongs to a separate check, not to the unmodified five-slot path.
ITRANSFORMER = {
    "graphs": {"forecast": {
        "native": [
            ("x", "历史序列", "x_enc [2,96,7]", []),
            ("mark", "时间特征", "[2,96,4]", []),
            ("norm", "沿时间轴标准化", "保存均值和标准差", ["x"]),
            ("invert", "倒置并拼接", "7 个变量 + 4 个标记", ["norm", "mark"]),
            ("proj", "变量嵌入", "Linear 96 → 64", ["invert"]),
            ("enc", "EncoderLayer × 2", "变量间自注意力", ["proj"]),
            ("ln", "末端 LayerNorm", "[2,11,64]", ["enc"]),
            ("head", "projection", "64 → 24 · 换轴", ["ln"]),
            ("cut", "保留原始变量", "11 → 7", ["head"]),
            ("inv", "反标准化", "逐变量恢复", ["cut", "norm"]),
            ("out", "截取末 24 步", "[2,24,7]", ["inv"]),
        ],
        "assembled": [
            ("x", "历史序列", "x_enc [2,96,7]", []),
            ("mark", "时间特征", "[2,96,4]", []),
            ("pre", "预处理", "返回值和统计量", ["x"]),
            ("emb", "倒置嵌入", "[2,11,64]", ["pre", "mark"]),
            ("enc", "编码器", "两层与末端归一化", ["emb"]),
            ("dec", "解码器 · 透传", "保留 11 个词元", ["enc"]),
            ("head", "后处理 · 投影", "换轴 → [2,24,11]", ["dec"]),
            ("cut", "按词元数量裁剪", "11 → 11", ["head"]),
            ("error", "反标准化中断", "11 列 ≠ 7 组统计量", ["cut", "pre"]),
        ],
    }},
    "items": {
        "preprocessing": _item(
            "逐变量标准化", "统计量只覆盖 7 个原始变量。逐槽位验收检查能否恢复输入，未单独对比原模型的统计量。",
            (["norm"], "iTransformer.py:50–57", [
                "输入 x_enc [2,96,7]",
                "沿时间求均值并 detach",
                "中心化 → √(总体方差 + 1e−5)",
                "各变量除以自身标准差",
                "保存统计量 [2,1,7] 和 N = 7",
                "输出 标准化序列 [2,96,7]",
            ]),
            (["pre"], "preprocessing.py:11–25", [
                "输入 x_enc [2,96,7]",
                "检查三维输入，求均值并 detach",
                "减均值 → 除以 √(总体方差 + 1e−5)",
                "保存 means、stdev 各 [2,1,7]",
                "输出字典含 x_enc [2,96,7]",
            ])),
        "embedding_tokenization": _item(
            "变量与时间标记嵌入", "合并后有 11 个词元，每个词元仍有 96 步历史。线性层作用于时间轴。",
            (["invert", "proj"], "iTransformer.py:60 · Embed.py:129–143", [
                "输入 [2,96,7] 与标记 [2,96,4]",
                "分别换轴 → [2,7,96] 和 [2,4,96]",
                "沿词元轴拼接 → [2,11,96]",
                "共享 Linear 96 → 64 → Dropout",
                "输出 [2,11,64]",
            ]),
            (["emb"], "embedding_tokenization.py:17–49", [
                "输入 x_enc 与 x_mark_enc",
                "两路 permute(0,2,1)，检查长度",
                "变量在前，标记在后 → [2,11,96]",
                "检查末轴为 96，投影到 64 维",
                "输出 Dropout 后 [2,11,64]",
            ])),
        "encoder": _item(
            "跨变量自注意力", "两层共享相同的结构。原版额外返回注意力列表，拆解版只返回最终归一化张量。",
            (["enc", "ln"], "iTransformer.py:24–36,61 · Transformer_EncDec.py:39–80", [
                "层输入 [2,11,64]",
                "Q、K、V 同源，4 头各 16 维",
                "11 个词元全注意力，无因果掩码",
                "投影 → Dropout → 残差与 norm1",
                "换轴 → 1×1 卷积 64 → 128",
                "GELU、Dropout、卷积还原并换回",
                "Dropout → 残差与 norm2",
                "两层后 LayerNorm → [2,11,64]",
            ]),
            (["enc"], "encoder.py:12–20,46–57,84–112", [
                "层输入 [2,11,64]",
                "4 头投影，QKᵀ 除以 √16",
                "softmax → Dropout → 加权 V",
                "合并头，输出投影后加残差与归一化",
                "1×1 卷积，通道 64 → 128 → 64",
                "含 GELU 与 Dropout，换回词元轴",
                "第二次残差与归一化",
                "两层后 norm 输出 [2,11,64]",
            ]), "变量编码层", 2),
        "decoder": _item(
            "编码结果透传", "预测投影归入后处理。装配脚本显式调用透传组件，时间标记词元仍在其中。",
            (["ln", "head"], "iTransformer.py:61–63", [
                "输入 编码结果 [2,11,64]",
                "没有解码层或交叉注意力",
                "直接交给预测投影",
                "交接 [2,11,64]",
            ]),
            (["dec"], "decoder.py:15–16", [
                "输入 编码结果 [2,11,64]",
                "return x · 不删除时间标记",
                "输出 [2,11,64]",
            ])),
        "postprocessing": _item(
            "预测投影与变量裁剪", "拆解版用 11 个词元代替 7 个变量。逐槽位检查在反标准化前报错，脚本随后只运行了加外置裁剪的回装。",
            (["head", "cut", "inv", "out"], "iTransformer.py:57–67,121–122", [
                "输入 [2,11,64]，原始 N = 7",
                "逐词元投影 64 → 24",
                "换轴 → [2,24,11]",
                "取前 N 个变量 → [2,24,7]",
                "乘标准差再加均值，截取末 24 步",
                "输出 [2,24,7]",
            ]),
            (["head", "cut", "error"], "postprocessing.py:40–60,75–83", [
                "输入 [2,11,64]，统计量 [2,1,7]",
                "Linear 64 → 24，换轴",
                "取 encoded.shape[1] = 11",
                "前 11 列仍为 [2,24,11]",
                "变量数与统计量宽度不符",
                "无预测输出 · ValueError",
            ])),
    },
}


# verify_timesnet, lines 390–400. The periods are input-dependent. The two
# TimesBlocks use the same LayerNorm instance after each residual addition.
TIMESNET = {
    "graphs": {"forecast": {
        "native": [
            ("x", "历史序列", "[2,96,7]", []),
            ("m", "时间标记", "[2,96,4]", []),
            ("norm", "序列标准化", "均值与标准差", ["x"]),
            ("emb", "DataEmbedding", "数值 + 时间 + 位置", ["norm", "m"]),
            ("expand", "predict_linear", "时间 96 → 120", ["emb"]),
            ("block", "TimesBlock 1", "周期卷积与残差", ["expand"]),
            ("ln1", "LayerNorm", "共享归一化层", ["block"]),
            ("block2", "TimesBlock 2", "重新选取周期", ["ln1"]),
            ("ln", "LayerNorm", "复用归一化层", ["block2"]),
            ("head", "projection", "Linear 64 → 7", ["ln"]),
            ("inv", "恢复原尺度", "[2,120,7]", ["head", "norm"]),
            ("out", "取末 24 步", "[2,24,7]", ["inv"]),
        ],
        "assembled": [
            ("x", "历史序列", "[2,96,7]", []),
            ("m", "时间标记", "[2,96,4]", []),
            ("pre", "预处理", "标准化与统计量", ["x"]),
            ("emb", "嵌入与时间扩展", "[2,120,64]", ["pre", "m"]),
            ("first", "编码器 · 第 1 层", "周期卷积 → 归一化", ["emb"]),
            ("second", "编码器 · 第 2 层", "周期卷积 → 归一化", ["first"]),
            ("dec", "解码器 · 透传", "[2,120,64]", ["second"]),
            ("head", "后处理 · 输出投影", "Linear 64 → 7", ["dec"]),
            ("post", "后处理 · 恢复", "反标准化并裁剪", ["head", "pre"]),
            ("out", "预测张量", "[2,24,7]", ["post"]),
        ],
    }},
    "items": {
        "preprocessing": _item(
            "历史窗口标准化", "只用历史 96 步估计统计量，在后处理恢复全部 120 步。逐槽位验收检查逆变换。",
            (["norm"], "TimesNet.py:103–109", [
                "输入 x_enc [2,96,7]",
                "沿时间求均值并 detach",
                "减均值 → 计算总体方差",
                "除以 √(方差 + 1e−5)",
                "输出 [2,96,7]，缓存两组统计量",
            ]),
            (["pre"], "preprocessing.py:12–19", [
                "输入 x_enc [2,96,7]",
                "进入预测分支，按时间求均值",
                "中心化 → 除以带 ε 的标准差",
                "means、stdev 各 [2,1,7]",
                "输出 标准化值和两组统计量",
            ])),
        "embedding_tokenization": _item(
            "三路嵌入与时间扩展", "此槽位同时负责表示学习和时间外推，后者先把历史窗口扩展到 120 步，再进入周期建模。",
            (["emb", "expand"], "TimesNet.py:112–114 · Embed.py:109–126", [
                "输入 [2,96,7] 与 [2,96,4]",
                "数值卷积 + 时间投影 + 位置编码",
                "Dropout → [2,96,64]",
                "换轴后 predict_linear 96 → 120",
                "换回时间轴 → [2,120,64]",
            ]),
            (["emb"], "embedding_tokenization.py:109–144", [
                "输入 标准化序列与时间标记",
                "环形填充卷积与时间特征线性投影",
                "相加并叠加位置编码 → Dropout",
                "换轴 → Linear 96 → 120 → 换回",
                "输出 [2,120,64]",
            ])),
        "encoder": _item(
            "多周期二维卷积", "每层按输入重新选择 3 个频率。两个 TimesBlock 分别计算残差，复用同一个 LayerNorm。",
            (["block", "ln1", "block2", "ln"], "TimesNet.py:9–68,116–117 · Conv_Blocks.py:5–30", [
                "层输入 [2,120,64]",
                "沿时间 rFFT，直流幅值置零",
                "批次与通道平均后选 3 个频率",
                "周期 = floor(120 / 频率索引)",
                "各支补零并折成周期二维网格",
                "双 Inception 卷积，中间 GELU",
                "展平并截取 120 步，按幅值加权",
                "加输入 → LayerNorm [2,120,64]",
            ]),
            (["first", "second"], "encoder.py:27–41,62–99,109–118", [
                "层输入 [2,120,64]",
                "rFFT → 选 3 个频率索引 i",
                "周期取 max(120 // i, 1)",
                "三支分别补齐整周期并折叠",
                "六种卷积核取均值，GELU 后再卷积",
                "还原时间轴并裁至 120 步",
                "逐样本 softmax 加权，加输入残差",
                "层输出 LayerNorm [2,120,64]",
            ]), "周期编码层", 2),
        "decoder": _item(
            "全窗口透传", "编码器已经接收 120 步的表示，透传阶段不生成新时间步。",
            (["ln", "head"], "TimesNet.py:116–119", [
                "输入 最后一次 LayerNorm 输出",
                "无独立解码层，直接交给投影",
                "交接 [2,120,64]",
            ]),
            (["dec"], "decoder.py:7–8", [
                "输入 [2,120,64]",
                "return x · 保留全部时间步",
                "输出 [2,120,64]",
            ])),
        "postprocessing": _item(
            "输出投影、恢复与裁剪", "先还原全部 120 步，再截取末 24 步。原模型在 forward 中完成最后一次裁剪。",
            (["head", "inv", "out"], "TimesNet.py:119–128,201–204", [
                "输入 [2,120,64] 和统计量",
                "逐时点投影 64 → 7",
                "将统计量复制到 120 步",
                "乘标准差、加均值 → [2,120,7]",
                "forward 取末 24 步 → [2,24,7]",
            ]),
            (["head", "post", "out"], "postprocessing.py:28–45", [
                "输入 encoded [2,120,64]",
                "projection → [2,120,7]",
                "校验通道数，按输出长度扩展统计量",
                "乘标准差、加均值",
                "槽位内裁剪 → [2,24,7]",
            ])),
    },
}


# verify_timemixer, lines 438–442. process() is the preprocessing entry.
# post receives both state and the bound pre.denormalize method.
TIMEMIXER = {
    "graphs": {"forecast": {
        "native": [
            ("x", "历史序列", "[2,96,7]", []),
            ("mark", "时间标记", "[2,96,4]", []),
            ("pool", "两次均值池化", "96 → 48 → 24", ["x"]),
            ("marks", "逐级抽取标记", "步长 2", ["mark"]),
            ("norm", "分尺度归一化", "3 组统计量", ["pool"]),
            ("fold", "通道并入批次", "[14,T,1]", ["norm"]),
            ("emb", "无位置嵌入", "数值与时间特征", ["fold", "marks"]),
            ("pdm", "PDM × 2", "季节向下、趋势向上", ["emb"]),
            ("predict", "按尺度预测", "T → 24", ["pdm"]),
            ("proj", "projection_layer", "64 → 1 · 还原通道", ["predict"]),
            ("sum", "三路预测求和", "[2,24,7]", ["proj"]),
            ("denorm", "尺度 0 逆归一化", "[2,24,7]", ["sum", "norm"]),
        ],
        "assembled": [
            ("x", "历史序列与标记", "96 步", []),
            ("pre", "预处理 · process", "多尺度池化与归一化", ["x"]),
            ("state", "保存 state", "序列、标记与批大小", ["pre"]),
            ("emb", "嵌入槽位", "三组 [14,T,64]", ["state"]),
            ("enc", "编码器 · PDM × 2", "跨尺度双向混合", ["emb"]),
            ("dec", "解码器 · 透传", "原样返回列表", ["enc"]),
            ("pred", "后处理 · 分路预测", "时间投影与通道恢复", ["dec", "state"]),
            ("sum", "后处理 · 尺度融合", "三路堆叠后求和", ["pred"]),
            ("denorm", "调用预处理方法", "pre.denormalize", ["sum", "pre"]),
            ("out", "预测张量", "[2,24,7]", ["denorm"]),
        ],
    }},
    "items": {
        "preprocessing": _item(
            "多尺度输入与统计量", "预处理在入口生成三组序列，输出端还会回调它的逆归一化方法。逐槽位验收使用了同一张量自比。",
            (["pool", "marks", "norm", "fold"], "TimeMixer.py:289–343", [
                "输入 [2,96,7] 与 [2,96,4]",
                "两次均值池化，保留原始尺度",
                "序列长度 T 依次为 96、48、24",
                "同步抽取标记，步长为 2",
                "每个尺度独立标准化与仿射",
                "通道并入批次，标记 repeat 7 次",
                "输出三组 [14,T,1] 与 [14,T,4]",
            ]),
            (["pre", "state"], "preprocessing.py:23–95,114–133,175", [
                "输入 任务、历史序列与时间标记",
                "process 生成 96、48、24 步分支",
                "每个尺度调用 Normalize 正向",
                "转为 [14,T,1]，标记重复 7 次",
                "state 保存批大小、values、marks",
                "输出 state，统计量留在归一化层",
            ]), "多尺度输入", extra=(
                _site("B", "尺度 0 回调",
                      (["denorm"], "TimeMixer.py:374–376 · StandardNorm.py:57–68", [
                          "输入 融合预测 [2,24,7]",
                          "取尺度 0 的归一化层",
                          "减偏置，再除以 (权重 + ε²)",
                          "乘历史标准差、加均值",
                          "输出 [2,24,7]",
                      ]),
                      (["denorm"], "preprocessing.py:177–178 · common.py:166–175", [
                          "输入 融合预测 [2,24,7]、索引 0",
                          "后处理回调预处理的 denormalize",
                          "逆仿射 → 乘标准差 → 加均值",
                          "输出 [2,24,7]",
                      ])),
            )),
        "embedding_tokenization": _item(
            "多尺度共享嵌入", "三个尺度共用一套数值和时间嵌入，不叠加位置编码。逐槽位检查只用首个尺度自比。",
            (["emb"], "TimeMixer.py:355–365 · Embed.py:146–162", [
                "输入三组 [14,T,1] 与 [14,T,4]",
                "T = 96、48、24，逐尺度处理",
                "数值走环形填充卷积 1 → 64",
                "时间特征线性投影 4 → 64",
                "两项相加 → Dropout",
                "输出三组 [14,T,64]",
            ]),
            (["emb"], "embedding_tokenization.py:94–139", [
                "输入 state.values 和 state.marks",
                "按尺度索引配对数值与时间标记",
                "共享 DataEmbeddingWoPos",
                "卷积和时间投影相加 → Dropout",
                "输出三个 [14,T,64] 张量的列表",
            ])),
        "encoder": _item(
            "跨尺度季节与趋势混合", "两层均在三个尺度间传递信息。季节由细到粗，趋势由粗到细，每个尺度都保留输入残差。",
            (["pdm"], "TimeMixer.py:55–70,97–115,155–184,367–369", [
                "层输入 三组 [14,T,64]",
                "各尺度 25 步移动均值分解",
                "季节按 96 → 48 → 24 混合",
                "趋势按 24 → 48 → 96 混合",
                "每级用两层线性变换和 GELU",
                "同尺度相加 → 通道 64 → 128 → 64",
                "加原输入，截回各自长度",
                "层输出 三组 [14,T,64]",
            ]),
            (["enc"], "encoder.py:39–77 · common.py:45–117", [
                "层输入 T = 96、48、24 的列表",
                "移动平均分解，换轴至 [14,64,T]",
                "季节逐级下采样并累加",
                "趋势反向上采样，累加后恢复顺序",
                "同尺度合并 → 两层线性变换",
                "中间 GELU，末端加原输入并裁剪",
                "层输出 三组 [14,T,64]",
            ]), "混合层", 2),
        "decoder": _item(
            "多尺度列表透传", "原源码注释将未来多预测器称为解码器，拆解版把这部分计算放在后处理。透传验收只检查尺度 0。",
            (["pdm", "predict"], "TimeMixer.py:367–374", [
                "输入 PDM 输出列表",
                "直接进入 future_multi_mixing",
                "两者之间没有独立变换",
                "交接 三组 [14,T,64]",
            ]),
            (["dec"], "decoder.py:11–12", [
                "输入 三组 [14,T,64]",
                "return x · 不改动列表",
                "输出 同一列表 → 后处理",
            ])),
        "postprocessing": _item(
            "多尺度预测与融合", "每个尺度独立预测 24 步，融合后复用尺度 0 的统计量。单独替换时必须保留预处理状态和回调。",
            (["predict", "proj", "sum", "denorm"], "TimeMixer.py:371–387", [
                "输入 三组 [14,T,64] 及批大小",
                "分尺度把时间轴 T 投影到 24",
                "共享 Linear 64 → 1",
                "还原通道并换轴 → [2,24,7]",
                "堆叠后沿尺度轴求和",
                "用尺度 0 恢复原值 → [2,24,7]",
            ]),
            (["pred", "sum", "denorm", "out"], "postprocessing.py:71–96,128–132", [
                "输入 state、三组编码与回调",
                "从 state 读取 batch_size = 2",
                "分尺度预测 24 步，投影到 1 维",
                "恢复 [2,7,24]，换轴至 [2,24,7]",
                "三路相加 → denormalize(预测,0)",
                "输出 [2,24,7]",
            ])),
    },
}


RECIPES = {
    "dlinear": DLINEAR,
    "itransformer": ITRANSFORMER,
    "patchtst": PATCHTST,
    "timemixer": TIMEMIXER,
    "timesnet": TIMESNET,
}
