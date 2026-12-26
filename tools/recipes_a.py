"""Reviewed forecast paths for the five encoder–decoder model families.

All dimensions below refer to the archived prediction configuration (B is the
batch axis). These are static operation descriptions, including the intended
continuation after a failing operation, not records of successful execution.
"""

def _site(label, native, assembled, *, key="A", layers=1):
    return dict(id=key, label=label, layers=layers, task="forecast",
                native=native, assembled=assembled)


def _item(role, note, *sites):
    return dict(role=role, note=note, sites=list(sites))


def _model(native, assembled, pre, emb, enc, dec, post):
    return {
        "graphs": {"forecast": {"native": native, "assembled": assembled}},
        "items": {
            "preprocessing": pre, "embedding_tokenization": emb,
            "encoder": enc, "decoder": dec, "postprocessing": post,
        },
    }


def _embedding(model, calls, source, positions, *, decoder_input, encoder_input="x_enc",
               no_pos=False, separate=False):
    """The two uses have independent values, lengths and parameter sets."""
    sites = []
    for i, (key, node, label, x, length) in enumerate((
        ("A", "ee", "编码端", encoder_input, 96),
        ("B", "de", "解码端", decoder_input, 72),
    )):
        mark = "x_mark_enc" if not i else "x_mark_dec"
        value = f"{x} [B,{length},7]"
        time = f"{mark} [B,{length},4]"
        steps = ["循环填充 · Conv1d 7→64", "叠加时间投影 4→64",
                 "不加位置编码" if no_pos else "叠加正弦与余弦位置编码",
                 "Dropout", f"{label}输入 [B,{length},64]"]
        sites.append(_site(
            label,
            ([node], f"{model}.py:{calls[i]}", [value, time, *steps]),
            ([node], f"{source}:{positions[i]}",
             [value, time, ("单独调用 " if separate else "双路调用 · ") +
              ("enc_embedding" if not i else "dec_embedding"), *steps]),
            key=key,
        ))
    note = ("编码端和解码端各调用一次 DataEmbedding，使用独立权重。长期预测直接使用传入的 x_dec。"
            if separate else "一个槽位同时返回两路嵌入，编码端和解码端的时间长度与权重各自独立。")
    if no_pos:
        note += "两路都不叠加位置编码。"
    return _item("双路嵌入", note, *sites)


# Autoformer and FEDformer share the residual/decomposition skeleton, but
# differ in initialization, embedding and the operator inside each layer.
def _decomp_graph(*, fourier, assembled):
    nodes = [
        ("x", "历史序列", "x_enc [B,96,7]", []),
        ("marks", "两路时间标记", "x_mark_enc / dec", []),
    ]
    if not fourier:
        nodes.append(("xd", "解码输入形状", "x_dec [B,72,7]", []))
    sync = ["sync"] if fourier and assembled else []
    if sync:
        nodes.append(("sync", "验证器同步索引", "随机频率 · 32 个", []))
    nodes += [
        ("avg", "移动平均分解", "窗口 25", ["x"]),
        ("trend", "趋势初始化", "末 48 步 + 均值", ["avg", "x"]),
        ("season", "季节初始化", "末 48 步 + 零" if assembled or not fourier else "F.pad 补 24 步",
         ["avg"] if fourier else ["avg", "xd"]),
        ("ee", "编码嵌入" if not assembled else "嵌入槽 · 编码端", "[B,96,64]", ["x", "marks"]),
        ("de", "解码嵌入" if not assembled else "嵌入槽 · 解码端", "[B,72,64]", ["season", "marks"]),
        ("enc", "编码层 × 2" if not assembled else "编码槽 · 2 层",
         "FourierBlock" if fourier else "自相关与时延聚合", ["ee", *sync]),
        ("eres", "两次残差与分解", "前馈读取未定义 y" if assembled and not fourier else "卷积前馈 · GELU",
         ["ee", "enc"]),
        ("memory", "季节归一化", "[B,96,64]", ["eres"]),
        ("dec", "解码层 × 1" if not assembled else "解码槽 · 1 层",
         "频域自交互与交叉" if fourier else "自相关与交叉相关", ["de", "memory", *sync]),
        ("dres", "三次残差与分解", "前馈读取未定义 y" if assembled and not fourier else "两路交互与前馈",
         ["de", "dec"]),
        ("proj", "季节归一化与投影", "Linear 64→7", ["dres"]),
        ("acc", "累计趋势", "初值 + 趋势残差", ["trend", "dres"]),
        ("sum", "后处理 · 相加" if assembled else "两支相加", "[B,72,7]", ["proj", "acc"]),
    ]
    if assembled and not fourier:
        nodes.append(("length", "装配器注入", "pred_len = 24", []))
    nodes.append(("out", "后处理 · 裁剪" if assembled else "forward 裁剪", "[B,24,7]",
                  ["sum", "length"] if assembled and not fourier else ["sum"]))
    return nodes


def _initialization(fourier):
    ids = ["avg", "trend", "season"]
    start = ["x_enc [B,96,7]"]
    decomp = ["端点复制 · 25 步移动平均", "趋势为均值序列，季节为残差"]
    trend = "趋势末 48 步拼接 24 步全局均值"
    out = "季节与趋势各 [B,72,7]"
    if fourier:
        return _item("分解与双路初始化",
                     "原版用 F.pad 补未来季节项，拆解版显式拼接零张量。验证器只将季节初值与自身比较。",
                     _site("解码初始化",
                           (ids, "FEDformer.py:121–125",
                            [*start, "沿时间取均值并复制 24 次", *decomp, trend,
                             "季节末 48 步经 F.pad 补零", out]),
                           (ids, "components/preprocessing.py:21–58",
                            [*start, "检查输入秩和历史长度", *decomp, trend,
                             "季节末 48 步拼接同类型零张量", out])))
    return _item("分解与双路初始化",
                 "季节初值送入解码嵌入，趋势初值直接送入解码器。验证器仅将季节初值与自身比较。",
                 _site("解码初始化",
                       (ids, "Autoformer.py:90–99",
                        [*start, "由 x_dec 取得批量和通道数", "创建 24 步均值与零占位",
                         *decomp, trend, "季节末 48 步拼接零占位", out]),
                       (ids, "preprocessing.py:16–33",
                        [*start, "x_dec 可省，默认用输入通道数", "按输入类型创建零占位",
                         *decomp, trend, "季节末 48 步拼接零占位", "字典另含 mean 与 zeros", out])))


def _seasonal_encoder(fourier):
    ids = ["enc", "eres", "memory"]
    start = ["编码嵌入 [B,96,64]", "每层将输入投影成 4 头 Q/K/V"]
    residual = ["Dropout 后残差相加", "第一次分解，取季节项 x"]
    tail = ["再做残差相加与第二次分解", "两层之后做季节归一化",
            "记忆 [B,96,64] 与注意力列表"]
    if fourier:
        op = ["FourierBlock 仅取 Q", "rFFT 后取 32 个频率",
              "复权重变换与 irFFT", "合并各头并做输出投影"]
        label = "频域编码"
        note = "两层共享 FourierBlock。验证器从原模型同步了随机频率索引，核对数值时须保留这一条件。"
        source = "components/encoder.py:13–71"
        assembled = [*start, "共用原版的频域与编码层实现", *op, *residual,
                     "y = x，转置后做卷积前馈", "转回时间在前的布局", *tail]
    else:
        op = ["Q 与 K 做 FFT 相关", "按时延权重聚合 V 并投影"]
        label = "自相关编码"
        note = "拆解版 encoder.py 第 117 行在赋值前读取 y。后续步骤来自静态代码，原版将 y 初始化为 x。"
        source = "encoder.py:113–136"
        assembled = [*start, *op, *residual, "第 117 行读取未赋值的 y",
                     "以下为未执行的静态路径", "残差与第二次分解，季节归一化", "预期 [B,96,64]，未生成"]
    native = [*start, *op, *residual, "y = x，转置时间轴与通道轴",
              "卷积 64→128，GELU，Dropout", "卷积 128→64，转回，Dropout", *tail]
    return _item(label, note, _site("编码器", (ids, "layers/Autoformer_EncDec.py:95–106,120–137", native),
                                   (ids, source, assembled), layers=2))


def _seasonal_decoder(fourier):
    ids = ["dec", "dres", "proj", "acc"]
    start = ["解码嵌入 [B,72,64]", "编码记忆 [B,96,64]", "趋势初值 [B,72,7]"]
    op = (["自交互以解码 Q 做 FourierBlock",
           "残差相加与第一次分解", "交叉 Q 来自解码，K/V 来自记忆",
           "频域相关用 Q、K，聚合 K"]
          if fourier else
          ["解码端生成 Q/K/V 做自相关", "残差相加与第一次分解",
           "交叉 Q 来自解码，K/V 来自记忆", "K/V 截至 72 步，做时延聚合"])
    middle = ["残差相加与第二次分解"]
    tail = ["y = x，卷积前馈与 Dropout", "残差相加与第三次分解",
            "三项趋势之和卷积投影后加初值", "季节归一化与线性投影",
            "季节和趋势各 [B,72,7]"]
    if fourier:
        role = "频域解码与趋势累加"
        note = "当前配置使用 FourierCrossAttention。交叉计算用 K 的频谱聚合，验证器同步了查询与键的频率索引。"
        source = "components/decoder.py:19–120"
        assembled = [*start, "调用原版频域层与解码层", *op, *middle, *tail]
    else:
        role = "自相关解码与趋势累加"
        note = "decoder.py 第 48 行在赋值前读取 y。第 78 行另有趋势通道对齐，当前配置两侧均为 7 个通道。"
        source = "decoder.py:41–84"
        assembled = [*start, *op, *middle, "第 48 行读取未赋值的 y",
                     "以下为未执行的静态路径", "残差相加与第三次分解", "趋势投影并按通道对齐后累加", "季节归一化与投影", "预期两支 [B,72,7]，未生成"]
    return _item(role, note, _site("解码器",
                                  (ids, "layers/Autoformer_EncDec.py:161–203",
                                   [*start, *op, *middle, *tail]),
                                  (ids, source, assembled)))


def _seasonal_post(fourier):
    start = "季节和趋势各 [B,72,7]"
    crop = "截取最后 24 个时间步"
    out = "预测 [B,24,7]"
    native = (["sum", "out"], "FEDformer.py:133–134,168" if fourier else "Autoformer.py:108–109,146",
              [start, "forecast 内趋势与季节相加", "将完整序列返回 forward", crop, out])
    if fourier:
        note = "预测分支只做双路相加和时间裁剪。两路缺一时，拆解版本会先抛出异常。"
        assembled = (["sum", "out"], "components/postprocessing.py:35–37",
                     [start, "检查两支都已提供", "趋势与季节相加", crop, out])
    else:
        note = "model.py 第 74 行注入 pred_len，单独验收时没有这次赋值。未修复的编码与解码层也会阻断整模运行。"
        assembled = (["sum", "out", "length"], "postprocessing.py:21–22",
                     [start, "从元组取出两支", "季节与趋势相加",
                      "读取装配器注入的 pred_len", crop, "预期预测 [B,24,7]"])
    return _item("双支重构与裁剪", note, _site("预测输出", native, assembled))


def _seasonal(fourier):
    emb = (_embedding("FEDformer", (127, 128), "components/embedding_tokenization.py",
                      ("38", "43–46"), decoder_input="seasonal_init")
           if fourier else
           _embedding("Autoformer", (101, 104), "embedding_tokenization.py",
                      ("137", "140"), decoder_input="seasonal_init", no_pos=True))
    return _model(_decomp_graph(fourier=fourier, assembled=False),
                  _decomp_graph(fourier=fourier, assembled=True),
                  _initialization(fourier), emb, _seasonal_encoder(fourier),
                  _seasonal_decoder(fourier), _seasonal_post(fourier))


def _informer_graph(assembled):
    graph = [
        ("x", "历史与时间标记", "x_enc [B,96,7]", []),
        ("xd", "解码与时间标记", "x_dec [B,72,7]", []),
    ]
    if assembled:
        graph.append(("pass", "长期预测透传", "x_enc, None, None", ["x"]))
    return graph + [
        ("ee", "编码端嵌入" if assembled else "enc_embedding", "[B,96,64]", ["pass" if assembled else "x"]),
        ("de", "解码端嵌入" if assembled else "dec_embedding", "[B,72,64]", ["xd"]),
        ("att1", "编码层 1", "ProbAttention", ["ee"]),
        ("distil", "卷积蒸馏", "96 → 98 → 49", ["att1"]),
        ("att2", "编码层 2", "稀疏注意力与前馈", ["distil"]),
        ("memory", "编码归一化", "[B,49,64]", ["att2"]),
        ("causal", "因果自注意力", "ProbAttention", ["de"]),
        ("cross", "交叉注意力", "Q 72 步 · K/V 49", ["causal", "memory"]),
        ("proj", "前馈与输出投影", "[B,72,7]", ["cross"]),
        ("out", "后处理 · 裁剪" if assembled else "forward 裁剪", "[B,24,7]", ["proj"]),
    ]


def _informer():
    pre = _item("长期预测透传",
                "长期预测直接把历史序列交给编码嵌入。只有短期预测分支计算均值和标准差。",
                _site("长期预测",
                      (["x", "ee"], "Informer.py:77–78",
                       ["x_enc [B,96,7]", "原版无独立预处理调用", "直接进入 enc_embedding", "x_enc [B,96,7]"]),
                      (["pass"], "preprocessing.py:8–10",
                       ["x_enc [B,96,7]", "任务为 long_term_forecast",
                        "跳过短期归一化", "x_enc, None, None"])))
    emb = _embedding("Informer", (78, 79), "embedding_tokenization.py", ("128–133", "128–133"),
                     decoder_input="x_dec", separate=True)
    ids = ["att1", "distil", "att2", "memory"]
    sparse = ["编码嵌入 [B,96,64]", "Q/K/V 同源，随机抽取键", "仅更新高稀疏度查询对应的上下文"]
    distil = ["残差归一化与卷积前馈", "换轴，循环卷积使长度 96→98",
              "批归一化，ELU，最大池化 98→49", "转回后进入第二层稀疏注意力",
              "残差前馈后做最终归一化", "记忆 [B,49,64] 与注意力列表"]
    enc = _item("稀疏编码与蒸馏",
                "两层注意力之间仅蒸馏一次，输出时间长度为 49。验收双方固定随机种子 999。",
                _site("两层编码与层间蒸馏",
                      (ids, "layers/Transformer_EncDec.py:18–24,39–51,61–80",
                       [*sparse, "Softmax 后直接与 V 相乘", *distil]),
                      (ids, "encoder.py:62–68,164–172,185–190,229–249",
                       [*sparse, "Softmax 后另有 Dropout", *distil])))
    ids = ["causal", "cross", "proj"]
    start = ["解码嵌入 [B,72,64]", "编码记忆 [B,49,64]", "解码 Q/K/V 做因果稀疏注意力"]
    tail = ["残差归一化，得到交叉查询 Q", "K/V 取编码记忆，无因果掩码",
            "交叉注意力，残差归一化", "两次卷积与第三次残差归一化",
            "末端 LayerNorm，Linear 64→7", "解码值 [B,72,7]"]
    dec = _item("稀疏解码与输出投影",
                "解码槽复用 encoder.py 里的注意力类，输出投影在槽内完成。验收在评估态运行。",
                _site("解码器",
                      (ids, "layers/Transformer_EncDec.py:98–116,126–135",
                       [*start, "外部 ProbMask 遮住未来键", *tail]),
                      (ids, "decoder.py:39–53,97–116",
                       [*start, "根据查询位置构造因果掩码", *tail])))
    post = _item("长期预测裁剪",
                 "解码器已投影到 7 个变量。长期预测只截取未来段，两个空统计量不参与计算。",
                 _site("预测输出",
                       (["out"], "Informer.py:131–134",
                        ["解码值 [B,72,7]", "long_forecast 返回全长",
                         "forward 取末 24 步", "预测 [B,24,7]"]),
                       (["out"], "postprocessing.py:37–47",
                        ["decoder_output [B,72,7]", "检查解码输出，跳过反归一化",
                         "截取末 pred_len 步", "预测 [B,24,7]"])))
    return _model(_informer_graph(False), _informer_graph(True), pre, emb, enc, dec, post)


# Non-stationary Transformer. L2 calls at 559–560 and 570–574. The preprocessor
# exposes both the factors used by attention and the statistics needed at exit.
def _ns_graph(assembled):
    return [
        ("x", "原始历史", "x_enc [B,96,7]", []),
        ("xd", "解码输入", "x_dec [B,72,7]", []),
        ("marks", "两路时间标记", "x_mark_enc / dec", []),
        ("raw", "保留副本", "clone · detach", ["x"]),
        ("stats", "按变量取统计量", "μ, σ [B,1,7]", ["x"]),
        ("norm", "预处理 · 标准化" if assembled else "序列标准化", "(x − μ) / σ", ["x", "stats"]),
        ("factors", "双投影器", "τ [B,1] · δ [B,96]", ["raw", "stats"]),
        ("init", "构造解码序列", "历史 48 + 零 24", ["norm", "xd"]),
        ("ee", "嵌入槽 · 编码端" if assembled else "enc_embedding", "[B,96,64]", ["norm", "marks"]),
        ("de", "嵌入槽 · 解码端" if assembled else "dec_embedding", "[B,72,64]", ["init", "marks"]),
        ("enc", "编码槽 · 2 层" if assembled else "编码层 × 2", "DSAttention · τ, δ", ["ee", "factors"]),
        ("self", "因果自注意力", "仅用 τ", ["de", "factors"]),
        ("cross", "交叉注意力", "τ 与 δ", ["self", "enc", "factors"]),
        ("proj", "前馈与输出投影", "[B,72,7]", ["cross"]),
        *([("result", "解码槽返回字典", "dec_out [B,72,7]", ["proj"])] if assembled else []),
        ("restore", "后处理 · 还原" if assembled else "还原原始尺度", "y × σ + μ", ["result" if assembled else "proj", "stats"]),
        ("out", "后处理 · 裁剪" if assembled else "forward 裁剪",
         "缺少 pred_len" if assembled else "[B,24,7]", ["restore"]),
    ]


def _nonstationary():
    ids = ["raw", "stats", "norm", "factors", "init"]
    steps = ["x_enc [B,96,7] 与 x_dec", "保留原始副本并断开梯度",
             "时间轴求 μ、σ，方差加 1e−5", "按变量标准化历史序列",
             "原始值卷积与 σ 拼接，送入 MLP", "τ 取指数前截至最大 80",
             "另一投影器用 μ 估计 δ", "末 48 步与未来 24 步零值拼接"]
    pre = _item("标准化与因子估计",
                "原始副本用于预测 τ、δ，标准化序列进入两路嵌入，均值和标准差跨过编码与解码直接送后处理。",
                _site("预测输入",
                      (ids, "Nonstationary_Transformer.py:29–39,114–130",
                       [*steps, "两路序列、μ、σ、τ 和 δ"]),
                      (ids, "components/preprocessing.py:23–29,54–55,71–104",
                       [*steps, "字典返回两路序列和原始副本", "另含 μ、σ、τ [B,1]、δ [B,96]"])))
    emb = _embedding("Nonstationary_Transformer", (132, 135), "components/embedding_tokenization.py",
                     ("24", "30"), decoder_input="x_dec_new", encoder_input="标准化 x_enc")
    enc_steps = ["编码嵌入 [B,96,64] 与 τ、δ", "每层输入生成 4 头 Q/K/V",
                 "打分 (τ QKᵀ + δ) / √16", "Softmax、Dropout 后聚合 V",
                 "输出投影，残差相加与归一化", "转置，两次卷积，再转回",
                 "残差相加与归一化", "两层末端再做 LayerNorm"]
    enc = _item("去平稳注意力编码",
                "两个编码层都接收同一组 τ、δ。拆解槽直接调用原模型的 DSAttention 和 Encoder。",
                _site("编码器",
                      (["enc"], "Nonstationary_Transformer.py:133",
                       [*enc_steps, "记忆 [B,96,64] 与注意力列表"]),
                      (["enc"], "components/encoder.py:35–45",
                       [*enc_steps, "字典存 enc_out [B,96,64] 和 attns"]), layers=2))
    ids = ["self", "cross", "proj"]
    dec_steps = ["解码嵌入 [B,72,64] 与 τ、δ", "编码记忆 [B,96,64]",
                 "解码自注意力仅用 τ，遮住未来", "残差归一化，生成交叉查询 Q",
                 "K/V 来自编码记忆，使用 τ 和 δ", "残差归一化，卷积前馈",
                 "残差归一化与最终 LayerNorm", "线性投影 64→7"]
    dec = _item("去平稳注意力解码",
                "自注意力将 δ 设为 None，交叉注意力再使用长度 96 的 δ。因果掩码来自外部 utils.masking。",
                _site("解码器",
                      (ids, "layers/Transformer_EncDec.py:98–116,126–135",
                       [*dec_steps, "解码值 [B,72,7]"]),
                      ([*ids, "result"], "components/decoder.py:51–65",
                       [*dec_steps, "字典存 dec_out [B,72,7]"])))
    ids = ["restore", "out"]
    start = ["解码值 [B,72,7]", "μ 与 σ 各 [B,1,7]", "沿时间广播，计算 y × σ + μ"]
    post = _item("反归一化与裁剪",
                 "拆解类提供 set_forecast_length，验证器实例化后没有调用它。反归一化之后读取 pred_len 时失败。",
                 _site("预测输出",
                       (ids, "Nonstationary_Transformer.py:137–138,220",
                        [*start, "forward 截取最后 24 步", "预测 [B,24,7]"]),
                       (ids, "components/postprocessing.py:23–28,48–49",
                        [*start, "裁剪需要 self.pred_len", "预期 [B,24,7]，属性缺失"])))
    return _model(_ns_graph(False), _ns_graph(True), pre, emb, enc, dec, post)


# Crossformer. The first encoder state is the embedding itself. Each decoder
# layer consumes exactly one of the three saved scales, in list order.
def _cross_graph(assembled):
    return [
        ("x", "历史序列", "x_enc [B,96,7]", []),
        ("axis", "预处理 · 换轴" if assembled else "交换时间与变量", "[B,7,96]", ["x"]),
        ("pad", "预处理 · 右补齐" if assembled else "Patch 内右补齐", "补 0 步", ["axis"]),
        ("patch", "切片与投影", "8 段 · 12→64", ["pad"]),
        ("e0", "位置叠加与归一化", "E0 [B,7,8,64]", ["patch"]),
        ("e1", "双阶段注意力", "E1 [B,7,8,64]", ["e0"]),
        ("merge", "两段合并", "8 段 → 4 段", ["e1"]),
        ("e2", "双阶段注意力", "E2 [B,7,4,64]", ["merge"]),
        ("query", "扩展位置向量" if assembled else "复制解码位置",
         "按 E0 的批量扩展" if assembled else "[B,7,2,64]", ["e0"] if assembled else []),
        ("d0", "解码层 1", "交叉读取 E0", ["query", "e0"]),
        ("d1", "解码层 2", "交叉读取 E1", ["d0", "e1"]),
        ("d2", "解码层 3", "交叉读取 E2", ["d1", "e2"]),
        ("sum", "逐层预测相加", "[B,7,24]" if assembled else "[B,14,12]", ["d0", "d1", "d2"]),
        ("layout", "交换时间与变量" if assembled else "预测片段重排", "[B,24,7]", ["sum"]),
        ("out", "后处理 · 裁剪" if assembled else "forward 裁剪", "[B,24,7]", ["layout"]),
    ]


def _crossformer():
    f = "crossformer_slots.py:"
    pre = _item("换轴与右端补齐",
                "原模型在调用 PatchEmbedding 前换轴，在内部补齐。验证器却用换轴前的输入核对，需复查比较边界。",
                _site("输入布局",
                      (["axis", "pad"], "Crossformer.py:84",
                       ["历史 [B,96,7]", "permute(0,2,1) 后调用嵌入",
                        "PatchEmbedding 内复制右端值", "96 可整除 12，实际补 0 步", "切片前 [B,7,96]"]),
                      (["axis", "pad"], f + "14–22",
                       ["历史 [B,96,7]", "预处理内做 permute(0,2,1)",
                        "右侧补至 12 的倍数", "实际未增加时间步", "预处理返回 [B,7,96]"])))
    head = ["已换轴的序列 [B,7,96]", "按 12 步切成 8 个无重叠片段",
            "合并批量和变量 [B×7,8,12]", "每段投影至 64 维"]
    tail = ["还原批量与变量轴", "叠加可学习的位置向量", "LayerNorm 得到 E0 [B,7,8,64]"]
    emb = _item("分段嵌入与双位置编码",
                "切片后先加固定位置，再叠加按变量学习的位置。拆解版接收已补齐序列。",
                _site("分段输入",
                      (["patch", "e0"], "Crossformer.py:84–87",
                       [*head, "加正弦余弦位置，Dropout 为 0", *tail]),
                      (["patch", "e0"], f + "50–60",
                       [*head, "加缓存的正弦余弦位置", *tail])))
    ids = ["e0", "e1", "merge", "e2"]
    start = ["E0 [B,7,8,64] 先存入列表", "每个变量沿片段轴做自注意力",
             "残差归一化与 MLP"]
    end = ["路由向量聚合再分发变量信息", "残差归一化与 MLP，存下 E1",
           "第二层先合并相邻段再做双阶段注意力",
           "保存 E2，三项长度为 8、8、4"]
    enc = _item("跨时间与变量的多尺度编码",
                "原版按批次、片段排列，拆解版第 122 行先交换片段与批量变量合并轴。维度相同仍需核对元素顺序。",
                _site("两级编码",
                      (ids, "layers/Crossformer_EncDec.py:49–73",
                       [*start, "重排 (B·D,S,H) → (B·S,D,H)", *end,
                        "返回 [E0, E1, E2] 和 None"]),
                      (ids, f + "109–132,142–152,196–201",
                       [*start, "transpose(0,1) → [S,B·D,H]",
                        "再 reshape 为 [B·S,D,H]", *end, "返回列表 [E0, E1, E2]"])))
    ids = ["query", "d0", "d1", "d2", "sum", "layout"]
    steps = ["双阶段自注意力产生查询", "各层分别取 E0、E1、E2 作 K/V",
             "交叉注意力，残差归一化", "MLP 与第二次残差归一化", "逐层将 64 维投影到 12 步"]
    dec = _item("多尺度解码与逐层预测",
                "三个解码层对应编码列表的三项。原版从模型外层传入查询，拆解槽内扩展可学习位置向量。",
                _site("解码器",
                      (ids, "layers/Crossformer_EncDec.py:90–106,115–131",
                       ["位置查询 [B,7,2,64] 与编码列表", *steps,
                        "逐层相加 [B,14,12]", "重排得到预测 [B,24,7]"]),
                      (ids, f + "220–234,258–272",
                       ["编码列表 [E0, E1, E2]", "检查列表长度，扩展解码位置", *steps,
                        "拼接两段，逐层相加 [B,7,24]", "换轴得到预测 [B,24,7]"]), layers=3))
    post = _item("预测长度裁剪",
                 "24 步恰好是两个完整片段，裁剪前后同形。预测分支不调用其他任务的 FlattenHead。",
                 _site("预测输出",
                       (["out"], "Crossformer.py:132–135",
                        ["解码结果 [B,24,7]", "forecast 返回完整片段",
                         "forward 截取末 24 步", "预测 [B,24,7]"]),
                       (["out"], f + "303–304,319–323",
                        ["解码结果 [B,24,7]", "forward 选择 forecast 分支",
                         "截取末 pred_len 步", "预测 [B,24,7]"])))
    return _model(_cross_graph(False), _cross_graph(True), pre, emb, enc, dec, post)


RECIPES = {
    "autoformer": _seasonal(False),
    "informer": _informer(),
    "fedformer": _seasonal(True),
    "nonstationary_transformer": _nonstationary(),
    "crossformer": _crossformer(),
}
