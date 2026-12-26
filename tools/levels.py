"""Reviewed landmarks within the five coarse implementations, in slot order.

A number is a zero-based offset into an assembled site's steps (input is 0).
Letters select a particular call site. These are navigation anchors, never new
registered components or inferred split events.
"""
from validate import SLOTS

EMBED = "A3 数值卷积|A4 时间特征|A5 位置编码|B2 解码端嵌入"
UNITS = {
    "autoformer": [
        "3 移动平均|4 季节残差|5 趋势初始化|6 季节初始化",
        "A3 数值卷积|A4 时间特征|A6 Dropout|B2 解码端嵌入",
        "1 多头投影|2 FFT 自相关|3 时延聚合|5 序列分解|6 前馈中断|8 季节归一化",
        "3 自相关|5 交叉相关|7 序列分解|8 前馈中断|11 趋势累加|12 季节投影",
        "2 双路重构|4 窗口裁剪"],
    "crossformer": [
        "1 换轴|2 末端补齐", "1 分段|3 片段投影|4 正弦位置|6 可学习位置|7 层归一化",
        "1 跨时间注意力|2 残差前馈|5 变量路由|7 片段合并",
        "2 双阶段注意力|4 多尺度交叉注意力|5 残差前馈|6 片段预测|7 逐层求和",
        "2 窗口裁剪"],
    "dlinear": ["2 端点填充|3 移动平均|4 残差分解", "2 输入投影",
                "2 通道换轴|3 季节与趋势线性层", "", "2 双支相加与换轴"],
    "fedformer": [
        "2 移动平均|3 季节残差|4 趋势初始化|5 季节初始化", EMBED,
        "1 多头投影|4 频率选取|5 复权重变换|8 序列分解|9 卷积前馈|12 季节归一化",
        "4 频域自交互|7 频域交叉相关|9 卷积前馈|10 序列分解|11 趋势累加|12 季节投影",
        "2 双支相加|3 窗口裁剪"],
    "informer": ["", EMBED,
        "1 采样键与筛选查询|2 稀疏注意力|4 残差前馈|5 卷积蒸馏|6 最大池化|8 归一化",
        "2 因果自注意力|6 交叉注意力|7 卷积前馈|8 归一化与投影",
        "2 窗口裁剪"],
    "itransformer": [
        "1 时间均值|2 标准化|3 统计量缓存",
        "1 变量换轴|2 时间标记拼接|3 历史窗口投影|4 Dropout",
        "1 变量间注意力|3 残差归一化|4 逐点卷积|6 二次归一化", "",
        "1 时间投影|2 变量裁剪未生效|4 反归一化中断"],
    "nonstationary_transformer": [
        "3 序列平稳化|4 τ 投影器|6 δ 投影器|7 解码输入", EMBED,
        "2 去平稳注意力|4 残差归一化|5 卷积前馈|7 层归一化",
        "2 因果自注意力|4 去平稳交叉注意力|5 卷积前馈|7 线性投影",
        "2 恢复尺度|3 裁剪中断"],
    "patchtst": [
        "1 输入投影|2 统计量缓存|3 RevIN 归一化",
        "1 末端填充|2 滑窗切片|3 Patch 投影|4 位置编码",
        "1 片段自注意力|2 残差归一化|3 前馈网络|5 二次归一化", "",
        "1 还原通道|2 展平预测头|3 Dropout|4 逆仿射|5 恢复尺度中断"],
    "timemixer": [
        "1 多尺度下采样|2 逐尺度归一化|3 通道独立变换|B2 反归一化回调",
        "1 对齐时间标记|2 共享嵌入|3 卷积与时间投影",
        "1 序列分解|2 季节下采样|3 趋势上采样|4 同尺度融合|5 残差相加", "",
        "2 分尺度预测|3 还原通道|4 多尺度求和"],
    "timesnet": [
        "1 时间均值|2 标准化|3 统计量缓存", "1 数值与时间嵌入|2 位置编码|3 时间扩展",
        "1 频率筛选|3 周期折叠|4 多核二维卷积|5 时间轴复原|6 加权残差|7 层归一化", "",
        "1 输出投影|2 统计量扩展|3 恢复尺度|4 窗口裁剪"]
}

def landmarks(d):
    entries = UNITS[d["model"]][SLOTS.index(d["slots"][0])]
    if bool(entries) == (d["kind"] == "noop"):
        raise ValueError("invalid landmark coverage " + d["id"])
    sites = {s["id"]: s["assembled"]["steps"] for s in d["sites"]}
    result = []
    for entry in filter(None, entries.split("|")):
        key, label = entry.split(" ", 1)
        site, step = (key[0], int(key[1:])) if key[0].isalpha() else ("A", int(key))
        if not 0 < step < len(sites[site]):
            raise ValueError("missing local step " + d["id"])
        result.append(dict(label=label, site=site, step=step))
    return result
