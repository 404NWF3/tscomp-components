# 来源与版本

`tier2/` 来自 TSCOMP 的 `tier2_components` 交付包。各模型的 `code/` 收录 `02_models_components` 下的子组件和整模装配代码，换行统一为 LF。清单中的机制与论文归属来自 `03_mechanism_dedup_pool` 的审计汇总和各模型展开记录，验证数据来自各模型的最终记录及 `04_verification_and_report` 的整体验收汇总。机制与文件的[对应表](tools/tier_links.py)、中文说明、图示及标注由本项目整理。论文图与原版预测图沿用相同来源模型的材料。

`components/` 中的 Python 文件来自 TSCOMP 的 component_equivalence 两批实验，统一为 LF 换行。粗拆为 02_decomposed_components_10 的模型子目录下的 code，历史拆解为 03_autoformer_leaf_composability 的 original_13_components。这些是项目内生成、改写和拆分的实验实现，保留拆解时的差异。仓库未打包上游完整代码库、论文 PDF、权重或数据集。

预测参照包括 [Time-Series-Library](https://github.com/thuml/Time-Series-Library) 中的模型与层，以及实验项目的 DLinearBackbone 和 PatchTSTBackbone。相关上游声明见 [THUML 2021](notices/THUML-2021.txt)、[THUML 2022](notices/THUML-2022.txt)、[FEDformer](notices/FEDformer.txt) 和 [Apache 2.0](notices/Apache-2.0.txt)。各声明适用范围以对应的上游项目为准。下表链接原论文和作者项目，仅用于追溯设计来源。具体拆解参照以实验版本为准。

`papers/` 仅收录用于逐项解释模型结构的论文图示，原图归各自作者及权利人所有。九张图截自下表所列论文，见 [页码、图号、裁剪坐标与文件摘要](tools/crops.py)。Crossformer 采用[作者发布的图 3](https://github.com/Thinklab-SJTU/Crossformer/blob/c10c8eadb153d1dd9798250967747ca3ebb81383/pic/HED.PNG)。网页叠加的定位框、中文说明与组件编号由本项目提供。

| 模型 | 论文 | 作者项目 |
|---|---|---|
| Autoformer | [Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting](https://arxiv.org/pdf/2106.13008) | [代码](https://github.com/thuml/Autoformer) |
| Crossformer | [Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting](https://openreview.net/pdf?id=vSVLM2j9eie) | [代码](https://github.com/Thinklab-SJTU/Crossformer) |
| DLinear | [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/pdf/2205.13504) | [代码](https://github.com/cure-lab/LTSF-Linear) |
| FEDformer | [FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting](https://arxiv.org/pdf/2201.12740) | [代码](https://github.com/MAZiqing/FEDformer) |
| Informer | [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/pdf/2012.07436) | [代码](https://github.com/zhouhaoyi/Informer2020) |
| iTransformer | [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/pdf/2310.06625) | [代码](https://github.com/thuml/iTransformer) |
| Non-stationary Transformer | [Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting](https://arxiv.org/pdf/2205.14415) | [代码](https://github.com/thuml/Nonstationary_Transformers) |
| PatchTST | [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/pdf/2211.14730) | [代码](https://github.com/yuqinie98/PatchTST) |
| TimeMixer | [TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting](https://arxiv.org/pdf/2405.14616) | [代码](https://github.com/kwuking/TimeMixer) |
| TimesNet | [TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://arxiv.org/pdf/2210.02186) | [代码](https://github.com/thuml/TimesNet) |
