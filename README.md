# TSCOMP · 时序模型组件池

[打开组件池](https://404nwf3.github.io/tscomp-components/)　·　[十模型粗拆](components/coarse/)　·　[Autoformer 历史拆解](components/af13/autoformer/code/)　·　[来源说明](NOTICE.md)

这里收录两批实验的 63 个组件定义，供核对时序预测模型的拆解边界。粗拆为十个模型各五个槽位，其中六个在当前预测任务下透传。历史批次为 Autoformer 的 13 个组件。两批独立生成，没有记录可确认的跨批次拆解沿革。

每个模型的 `code/` 保留实际拆解文件。多个类可能共用一个文件，装配器和辅助类不另算组件。原始验证失败的版本也保留，便于复核。组件来自实验产物，部分依赖外部的 PyTorch、TSLib layers 或项目环境，网页只做静态展示。
