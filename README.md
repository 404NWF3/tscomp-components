# TSCOMP · 时序模型组件池

[打开组件池](https://404nwf3.github.io/tscomp-components/)　·　[十模型粗拆](components/coarse/)　·　[Autoformer 历史拆解](components/af13/autoformer/code/)　·　[来源说明](NOTICE.md)

这里收录两批实验的 63 个组件定义，供核对时序预测模型的拆解边界。粗拆为十个模型各五个槽位，其中六个在当前预测任务下透传。历史批次为 Autoformer 的 13 个组件。两批独立生成，没有记录可确认的跨批次拆解沿革。

每个模型的 `code/` 保留实际拆解文件。多个类可能共用一个文件，装配器和辅助类不另算组件。原始验证失败的版本也保留，便于复核。组件来自实验产物，部分依赖外部的 PyTorch、TSLib layers 或项目环境，网页只做静态展示。

## 浏览入口

- [组件表](https://404nwf3.github.io/tscomp-components/#pool)可按模型、批次、职责、板块和结果筛选。当前 50 项粗拆有 41 项 L1 通过，排除透传后为 35/44。L2 通过 5/10。
- [结构图](https://404nwf3.github.io/tscomp-components/#pool?view=tree&selected=af13%2F5)展示 63 个定义的 68 处板块引用。虚线卡片表示历史批次的功能对照。
- [Autoformer #5](https://404nwf3.github.io/tscomp-components/#item/af13/5?site=B&mode=assembled)在编码和解码两处都可切换整图与局部图。TestF 展示修补版本，未修补文件与独立检查保留在详情中。
- [Autoformer #12](https://404nwf3.github.io/tscomp-components/#item/af13/12?mode=assembled)可对照插补与异常检测。该历史批次未记录这两条任务的完整回装。

## 读图与证据

来源图为依据论文及作者项目重新绘制的概念图，链接指向原文。原版图以实验包的源码和预测配置为准。nn_viz 的静态解析结果可从「查看源码解析图」打开。默认图按照源码和验证脚本逐处校对，补全动态层、轴变换、旁路与状态流向。聚焦步骤见 tools/recipes_*.py，布局由 Graphviz 计算，使用 nn_viz 图元导出 SVG。所有形状和接线均需与独立列出的实测报告区分。历史 #6、#8、#9、#10 对应 TestF 中的叶子范围，未被那条路径直接调用。

## 构建与发布

只读浏览不需要实验环境。用 Python 3.12 从当前仓库构建，直接打开 dist/index.html 或用静态服务器查看。

```bash
python3 tools/build.py --check
python3 tools/build.py --out dist
python3 -m http.server 8000 --directory dist
```

浏览器回归使用 Node 22 与 Chromium。设置 BASE_URL 可对公开站点执行同一套检查。设置 CHROME_PATH 可使用已安装的 Chrome。

```bash
npm ci
npx playwright install chromium
npm test
```

GitHub Actions 在推送或提交 PR 后校验清单、图文件摘要、节点引用和浏览器交互。只有通过检查的 main 最新提交会将 dist 发布到 Pages。回滚时还原相应提交，再按同样流程发布。

## 更新图与实验快照

本地出图需要包含 nn_viz、articles、component_equivalence 和 06_component_pool 验收样本的 TSCOMP 工作目录，以及 npm ci 安装的布局依赖。按本机路径调整 --source。导出器只读取模型代码文本。更新前核对来源、调用位置和报告范围，更新后检查 Git 差异。工具或配方变化时重新导出所有受影响目录。

```bash
python3 tools/export.py --source /path/to/TSCOMP --batch coarse --model patchtst
python3 tools/export.py --source /path/to/TSCOMP
python3 tools/build.py --check
```

网页从清单生成，证据与源文件按摘要关联。当前校验基准固定为这两批实验，新增批次时须同时更新验收基准、图配方、校验规则和回归数量。未收录原始报告、私人路径或训练数据。
