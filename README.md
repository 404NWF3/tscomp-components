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

### 两层结构与拆解轮次

[结构图](https://404nwf3.github.io/tscomp-components/#pool?view=tree&model=autoformer)默认展开两层。第 1 层是每个模型的五个粗拆槽位。第 2 层来自拆解实现的关键步骤，44 个有计算的槽位共标出 162 处，另有 6 个预测透传槽位。选择步骤即可跳转到对应位置的拆解局部图，链接中的 `site` 和 `step` 保留定位。步骤只用于读图，不增加组件数量。中断处和中断后的静态路径仍保留，运行结果以验证记录为准。

Autoformer 另有一批独立的 13 个细拆定义，虚线框按功能范围嵌套。[检索 #5](https://404nwf3.github.io/tscomp-components/#pool?view=tree&model=autoformer&q=%235)可见编码 #8 → #6 → #5 和解码 #10 → #9 → #5。#8、#10、#6、#9 在独立文件中内联了计算，以上路径描述功能归属。#2 在源码中直接调用 #1。历史 #6、#8、#9、#10 对应 TestF 装配的叶子范围，TestF 未直接调用这些类。两个批次均未记录实际拆解轮次。L1 指槽位校验，L2 指整模回装校验，网络重复层号只用于定位权重。

### 论文原图与两种代码视图

- 组件来源展示[论文截图与作者原图](NOTICE.md)，并简述模型创新。蓝框叠加在原图上，只标出有对应关系的区域。DLinear 论文第 4 页图 2 只画了基础 Linear，双分支详见下方代码视图。
- 原版图以实验包原模型和配置为准，可另行打开 nn_viz 自动解析的源码图。拆解图采用实际槽位或历史 TestF 组装路径。两种视图都按源码与验证脚本校对，补充动态层、轴变换、残差与状态流向。图中波形和网格是示意，张量形状为静态推导。
- `tools/recipes_*.py` 记录计算节点和连线依据，`tools/draw.py` 与 `tools/focus.py` 使用 nn_viz 的论文图元和逐模型布局导出 SVG。网页内联整图和局部图，直接使用已生成的图形。`tools/levels.py` 将关键步骤绑定到拆解局部图。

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

本地出图需要包含 nn_viz、articles、component_equivalence 和 06_component_pool 验收样本的 TSCOMP 工作目录。按本机路径调整 --source。导出器只读取模型代码文本。更新前核对来源、调用位置和报告范围，更新后检查 Git 差异。工具或配方变化时重新导出所有受影响目录。

```bash
python3 tools/export.py --source /path/to/TSCOMP --batch coarse --model patchtst
python3 tools/export.py --source /path/to/TSCOMP
python3 tools/build.py --check
```

九张论文截图可用 `python3 tools/crops.py /path/to/TSCOMP/articles/TSCOMP_sources/pdf` 通过 Poppler 重新渲染。Crossformer 使用作者仓库的原始 PNG，出处和文件摘要见 `tools/insights.py`。更新图像后要复核定位框并重新导出。

网页从清单生成，证据与源文件按摘要关联。当前校验基准固定为这两批实验，新增批次时须同时更新验收基准、图配方、校验规则和回归数量。未收录原始报告、私人路径或训练数据。
