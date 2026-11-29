# 统一论文与支撑材料

中文题目：转炉炼钢过程的光谱与工艺时序建模及跨炉次烟气预测

英文题目：Temporal Modeling of Spectral and Process Signals for Cross-Heat Flue-Gas Prediction in Converter Steelmaking

[论文.pdf](论文.pdf) 是可独立阅读、包含全部图表公式的合稿；[论文正文.md](论文正文.md) 是中文工作稿的可编辑正文。PDF是该源文件的排版导出，不另建版本目录。前三章保留引言、问题分析、模型假设；第四章统一共用符号。第五章大致沿用同事Word的5.1—5.3三问框架，每问均含四个小节，经过代码和冻结结果复审后补全。随后为模型评价、结论、参考文献及附录。Framework和Our Work已对齐本次正文。图题在正文中保持可编辑。48个正文展示公式按第五章连续编号，17个补充公式分别在附录A、C编号；全部展示公式均有编号，行内公式不编号。构建与验收会拒绝漏号、重号和乱序。

## 构建

正文排版使用用户提供的 `apmcmthesis.cls` / `apmcmthesis.cfg`，不再用HTML打印生成论文。`main.tex` 是统一中文Markdown的模板导出，首页、页边距、行距、页眉和标题层级由原模板控制。

```bash
python paper/overleaf_bundle.py --template <用户提供的APMCM模板ZIP>
# 在Overleaf以XeLaTeX编译main.tex，下载PDF后导入
python paper/build.py --compiled-pdf <下载的PDF>
python paper/verify.py
```

本机有XeLaTeX/latexmk或Tectonic时，也可运行 `build.py --template <模板ZIP>` 直接编译。依赖为 `pypandoc_binary pillow pymupdf`。字体由编译环境提供，英文和数学拉丁字母、数字使用真实Times New Roman；中文使用Fandol，特殊数学符号使用TeX数学字体。字体文件不随仓库或工程包分发。图片在工程包内转为无损PDF容器以加速编译，不修改原始图像和科研结果。

中文正文只修改统一Markdown，再重新导出 `main.tex`。英文提交稿独立维护于 `en.tex`，不由中文生成器覆盖。旧分问稿及生成器仍为冻结的研究记录。支撑包通过 `package_support.py` 单独重建。

## 附录与附件

论文内附录保留补充表、必要推导、三段可执行核心程序及14幅补充图，按三问依次排列；不重复十炉单张曲面或整套研究诊断图。三个程序在 `code/` 中与论文逐字一致，调用原算法的核心运算并附无原始数据的合成自检。完整原始研究程序和配置保留在项目研究目录，不装入精简提交包。核心自检通过不等于重算全部十炉实验；全实验仍需原始数据、冻结接口和相应训练环境。

`supporting_materials.zip` 是独立附件，包含三份附录核心程序、第三问特征/训练/组合/预测的精选实现、论文实际采用的32份表格和24幅图，以及图表索引、运行说明和 `SOURCE_MANIFEST.csv` 逐文件校验清单；不含原始赛题数据、承诺书、字体、凭据或本地模型缓存。包内不含历史版本目录和未采用的开发测试；三份代码保持与论文附录一致。`support_manifest.json`保存包级SHA256。论文的附录D列出对应清单。压缩包不提交Git；可在本机下载或由脚本重建。

## 来源与排版取舍

三份冻结源稿及提交见 [sources.json](sources.json)。本轮以同事Word作为三问复审底稿，采用其叙述次序和四小节结构，逐项补齐遗漏并更正下标、统计口径和结论。原始数据、修复账本、实验指标、参数和选择锁保持不变。32张原有数值结果表完整保留，章节与公式分组则随同事框架调整；复审记录见editorial_review.json，表格与关键数学结构检查，见 [audit.json](audit.json)。

实际核看了本地2024年APMCM B题优秀论文的摘要、目录、References及Appendix，以及项目已有2022—2025年写作核读笔记。借鉴“摘要—问题分析—假设与符号—逐问模型与检验—评价—参考文献—附录”的层级；没有套用其模型或页数，也没有将其他赛事的格式当作本届APMCM要求。

[版式预览](版式预览.png)是唯一当前检查页，覆盖正文、公式、曲线、参考文献和附录。正式PDF为交付文件，预览不替代PDF。

## 本轮同事稿与前置章节审查

前三章已按所提供PDF整理为中文；同事稿的取舍及模板边界见 [editorial_review.json](editorial_review.json)。原始Word、PDF、ZIP保留在用户原路径，不随仓库提交。第四章符号表、Framework及Our Work已随本轮复审补齐。正文10幅图、附录14幅图均进入PDF。

## Overleaf独立工程

[APMCM_B_Chinese](https://www.overleaf.com/project/6b0c1f8f1f0f7cdcb5e56a8a)与CCC完全分开。`main.tex` 直接排版可编辑正文；不再嵌入旧PDF。工程只保留统一源稿、模板依赖、图像与说明，编译器使用XeLaTeX。状态见 [overleaf_manifest.json](overleaf_manifest.json)。

图5-1、5-5、5-8采用用户最新提供的三张英文流程图，PNG逐字节保留，PDF/SVG为无损图像容器；未使用复刻稿或插值放大冒充高清。原图清晰度的上限仍由原始位图决定。来源与校验值见figure_manifest.json。

附录图C-4、C-5直接采用Word原图image12.png、image13.png。表格前不再强制清空浮动图片，以便后续文字与表格填补页内空间；所有跨页表格的非末页也有底部横线。

表格列对齐统一在Markdown分隔行定义：描述性名称左对齐，炉次/气体/阶数等短标签居中，标量数值右对齐，区间及成组统计居中。保留数值原精度，不补零或改写实验结果。

引言至参考文献按25—27页验收，当前为27页；摘要、目录及附录不计入正文。正文保留核心模型和主要结果，完整中间定义、逐炉表格、系数和补充图移至附录A—C。图、表、公式、文献与附录引用可点击跳转；使用隐藏链接边框的设置，目录和页眉不再显示彩色方框。

文献引用紧随对应论述，以右上角小号方括号编号显示；每个显示的编号分别链接到文后条目，文后编号保持正常字号。引用顺序按正文首次出现排列。

## 英文提交稿

当前 Overleaf 主文档为 [en.tex](en.tex)，编译器为 XeLaTeX；中文 `main.tex` 保留为工作稿。[en.pdf](en.pdf) 是英文编译结果。[English_submission.zip](English_submission.zip) 仅包含英文源文件、原模板依赖和正文实际引用的24幅图，可直接上传新工程；不含字体和原始数据。工程原名称保留，CCC不变。

英文摘要单页，采用“题目—2026 APMCM summary sheet—摘要正文—Keywords”的顺序。引言至参考文献为27页；摘要和目录共3页，附录另计。保留原模板字号、行距和页边距。所有24幅图、33张表的表体和65个展示公式保留：正文36个公式，附录A/B/C分别19/7/3个，移动后连续编号并更新链接。插值推导置于A.7，多尺度与耗氧进度定义置于B.4，候选模型目标和训练设置置于C.6。33张表含符号表和附件清单。

英文调整精简重复解释，核心结果和统计口径保持原值。附录程序与支撑包三份核心源码一致。英文版同时修正附件中不存在的历史路径引用，明确科研归档与精选提交材料的区别。编译与页数核对记录见 [english_manifest.json](english_manifest.json)。后续英文编辑直接修改 `en.tex` 并在Overleaf重新编译，中文构建脚本不更新英文稿。
