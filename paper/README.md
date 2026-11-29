# 统一论文与支撑材料

[论文.pdf](论文.pdf) 是可独立阅读、包含全部图表公式的合稿；[论文正文.md](论文正文.md) 是唯一当前可编辑正文。PDF是该源文件的排版导出，不另建版本目录。前三章采用引言、问题分析、模型假设的结构，第四章符号说明暂留待统一，三问求解依次位于第5—7章，随后为模型评价、结论、参考文献及附录。Framework保留图位，Our Work待正文收尾后再对齐。图题在正文中保持可编辑。所有独立展示公式按章连续编号；行内公式不编号。构建与验收会拒绝漏号、重号和乱序。

## 构建

正文排版使用用户提供的 `apmcmthesis.cls` / `apmcmthesis.cfg`，不再用HTML打印生成论文。`main.tex` 是统一中文Markdown的模板导出，首页、页边距、行距、页眉和标题层级由原模板控制。

```bash
python paper/overleaf_bundle.py --template <用户提供的APMCM模板ZIP>
# 在Overleaf以XeLaTeX编译main.tex，下载PDF后导入
python paper/build.py --compiled-pdf <下载的PDF>
python paper/verify.py
```

本机有XeLaTeX/latexmk或Tectonic时，也可运行 `build.py --template <模板ZIP>` 直接编译。依赖为 `pypandoc_binary pillow pymupdf`。字体由编译环境提供，英文和数学拉丁字母、数字使用真实Times New Roman；中文使用Fandol，特殊数学符号使用TeX数学字体。字体文件不随仓库或工程包分发。图片在工程包内转为无损PDF容器以加速编译，不修改原始图像和科研结果。

编辑正文只修改统一Markdown，再重新导出 `main.tex`；不并行维护两套正文。旧分问稿及生成器仍为冻结的研究记录。支撑包通过 `package_support.py` 单独重建。

## 附录与附件

论文内附录只保留补充表、必要理论说明与三段可执行核心程序；不重复十炉单张曲面或整套研究诊断图。三个程序在 `code/` 中与论文逐字一致，调用原算法的核心运算并附无原始数据的合成自检。完整原始研究程序和配置放在单独支撑包内。核心自检通过不等于重算全部十炉实验；全实验仍需原始数据、冻结接口和相应训练环境。

`supporting_materials.zip` 是独立附件，包含源程序、配置、精选结果和补充诊断图，以及 `SOURCE_MANIFEST.csv` 逐文件校验清单；不含原始赛题数据、承诺书、字体、凭据或本地模型缓存。包内程序保持原相对路径。`support_manifest.json`保存包级SHA256。论文的附录D列出对应清单。压缩包不提交Git；可在本机下载或由脚本重建。

## 来源与排版取舍

三份冻结源稿及提交见 [sources.json](sources.json)。本次只整合文字与呈现，原始数据、修复账本、实验指标、参数和选择锁保持不变。第5—7节原稿的数值表与小数结果逐项核对，见 [audit.json](audit.json)。

实际核看了本地2024年APMCM B题优秀论文的摘要、目录、References及Appendix，以及项目已有2022—2025年写作核读笔记。借鉴“摘要—问题分析—假设与符号—逐问模型与检验—评价—参考文献—附录”的层级；没有套用其模型或页数，也没有将其他赛事的格式当作本届APMCM要求。

[版式预览](版式预览.png)是唯一当前检查页，覆盖正文、公式、曲线、参考文献和附录。正式PDF为交付文件，预览不替代PDF。

## 本轮同事稿与前置章节审查

前三章已按所提供PDF整理为中文；同事稿的取舍及模板边界见 [editorial_review.json](editorial_review.json)。原始Word、PDF、ZIP保留在用户原路径，不随仓库提交。第四章符号表和Framework为明确保留的待完成内容，不视为已经定稿。

## Overleaf独立工程

[APMCM_B_Chinese](https://www.overleaf.com/project/6b0c1f8f1f0f7cdcb5e56a8a)与CCC完全分开。`main.tex` 直接排版可编辑正文；不再嵌入旧PDF。工程只保留统一源稿、模板依赖、图像与说明，编译器使用XeLaTeX。状态见 [overleaf_manifest.json](overleaf_manifest.json)。
