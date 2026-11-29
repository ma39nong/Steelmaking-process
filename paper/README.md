# 统一论文与支撑材料

[论文.pdf](论文.pdf) 是可独立阅读、包含全部图表公式的合稿；[论文正文.md](论文正文.md) 是唯一当前可编辑正文。PDF是该源文件的排版导出，不另建版本目录。前三章采用引言、问题分析、模型假设的结构，第四章符号说明暂留待统一，三问求解依次位于第5—7章，随后为模型评价、结论、参考文献及附录。Framework保留图位，Our Work待正文收尾后再对齐。图题在正文中保持可编辑。所有独立展示公式按章连续编号；行内公式不编号。构建与验收会拒绝漏号、重号和乱序。

## 构建

安装构建依赖 `pypandoc_binary playwright beautifulsoup4 pymupdf pillow`，准备本地Chromium；默认浏览器路径为 `/opt/google/chrome/chrome`，可用环境变量 `CHROMIUM`指定。构建脚本严格检查本机真实Times New Roman四种字形，禁止替代。中文单独使用Noto Serif CJK SC；数学拉丁字母和数字使用Times New Roman，特殊数学符号显式采用Noto Sans Math。字体不随仓库或支撑包分发。

```bash
python paper/build.py
python paper/package_support.py
python paper/verify.py
```

本机本次构建环境在 `/tmp/apmcm-paper-env`；核心算法的原环境在 `~/.cache/apmcm-b/venv-q3`。这些绝对路径仅说明本机环境，源文件和打包脚本通过自身位置解析仓库根目录。

构建直接替换同名PDF；图像从现有正式路径读取并嵌入PDF。编辑三问正文请只修改本目录的统一正文。旧分问稿及其生成器为冻结的实验呈现记录，独立重放应在相应Git提交的独立检出中进行，不将其输出重新当作当前版本。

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

[APMCM_B_Chinese](https://www.overleaf.com/project/6b0c1f8f1f0f7cdcb5e56a8a)与CCC完全分开。默认 `main.tex` 显示已验收的PDF；`editable.tex` 是中文稿的可编辑LaTeX导出，尚未完成该导出的字体、编译和完整排版核验。当前维护主稿仍为本地Markdown。

工程包由 `overleaf_bundle.py --template <用户模板ZIP路径>` 生成，包含主稿、图像、PDF和模板依赖，不含字体、原始数据及支撑材料。工程状态见 [overleaf_manifest.json](overleaf_manifest.json)。
