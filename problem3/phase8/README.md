# Phase 8 第三问成果收敛与论文正文

本轮按已有Phase 1—7成果撰写中文竞赛作答，不新增模型训练或搜索，原Final主策略与所有既有实验保持原样。

**当前工作状态：** 已完成[题目—模型—图表证据对应审查](notes/题目模型与图表证据对应审查.md)。本轮先核对真实时间映射、前两问继承方式和Final分支，未重新绘图。现有六图正文仍是待重组草稿；四张核心图及六节解题顺序为审查后的实施方案，尚未标记为绘制完成。

## 正式入口

- [第三问论文正文](paper/第三问论文正文.md)：七节正文、变量与公式、六张主图、五张表；正文含代表性预测与残差，附录含全部十炉曲线和诊断。沿用前两问的Markdown格式。
- [数学推导与模型定位](notes/数学推导与模型定位.md)：加权目标、域残差误差分解、组合求解，以及模型身份和改善率说明。
- [论文图表清单](notes/论文图表清单.md)：每张图的用途、唯一正式路径、图注与原数据。
- [图表设计依据](notes/图表设计依据.md)：核看的参考论文图页，以及针对本研究数据选择图型、案例和统计口径的理由。

## 数值与模型注册

- [总结果表](tables/results_registry.csv)：2358行历史宏观结果，按原研究协议登记，保留原始来源和行索引。
- [模型注册表](tables/model_registry.csv)：区分原Final、训练内对照策略、固定配置、局部改进、消融与未来全十炉版本。
- `tables/01`—`06`：正文主结果、固定消融、域映射、固定输入对照、条件残差及配对改善；全部保留完整精度。
- [Global Fusion逐折身份](tables/global_fusion_identity.csv)：其结果来自ET_F/XGB_F训练内选择。
- [Final分支核对](tables/review_final_strategy_identity.csv)、[相对自身全局分支的逐炉差异](tables/review_final_global_branch_delta.csv)：区分Final、全局分支、全局融合与兼容全局参照。
- [数值核对](audit/numerical_reconciliation.json)、[逐行核对](audit/macro_reconciliation.csv)、[来源指纹](audit/source_manifest.json)。

## 复现本轮整理

在仓库根目录，使用原第三问环境。下列命令复现现存草稿图集；本次对应审查仅运行下文的`evidence_review`，不执行绘图入口：

```bash
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.collect
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.paper_tables
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.figures
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.verify
```

仅复现本次对应审查、不绘图：`/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.evidence_review`；[核对结果](audit/problem_evidence_review.json)保留实际时间映射与来源指纹。

这些入口仅复算统计、绑定表格、绘图并验收；没有模型拟合调用。正文为可直接编辑的Markdown源文件。本阶段图集保留六张正文图、六张附录图，各导出300 DPI PNG、可编辑SVG和嵌入字体的PDF；每图仅保留一份PDF版宽检查预览，采用项目共享的真实Times New Roman配置。历史阶段图保持原样，当前正文仅引用本阶段图集。

预测曲线案例按各气体原Final主策略的逐炉RMSE排序，选第5炉（下中位数）与第10炉（最大误差）。实测光谱示例只按已观测时间和累计氧耗选取，独立于烟气标签。[绘图数据来源](audit/figure_data_manifest.json)记录源文件和本机绘图CSV指纹；含原始观测的逐帧数据留在本地缓存，不加入Git。
