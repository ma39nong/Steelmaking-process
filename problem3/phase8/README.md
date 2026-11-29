# Phase 8 第三问成果收敛与论文正文

本轮按已有Phase 1—7成果撰写中文竞赛作答，不新增模型训练或搜索，原Final主策略与所有既有实验保持原样。

## 正式入口

- [第三问论文正文](paper/第三问论文正文.md)：七节正文、变量与公式、五张主图、五张表，附全部十炉预测曲线。沿用前两问的Markdown格式。
- [数学推导与模型定位](notes/数学推导与模型定位.md)：加权目标、域残差误差分解、组合求解，以及模型身份和改善率说明。
- [论文图表清单](notes/论文图表清单.md)：每张图的用途、唯一正式路径、图注与原数据。

## 数值与模型注册

- [总结果表](tables/results_registry.csv)：2358行历史宏观结果，按原研究协议登记，保留原始来源和行索引。
- [模型注册表](tables/model_registry.csv)：区分原Final、训练内对照策略、固定配置、局部改进、消融与未来全十炉版本。
- `tables/01`—`06`：正文主结果、固定消融、域映射、固定输入对照、条件残差及配对改善；全部保留完整精度。
- [Global Fusion逐折身份](tables/global_fusion_identity.csv)：其结果来自ET_F/XGB_F训练内选择。
- [数值核对](audit/numerical_reconciliation.json)、[逐行核对](audit/macro_reconciliation.csv)、[来源指纹](audit/source_manifest.json)。

## 复现本轮整理

在仓库根目录，使用原第三问环境：

```bash
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.collect
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.paper_tables
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.figures
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.verify
```

这些入口仅复算统计、绑定表格、绘制论文框架和受控结果图，并验收；没有模型拟合调用。正文为可直接编辑的Markdown源文件。旧正式图使用原路径，新增两图各保留PNG/SVG/PDF和一份共同排版预览，采用项目共享的真实Times New Roman配置。
