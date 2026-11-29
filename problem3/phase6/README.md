# Phase 6：迁移失效机制与光谱可迁移性诊断

以`c060c72`为冻结基础。本轮**只诊断、只设计后续对照；不训练新预测器，不重新训练旧模型**。原Final与之前全部正式文件按SHA核验保持不变。

三份核心交付：

1. [跨炉迁移诊断](reports/cross_heat_migration_diagnosis.md)：方向性、目标难度、来源质量、工艺融合差异、分阶段误差与网格组交互。
2. [光谱结构与可迁移性](reports/spectral_transfer_analysis.md)：2047→264逐项映射，73/271融合输入更正，宽背景/局部结构、亮度/谱形和训练折内稳定关联。
3. [针对性改进设计](reports/targeted_model_improvement.md)：两个有限候选及严格对照、门槛与停止条件，本轮不执行训练。

主要发现：跨网格组配对结构解释了纯光谱迁移误差的一部分；现有融合方案显著降低多数边误差，但6C02057的CO₂有明确例外；亮度归一化不足以消除谱形差异；状态匹配改善局部结构一致性，而局部谱—烟气残差关联仍随炉次变化。旧KMeans已捕捉部分域结构，不能把元数据分域重新包装成已有研究之外的全部新机制。

## 数值与图表

- [全部3240条增强迁移记录](results/transfer_diagnostics.csv)：源尺度、目标尺度、原单源时间基线、目标匹配九炉时间基线分别保存。
- [目标难度](results/target_difficulty.csv)、[来源质量](results/source_quality.csv)、[方向性](results/directionality.csv)、[阶段汇总](results/transfer_stage_summary.csv)。
- [网格组误差分解](results/grid_additive_diagnosis.csv)、[原分组与网格对照](results/existing_group_grid_alignment.csv)、[分布差异关联](results/error_descriptor_associations.csv)。
- [全部264项对应](results/feature_264_mapping.csv)、[真实模型输入宽度](results/expert_input_mapping.csv)、[共同网格积分权重](results/raw_channel_band_weights.csv)、[6B原始通道复合权重](results/native_6B_band_weights.csv)、[6C原始通道复合权重](results/native_6C_band_weights.csv)。
- [谱分量统计](results/spectral_components.csv)、[训练内特征稳定性](results/spectral_conditional_associations.csv)、[工艺状态匹配](results/state_matching_summary.csv)。
- [5张科研图和可编辑图注](figures/captions.md)，PNG/SVG/PDF；[唯一版宽预览](figures/layout_preview.png)。真实Times New Roman，PDF嵌入检查，原绘图数据为CSV。

## 复现

在仓库根目录，使用原独立环境，不安装新依赖：

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase6.src.run
```

入口先检查冻结文件和协议，再依次复算迁移、同帧光谱分解、训练折内关系、网格诊断、数值验收、五组图及三份报告。只读引用原有预测与Checkpoint；Archive找不到对应旧拟合时直接报错，不会自动训练。谱分量缓存放在已忽略的`research/cache/continuous/phase6`，不重复提交原光谱。完整新旧测试可用`python -m pytest problem3 -q`。

## 解释范围

这里的误差固定效应分解和特征相关是描述性机制诊断，不是新预测模型的泛化成绩。目标炉尺度只用于评价。两种网格与采集批次/工况共同变化；局部正残差采用固定空间尺度操作定义，不赋予未经核实的元素归属。后续如训练新模型，按改进设计重新登记全部内外层选择并保持原Final作为参照。
