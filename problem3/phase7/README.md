# Phase 7：域条件映射与条件残差验证

在冻结的 Phase 6 `f534bb0` 上执行有限、预登记的下一轮实验。第三问此前的全部正式成果保持原样。

- [完整中文技术报告](reports/域条件映射与条件残差十炉实验报告.md)：模型、数学机制、实际配置、十炉结果与处置结论。
- A：相同hist5输入的全局、原KMeans分组、硬网格域、OOF域残差部分共享；shape_bright敏感性。
- 固定输入控制：同264维hist5加入时间/累计氧耗及因果差分，对照纯工艺；包含九炉嵌套实验和90条单炉迁移边。
- B：固定既有无差分工艺LightGBM，训练内部信号及双重收益门槛控制光谱残差；有状态校准控制。

主发现：硬分域CO有8/10炉改善，CO₂总体变差；部分共享总体未改善。固定hist5添加时间/累计氧耗使CO的85/90条迁移边改善、CO₂为44/90条。B只触发两个CO₂输出，十炉RMSE为1.9587，工艺基线1.9575。原部署方案保持冻结。

## 数值与图表

- [A逐炉指标](results/A_outer_metrics.csv)、[A汇总](results/A_macro_metrics.csv)、[内层评分](results/A_inner_metrics.csv)、[选择](results/A_choices.csv)。
- [90条匹配输入迁移边×六输出×五变体](results/matched_single_source_transfer.csv)、[迁移汇总](results/matched_transfer_summary.csv)。
- [B逐炉指标](results/B_outer_metrics.csv)、[汇总](results/B_macro_metrics.csv)、[内层评分](results/B_inner_metrics.csv)、[门槛](results/B_gate_decisions.csv)、[选择](results/B_choices.csv)。
- [配对改善与描述区间](results/paired_comparisons.csv)、[全部删一炉敏感性](results/leave_one_heat_sensitivity.csv)、[域分层](results/A_domain_strata.csv)、[修正误差恒等式分解](results/A3_correction_geometry.csv)。
- 三十份NPZ为各炉各策略派生预测，含共同源索引；原始观测由冻结数据接口读取。
- [五张正式图及可编辑图注](figures/captions.md)、[唯一版宽预览](figures/layout_preview.png)、[字体检查](audit/figure_fonts.json)、[原绘图数据](audit/plot_data_manifest.json)。

## 复现与恢复

在仓库根目录使用既有独立环境，无需安装新依赖：

```bash
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase7.src.run
```

入口顺序为A、匹配输入迁移、B、配对统计、误差分解、独立验收、五张图、任务索引、中文报告、完整测试。四进程各两线程。完全相同的任务键直接复用完成结果；残差标签、源数据和核心实现指纹参与键计算。只复核已有结果与Checkpoint：

```bash
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase7.src.run --verify
```

本研究复用既有原始附件、第一/二问冻结数据接口、`research/cache/continuous/data_current.json`指定的因果特征缓存、Phase 6谱分解缓存及先前模型Checkpoint。上述原始数据和大模型缓存不随Git分发；新克隆必须先按原研究入口准备这些依赖。本机保留完整依赖。新Checkpoint、上下文预测及日志独立存放在已忽略的`research/cache/continuous/phase7`，不修改旧缓存目录。配置包版本见[环境](configs/environment.txt)。

## 协议与执行证据

- [预登记协议](configs/protocol.json)、[登记哈希](audit/registration.json)、[单源控制登记](audit/matched_transfer_registration.json)。
- [A训练上下文](audit/A_context_manifest.json)、[B训练上下文](audit/B_context_manifest.json)：训练炉、heldout炉、OOF残差来源、元数据域、组划分、候选池及Checkpoint位置。
- [基础拟合单元](audit/fit_registry.csv)、[B修正任务](audit/B_correction_registry.csv)、[上下文任务状态](audit/task_registry.csv)、[执行与日志索引](audit/execution.json)。
- [独立验收](audit/validation.json)、[全部外层Checkpoint重新推理](audit/inference_checks.json)、[序列化修正记录](audit/checkpoint_serialization_fix.json)。

网格域由原始波长元数据识别；域差异按联合采集/生产条件解释。A/B均无指定炉次的特殊分支。原始标签是主评价，清洗标签与异常掩码独立保存。预登记候选完成后停止搜索，不替换原Final部署模型。
