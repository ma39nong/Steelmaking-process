# 结果表与证据索引

同一数值只维护一套正式结果。原阶段表保持原位置，以下链接构成最终表集；没有复制另建“最终版本”。m³/s为流量与误差单位，m³为积分单位。

|要求|当前数值入口|
|---|---|
|光谱特征、亮度/谱形、残差、因果工艺诊断|[Phase2B宏观表](../../phase2b/results/macro_metrics.csv)、[E2独立时间联合](../../phase2b/results/time_joint_macro_metrics.csv)|
|基础模型性能、逐炉误差、随机种子|[Phase3宏观](../../phase3/results/macro_metrics.csv)、[逐炉](../../phase3/results/outer_metrics.csv)、[种子](../../phase3/results/seed_metrics.csv)|
|十炉单炉模型属性|[模型属性](../../phase4/results/single_heat_model_properties.csv)|
|10×10迁移矩阵，纯/融合、三家族、两气体、三提前量|[所有非对角单元](../../phase4/results/transfer.csv)，对角N/A，图中只显示0秒|
|整体、可靠性、分组、自适应、全局局部、异构组合|[Phase4逐炉](../../phase4/results/outer_metrics.csv)、[宏观](../../phase4/results/macro_metrics.csv)|
|同源同目标最终主比较|[宏观](comparison_macro.csv)、[逐炉](../results/comparison_per_heat.csv)、[直接配对](paired_comparisons.csv)|
|十炉CO、CO₂真实与全部预测|[20个实际本地CSV索引](../audit/prediction_csv_manifest.json)、`../predictions/*_loho_predictions.npz`|
|关键模块消融|[逐炉](ablation_per_heat.csv)、[宏观](ablation_macro.csv)|
|输入扰动|[逐炉](robustness_per_heat.csv)、[宏观](robustness_macro.csv)|
|训练内选择提前量|[决策](adaptive_lead_choices.csv)、[逐炉](adaptive_lead_per_heat.csv)、[宏观](adaptive_lead_macro.csv)|
|完整模型可用域|[与主域分开的逐炉指标](extended_domain_metrics.csv)|
|实时软件运行|[逐包时延](replay_latency.csv)、[汇总](realtime_summary.csv)|
|未来全十炉模型、原任务训练记录|[训练CV选择](deployment_training_selection.csv)、[6335个实际拟合](fit_registry.csv)|
|图表对应值和图注|`plot_*.csv`、[图注](../figures/captions.md)、[外部曲线/权重原始绘图CSV](../audit/plot_data_manifest.json)|

宏观表提供MAE、RMSE、R²、训练尺度NRMSE、偏差、最大误差、快速区间误差、相对时间基线收益、炉次Bootstrap、正收益炉数、中位数、炉间标准差及最差炉。逐炉表另含MSE、样本数、异常掩码内外误差、积分误差。主要统计单位为十炉，时间点加权RMSE仅补充，不能按密集帧数缩窄置信区间。
