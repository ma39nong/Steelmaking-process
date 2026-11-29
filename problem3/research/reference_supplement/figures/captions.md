# 可编辑图注与来源

## Figure 1. Temporal correspondence and input-specific forecasting strategy

The observation clock is sampled every 0.5 s. Inputs end at t and targets are the original observed CO and CO₂ volumetric flows at t+h, with h=0,15,30 s. Left optical windows contain 5,20,60 frames, spanning 2,9.5,29.5 s respectively; 60 frames define the common warm-up and evaluation support rather than a mandatory 60-frame input to every model. Process inputs use elapsed time, the raw oxygen counter, and strictly left 2/10 s counter differences. The diagram distinguishes process, optical and fusion predictors, and selects the Final branch using training-heat validation scores. Question 2's accepted local lags form a separate statistical reference and do not shift the Final targets.

中文说明：图b以保存的最终采用家族为主展示输入区别，光谱分支还包括33维波长FFT；专家子分支用其兼容的Ridge/ExtraTrees/LightGBM，不表示XGBoost被训练成了该三家族专家。完整全局候选池还包括其他光谱与残差候选，见来源JSON。第二问的窗口不是独立炉次，也不是已确认物理传输延迟。图示是时间索引与求解结构示意，不是新增预测曲线。

正式文件：[PNG](temporal_mapping_figure.png)、[SVG](temporal_mapping_figure.svg)、[PDF](temporal_mapping_figure.pdf)。实际数据、来源SHA、全部Final决策计数见[时间来源](../audit/temporal_mapping_sources.json)、[逐炉支持](../tables/temporal_support.csv)、[分支计数](../tables/final_branch_counts.csv)。

## Figure 2. Wavelength-wise VIP contribution and recurrence across training folds

Upper panels show the median and interquartile range of the inherited single-response SIMPLS VIP over ten overlapping outer-training folds. Lower panels show the number of folds with VIP greater than one. The thresholds summarize recurrence and are not significance tests. CO and CO₂ use their own original training-selected latent dimensions.

正式文件：[PNG](vip_wavelength_contribution.png)、[SVG](vip_wavelength_contribution.svg)、[PDF](vip_wavelength_contribution.pdf)。完整逐折原绘图数据：[vip_per_fold.csv](../tables/vip_per_fold.csv)；图中全部曲线：[vip_summary.csv](../tables/vip_summary.csv)。

全部图内部均为英文，真实Times New Roman，子图标题各自居中置于上方；整图图题保存在本文件而不烧录进图像。正式版宽7.2英寸；每图仅一张当前版宽预览。PDF字体嵌入与导出SHA见[图形清单](../audit/figure_manifest.json)。

## Figure 3. Paired retrospective information increments

The four H contrasts compare matched samples and Ridge protocols at leads of 0,15,30 s. Error bars are descriptive 95% whole-heat paired bootstrap intervals. Histories use strictly past raw observations on the sampling clock; actual analyzer arrival times are unavailable. Horizontal offsets separate contrasts only. This figure reports offline diagnosis, not deployed Final performance.

Exports: [PNG](historical_increment.png), [SVG](historical_increment.svg), [PDF](historical_increment.pdf). Complete plotting data: [paired gains](../tables/history_paired_gains.csv).
