# 文献索引及阅读覆盖

正式研究笔记见[研究笔记](研究笔记.md)，精确版本与源码文件指纹见[evidence.json](evidence.json)。全文可读5篇；其余4篇为摘要/节选及可获取代码研究，未虚构全文阅读或性能复现。

|编号|论文|实际阅读|代码|
|---|---|---|---|
|R01|[Dynamic prediction of flue gas information driven by converter mouth flame spectral information](https://doi.org/10.1177/03019233241273473)|publisher abstract; fulltext unavailable|未确认官方公开仓库|
|R02|[A Physics-Aware and Interpretable Framework for Predicting Cumulative Decarburization in Basic Oxygen Furnace (BOF) Steelmaking](https://doi.org/10.3390/app16063059)|fulltext PDF, methods/experiments/conclusions|未确认官方公开仓库|
|R03|[Attention-Based Convolutional Aggregation: An Efficient Model for Off-Gas Profile Forecasting and Dynamic Pre-Control of BOF Steelmaking](https://doi.org/10.1007/s44196-024-00713-3)|publisher full HTML, sections 2-4 and validation|未确认官方公开仓库|
|R04|[Refining data-driven soft sensor modeling framework with variable time reconstruction](https://doi.org/10.1016/j.jprocont.2020.01.009)|publisher abstract/section snippets + official source; fulltext unavailable|VTR-based-Soft-Sensor|
|R05|[Causal feature selection framework for stable soft sensor modeling based on time-delayed cross mapping](https://doi.org/10.1016/j.aei.2026.104337)|author corrected PDF, sections 2-4 + official source|TDPCM|
|R06|[A comparative analysis of deep learning and chemometric approaches for spectral data modeling](https://doi.org/10.1016/j.aca.2025.343766)|publisher abstract/snippets + official source; fulltext unavailable|model_preprocessing_comparison_spectral_analysis|
|R07|[An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271)|full PDF, sections 3-5 and appendix + official source|TCN|
|R08|[Mixture-of-Linear-Experts for Long-term Time Series Forecasting](https://proceedings.mlr.press/v238/ni24a.html)|full PMLR PDF, sections 3-5 + official source|MoLE|
|R09|[Multi-model adaptive soft sensor modeling method using local learning and online support vector regression for nonlinear time-variant batch processes](https://doi.org/10.1016/j.ces.2015.03.038)|publisher abstract/section snippets; fulltext unavailable|未确认官方公开仓库|

## 外部仓库固定版本

- [yaole0720/VTR-based-Soft-Sensor](https://github.com/yaole0720/VTR-based-Soft-Sensor/tree/fea2e7531cad3fa2517e5196c41970a6b6c48506)：`fea2e7531cad3fa2517e5196c41970a6b6c48506`；No LICENSE found; read-only reference, no source copied。本地路径 `/home/user/.cache/apmcm-b/problem3/repos/VTR-based-Soft-Sensor`。
- [dirge1/TDPCM](https://github.com/dirge1/TDPCM/tree/a7564efb1677b25f15139ecda6346dd6cc363385)：`a7564efb1677b25f15139ecda6346dd6cc363385`；No LICENSE found; read-only reference, no source copied。本地路径 `/home/user/.cache/apmcm-b/problem3/repos/TDPCM`。
- [PClabUC/model_preprocessing_comparison_spectral_analysis](https://github.com/PClabUC/model_preprocessing_comparison_spectral_analysis/tree/8570e0729e946a7aa31f7138cac1125892f949de)：`8570e0729e946a7aa31f7138cac1125892f949de`；MIT。本地路径 `/home/user/.cache/apmcm-b/problem3/repos/model_preprocessing_comparison_spectral_analysis`。
- [locuslab/TCN](https://github.com/locuslab/TCN/tree/2f8c2b817050206397458dfd1f5a25ce8a32fe65)：`2f8c2b817050206397458dfd1f5a25ce8a32fe65`；MIT。本地路径 `/home/user/.cache/apmcm-b/problem3/repos/TCN`。
- [RogerNi/MoLE](https://github.com/RogerNi/MoLE/tree/a4f9fa8a6640598e953464f39f021a641cd9146c)：`a4f9fa8a6640598e953464f39f021a641cd9146c`；No LICENSE found; read-only reference, no source copied。本地路径 `/home/user/.cache/apmcm-b/problem3/repos/MoLE`。

## 阅读缺口

R01的FFT轴、网络参数与验证划分，R04完整工业对照，R06完整原文图表，R09贝叶斯权重及更新公式仍需全文。Phase 1方法适用性评价可据公开证据完成，但不能把这四篇标为已完成全文精读。MATLAB/PyTorch仓库均未训练，不提供复现指标。
