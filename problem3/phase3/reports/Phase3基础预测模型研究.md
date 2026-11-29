# Phase 3：基础预测器与因果时序模型研究

## 研究范围与证据性质

本阶段完成有限传统、非线性、光谱编码与因果时序模型的真正训练，不以相关性替代预测。继续采用已探索过的同一十炉，所有主要结果来自外层完整留一炉；不称为新独立数据。三个固定任务0/15/30秒，源索引59至n−121，共11,799时刻。CO/CO₂每炉等权，时间点加权仅补充，未把密集帧数当独立炉次数。

Phase 2B的原始数值与模型均保留；E2独立时间融合遗漏按原任务补齐，详见其更正报告。该补全及Phase2全谱/PCA/PLS历史控制作为既有方法继承，不根据Phase3外层排名新增或改调神经网络。12组小型神经配置保持固定。随机种子复核明确区分纯光谱与过程/融合输入组，避免强过程变量模型排挤纯光谱任务；每外层各取本输入组内层最好的一个神经家族，至多两家族，再训练123/2026，原42保留。原登记和这两项范围说明均保存在audit，发生在对应补全或种子结果检查前。

## 数学与文献对应

|Family|Mechanism|Evidence / scope|
|---|---|---|
|Ridge / PCA / PLS|Heat-equal train-only scaling; regularized regression / latent projection|R06; Phase2 full-spectrum and supervised single/joint controls inherited|
|LightGBM / ExtraTrees / XGBoost / CatBoost|Finite nonlinear tree regressors on compact spectral/process inputs|R02; independent instantaneous-flow implementations, not cumulative-decarbonization reproduction|
|RBF-SVR|Kernel regression; C3, epsilon.1, gamma scale|Small-data nonlinear control; at most384 evenly spaced training points per heat, complete test supports|
|FFT-Ridge / FFT-LightGBM / FFT-MLP|First32 wavelength-rFFT magnitudes plus brightness|R01 inspiration; common physical grid, no full-heat temporal FFT; unavailable fulltext not fabricated|
|Polynomial-MLP|Degree12 Legendre wavelength coefficients plus brightness|R01-inspired independent choice; not a claimed exact paper configuration|
|Wavelet-Ridge|db4 four-level same-frame coefficient moments|R06; wavelet instead of a broad iPLS search|
|MLP / independent MLP|Two compact nonlinear layers; shared or separate gas trunks|Joint six-output scale-normalized regression versus gas-separated trunks|
|CNN|2047-channel relative spectra; stride4 wavelength convolutions, brightness side branch|R06; full spectral input, not a64-bin feature probe|
|TCN5 / TCN20|Two convolutions per left-padded dilation block|R07; receptive fields13/29 frames, effective history limited to5/20 frames|
|GRU20|Unidirectional recurrent history model|Mechanism control against TCN, no future state|
|CNN-TCN20|Shared per-frame wavelength encoder then causal temporal encoder|Independent finite end-to-end candidate, not presumed superior|
|Fusion-TCN20 / process MLP|Spectral history plus current causal process branch; process-only neural control|R03-inspired time-domain combination without copying large-data ABCA|
|Cross-fitted residual probes|Training-heat OOF baseline residuals, shrink0/.5/1|Phase2B inheritance; no base model self-fit residual labels|

没有可靠元素身份或足够新时间异质性证据，不冒充实现物理谱线归属、完整VTR、TDPCM或ABCA。R08/R09的专家机制进入Phase4，而非用它们的论文名称替代实际训练。

## 训练与选择

CPU新增15个固定配置，每个45个八炉集合与10个九炉集合，825个任务；复用Phase2B固定配置、必要时间融合对照以及冻结Phase2预测，不无意义重训完成任务。SVR固定稀疏训练采样不是测试删点；所有测试炉仍完整共同范围。PCA/PLS、均值/方差及回归均限于实际训练炉，六个目标为两气体×三提前量；Ridge各列独立，PLS联合监督仅看训练标签。

GPU单主任务，独立仓库外环境PyTorch2.10.0+cu128，RTX5090 sm120实测矩阵、卷积、GRU前后向通过。AdamW lr.001、weight decay.0001、batch512、梯度裁剪1、BF16混合精度、最多80epoch、patience10；不是以显存占满为目标。GPU预加载固定数组取代多进程DataLoader，按混合训练批的每炉权重校正损失。原始采样点相关性不改变评价单位。

内层模型只拟合八炉，使用内层第九炉早停；外层测试炉绝不参与早停或尺度拟合。每个外层最终九炉模型的固定训练轮数为其九个内层最佳epoch中位数，重新初始化后使用全部九炉。主损失为六个训练尺度标准化目标MSE平均，避免CO量纲幅度主导CO₂。TCN左填充，GRU单向，CNN只在波长维作对称邻域处理。模型和预处理未来扰动、标签隔离及Checkpoint回读测试均单列，不把网络因果性当作整个输入管线自动因果。

额外种子只由对应外层训练内层成绩决定，预先规定三种子均值，不看测试炉选种子。固定家族42结果和训练选择的种子均值策略分开保存；部分家族仅在其竞争外层折复核，不能把这些局部种子记录标成该家族三种子的完整十炉验证。十炉完整性由最终策略保证。

Table 1. Actual neural parameters, fit units and measured GPU allocation. Epoch statistics include early-stop fits and complete-training refits; time sums describe fit compute, not parallel CPU wall time.

| model | parameters | fit_units | trained_epochs_mean | peak_allocated_GiB | fit_seconds |
| --- | --- | --- | --- | --- | --- |
| MLP | 7622 | 100 | 37.650 | 0.022 | 66.059 |
| TCN5 | 15814 | 100 | 26.120 | 0.027 | 73.718 |
| GRU20 | 10854 | 100 | 22.550 | 0.063 | 53.841 |
| CNN | 14406 | 100 | 36.890 | 0.168 | 128.076 |
| CNN_TCN20 | 34086 | 100 | 24.440 | 1.023 | 1251.842 |
| TCN20 | 22022 | 100 | 21.690 | 0.043 | 64.572 |
| History_MLP | 20294 | 100 | 22.760 | 0.034 | 35.446 |
| Fusion_TCN20 | 22662 | 100 | 39.100 | 0.043 | 123.779 |
| Process_MLP | 3846 | 100 | 30.170 | 0.019 | 46.218 |
| FFT_MLP | 5510 | 100 | 43.650 | 0.020 | 66.319 |
| Poly_MLP | 4294 | 100 | 31.710 | 0.019 | 48.071 |
| MLP_independent | 12934 | 100 | 36.430 | 0.023 | 66.548 |

## 固定提前量的训练选择策略

Table 2. Nested training-selected policies. Errors are raw gas observations in m³/s; paired gains use the same target-matched time baseline.

| candidate | gas | horizon_s | macro_rmse | macro_nrmse | macro_gain_percent | gain_ci_low | gain_ci_high | positive_heats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| policy_best | co | 0 | 6.500 | 0.355 | 20.854 | 11.883 | 29.471 | 8 |
| policy_best | co2 | 0 | 2.300 | 0.466 | 41.562 | 31.816 | 51.264 | 10 |
| policy_best | co | 15 | 7.583 | 0.422 | 12.214 | 4.809 | 19.719 | 8 |
| policy_best | co2 | 15 | 2.448 | 0.541 | 36.025 | 29.524 | 42.324 | 10 |
| policy_best | co | 30 | 7.867 | 0.450 | 11.212 | 3.727 | 19.036 | 8 |
| policy_best | co2 | 30 | 2.450 | 0.584 | 33.060 | 26.524 | 39.577 | 10 |
| policy_fusion | co | 0 | 6.378 | 0.348 | 22.385 | 12.834 | 31.132 | 9 |
| policy_fusion | co2 | 0 | 2.225 | 0.450 | 43.721 | 34.594 | 52.346 | 10 |
| policy_fusion | co | 15 | 6.906 | 0.385 | 17.657 | 7.713 | 27.482 | 9 |
| policy_fusion | co2 | 15 | 2.330 | 0.515 | 39.418 | 32.184 | 45.918 | 10 |
| policy_fusion | co | 30 | 7.198 | 0.413 | 16.611 | 6.272 | 27.249 | 8 |
| policy_fusion | co2 | 30 | 2.505 | 0.597 | 31.806 | 26.191 | 37.564 | 10 |
| policy_nonlinear | co | 0 | 11.109 | 0.607 | -49.203 | -91.290 | -9.240 | 1 |
| policy_nonlinear | co2 | 0 | 4.002 | 0.816 | -5.626 | -19.193 | 8.974 | 3 |
| policy_nonlinear | co | 15 | 10.915 | 0.612 | -42.871 | -85.552 | -3.712 | 2 |
| policy_nonlinear | co2 | 15 | 3.768 | 0.838 | -0.282 | -17.539 | 17.945 | 5 |
| policy_nonlinear | co | 30 | 10.432 | 0.601 | -35.334 | -81.541 | 5.155 | 2 |
| policy_nonlinear | co2 | 30 | 3.436 | 0.824 | 5.051 | -11.352 | 22.566 | 6 |
| policy_process | co | 0 | 6.716 | 0.366 | 22.205 | 14.194 | 29.924 | 9 |
| policy_process | co2 | 0 | 2.324 | 0.471 | 40.085 | 31.862 | 47.497 | 10 |
| policy_process | co | 15 | 7.253 | 0.404 | 17.266 | 10.268 | 24.695 | 9 |
| policy_process | co2 | 15 | 2.403 | 0.531 | 36.592 | 29.821 | 42.549 | 10 |
| policy_process | co | 30 | 7.592 | 0.434 | 15.181 | 6.431 | 23.466 | 8 |
| policy_process | co2 | 30 | 2.451 | 0.584 | 33.043 | 26.521 | 39.579 | 10 |
| policy_residual | co | 0 | 8.122 | 0.444 | -4.596 | -25.463 | 14.163 | 5 |
| policy_residual | co2 | 0 | 5.262 | 1.063 | -33.091 | -58.042 | -16.566 | 0 |
| policy_residual | co | 15 | 8.327 | 0.466 | -5.156 | -26.195 | 16.391 | 5 |
| policy_residual | co2 | 15 | 4.996 | 1.101 | -27.784 | -54.302 | -9.323 | 1 |
| policy_residual | co | 30 | 8.682 | 0.499 | -6.291 | -27.567 | 14.268 | 5 |
| policy_residual | co2 | 30 | 4.521 | 1.074 | -19.795 | -49.592 | -1.537 | 3 |
| policy_spectral | co | 0 | 11.109 | 0.607 | -49.203 | -91.820 | -10.770 | 1 |
| policy_spectral | co2 | 0 | 4.002 | 0.816 | -5.626 | -19.234 | 8.321 | 3 |
| policy_spectral | co | 15 | 10.915 | 0.612 | -42.871 | -86.472 | -5.253 | 2 |
| policy_spectral | co2 | 15 | 3.768 | 0.838 | -0.282 | -18.721 | 18.495 | 5 |
| policy_spectral | co | 30 | 10.432 | 0.601 | -35.334 | -80.457 | 4.901 | 2 |
| policy_spectral | co2 | 30 | 3.436 | 0.824 | 5.051 | -12.151 | 22.698 | 6 |
| policy_temporal | co | 0 | 11.109 | 0.607 | -49.203 | -92.937 | -12.359 | 1 |
| policy_temporal | co2 | 0 | 4.017 | 0.819 | -5.705 | -20.361 | 10.712 | 4 |
| policy_temporal | co | 15 | 10.915 | 0.612 | -42.871 | -83.919 | -2.310 | 2 |
| policy_temporal | co2 | 15 | 3.830 | 0.852 | -1.839 | -20.906 | 17.505 | 5 |
| policy_temporal | co | 30 | 10.432 | 0.601 | -35.334 | -80.618 | 5.688 | 2 |
| policy_temporal | co2 | 30 | 3.417 | 0.819 | 5.989 | -11.565 | 23.705 | 6 |
| policy_temporal_fusion | co | 0 | 7.036 | 0.384 | 13.148 | 1.714 | 25.074 | 8 |
| policy_temporal_fusion | co2 | 0 | 2.826 | 0.575 | 28.647 | 15.137 | 39.751 | 9 |
| policy_temporal_fusion | co | 15 | 7.639 | 0.427 | 7.338 | -5.980 | 21.484 | 7 |
| policy_temporal_fusion | co2 | 15 | 2.813 | 0.624 | 27.971 | 15.239 | 38.947 | 9 |
| policy_temporal_fusion | co | 30 | 7.956 | 0.457 | 5.810 | -8.841 | 21.299 | 6 |
| policy_temporal_fusion | co2 | 30 | 2.761 | 0.661 | 26.276 | 14.760 | 35.849 | 9 |
| policy_time | co | 0 | 8.554 | 0.466 | 0.000 | 0.000 | 0.000 | 0 |
| policy_time | co2 | 0 | 3.816 | 0.774 | 0.000 | 0.000 | 0.000 | 0 |
| policy_time | co | 15 | 8.814 | 0.491 | 0.000 | 0.000 | 0.000 | 0 |
| policy_time | co2 | 15 | 3.760 | 0.832 | 0.000 | 0.000 | 0.000 | 0 |
| policy_time | co | 30 | 9.048 | 0.518 | 0.000 | 0.000 | 0.000 | 0 |
| policy_time | co2 | 30 | 3.625 | 0.865 | 0.000 | 0.000 | 0.000 | 0 |
| policy_traditional | co | 0 | 13.938 | 0.762 | -87.047 | -148.380 | -39.558 | 1 |
| policy_traditional | co2 | 0 | 4.796 | 0.975 | -27.765 | -60.814 | -3.568 | 2 |
| policy_traditional | co | 15 | 13.517 | 0.756 | -78.836 | -148.515 | -28.285 | 2 |
| policy_traditional | co2 | 15 | 4.280 | 0.949 | -16.096 | -50.233 | 7.276 | 4 |
| policy_traditional | co | 30 | 12.767 | 0.734 | -69.214 | -143.114 | -17.521 | 2 |
| policy_traditional | co2 | 30 | 3.784 | 0.905 | -6.689 | -31.102 | 14.014 | 5 |

## 固定家族比较与采用原因

Table 3. All fixed-family zero-lead controls. These outer results are descriptive comparisons, not a post-hoc winner selection.

| candidate | gas | macro_rmse | macro_nrmse | macro_rapid_rmse | worst_nrmse |
| --- | --- | --- | --- | --- | --- |
| B_a1 | co | 18.326 | 1.000 | 14.873 | 1.252 |
| B_a1 | co2 | 4.803 | 0.978 | 5.300 | 1.218 |
| CNN | co | 12.938 | 0.707 | 13.567 | 0.983 |
| CNN | co2 | 4.381 | 0.893 | 4.718 | 1.518 |
| CNN_TCN20 | co | 13.743 | 0.751 | 14.587 | 1.334 |
| CNN_TCN20 | co2 | 4.518 | 0.921 | 5.252 | 1.548 |
| Cat_F | co | 6.111 | 0.334 | 7.403 | 0.614 |
| Cat_F | co2 | 2.235 | 0.453 | 2.257 | 0.829 |
| Cat_S | co | 14.639 | 0.800 | 14.053 | 1.202 |
| Cat_S | co2 | 4.543 | 0.925 | 4.815 | 1.227 |
| ET_F | co | 6.113 | 0.333 | 7.229 | 0.550 |
| ET_F | co2 | 2.147 | 0.435 | 2.040 | 0.903 |
| ET_P | co | 6.340 | 0.346 | 7.692 | 0.620 |
| ET_P | co2 | 2.221 | 0.450 | 2.209 | 0.790 |
| ET_S | co | 12.597 | 0.689 | 12.814 | 1.123 |
| ET_S | co2 | 4.196 | 0.855 | 4.558 | 1.316 |
| FFT_LGBM | co | 12.599 | 0.688 | 12.427 | 1.069 |
| FFT_LGBM | co2 | 4.094 | 0.835 | 4.532 | 1.382 |
| FFT_MLP | co | 12.212 | 0.667 | 12.544 | 1.012 |
| FFT_MLP | co2 | 3.900 | 0.796 | 4.487 | 1.437 |
| FFT_Ridge | co | 14.172 | 0.773 | 13.012 | 1.016 |
| FFT_Ridge | co2 | 4.600 | 0.937 | 5.035 | 1.226 |
| F_a1 | co | 8.394 | 0.459 | 8.418 | 0.781 |
| F_a1 | co2 | 5.243 | 1.059 | 5.798 | 2.582 |
| F_a10 | co | 14.561 | 0.795 | 12.361 | 1.068 |
| F_a10 | co2 | 4.872 | 0.991 | 5.427 | 1.224 |
| Fusion_TCN20 | co | 7.036 | 0.384 | 8.180 | 0.590 |
| Fusion_TCN20 | co2 | 2.826 | 0.575 | 3.060 | 1.134 |
| GRU20 | co | 10.865 | 0.594 | 11.928 | 1.135 |
| GRU20 | co2 | 4.336 | 0.884 | 4.878 | 1.630 |
| History_MLP | co | 11.328 | 0.619 | 12.395 | 1.105 |
| History_MLP | co2 | 4.083 | 0.833 | 4.659 | 1.366 |
| L_F | co | 6.067 | 0.331 | 7.549 | 0.587 |
| L_F | co2 | 2.122 | 0.431 | 2.149 | 0.753 |
| L_P | co | 6.215 | 0.339 | 7.457 | 0.631 |
| L_P | co2 | 2.110 | 0.429 | 2.102 | 0.793 |
| L_R | co | 7.926 | 0.433 | 8.126 | 0.752 |
| L_R | co2 | 5.020 | 1.014 | 5.326 | 2.538 |
| L_S | co | 12.774 | 0.698 | 13.208 | 1.105 |
| L_S | co2 | 4.246 | 0.865 | 4.594 | 1.294 |
| MLP | co | 13.007 | 0.710 | 13.340 | 1.062 |
| MLP | co2 | 4.417 | 0.900 | 4.810 | 1.507 |
| MLP_independent | co | 12.765 | 0.697 | 13.028 | 0.945 |
| MLP_independent | co2 | 4.517 | 0.920 | 4.920 | 1.376 |
| O_a1 | co | 8.647 | 0.473 | 8.443 | 0.853 |
| O_a1 | co2 | 4.488 | 0.914 | 4.872 | 1.173 |
| PCA16_Ridge | co | 15.655 | 0.855 | 14.255 | 1.094 |
| PCA16_Ridge | co2 | 4.801 | 0.977 | 5.323 | 1.239 |
| PLS4 | co | 16.045 | 0.876 | 14.482 | 1.090 |
| PLS4 | co2 | 4.813 | 0.980 | 5.354 | 1.187 |
| PR_0 | co | 8.467 | 0.463 | 8.440 | 0.808 |
| PR_0 | co2 | 5.254 | 1.062 | 5.742 | 2.502 |
| PR_05 | co | 8.013 | 0.438 | 7.977 | 0.762 |
| PR_05 | co2 | 5.182 | 1.047 | 5.573 | 2.524 |
| PR_1 | co | 8.040 | 0.439 | 8.010 | 0.723 |
| PR_1 | co2 | 5.530 | 1.117 | 5.747 | 2.553 |
| P_a001 | co | 8.365 | 0.455 | 8.507 | 1.144 |
| P_a001 | co2 | 3.858 | 0.781 | 3.935 | 1.609 |
| P_a1 | co | 8.467 | 0.463 | 8.440 | 0.808 |
| P_a1 | co2 | 5.254 | 1.062 | 5.742 | 2.502 |
| P_a10 | co | 14.845 | 0.811 | 12.038 | 1.090 |
| P_a10 | co2 | 4.924 | 1.002 | 5.422 | 1.264 |
| Phase2_F0 | co | 15.367 | 0.840 | 14.494 | 1.320 |
| Phase2_F0 | co2 | 4.649 | 0.947 | 5.135 | 1.166 |
| Phase2_F1_prior | co | 14.952 | 0.816 | 14.167 | 1.061 |
| Phase2_F1_prior | co2 | 5.187 | 1.056 | 5.607 | 1.667 |
| Phase2_F2 | co | 16.691 | 0.911 | 14.888 | 1.288 |
| Phase2_F2 | co2 | 4.691 | 0.955 | 5.178 | 1.165 |
| Phase2_F3_joint | co | 17.213 | 0.940 | 15.356 | 1.296 |
| Phase2_F3_joint | co2 | 4.684 | 0.954 | 5.130 | 1.157 |
| Phase2_F3_single | co | 17.677 | 0.965 | 15.826 | 1.289 |
| Phase2_F3_single | co2 | 4.723 | 0.962 | 5.224 | 1.214 |
| Phase2_H20 | co | 13.195 | 0.721 | 13.282 | 1.076 |
| Phase2_H20 | co2 | 4.831 | 0.982 | 5.289 | 1.608 |
| Phase2_H5 | co | 13.265 | 0.724 | 13.116 | 1.005 |
| Phase2_H5 | co2 | 4.912 | 0.999 | 5.380 | 1.673 |
| Phase2_H60 | co | 12.917 | 0.706 | 13.218 | 1.222 |
| Phase2_H60 | co2 | 4.692 | 0.954 | 4.852 | 2.006 |
| Poly_MLP | co | 13.463 | 0.735 | 13.598 | 1.026 |
| Poly_MLP | co2 | 4.606 | 0.938 | 5.105 | 1.521 |
| Process_MLP | co | 6.649 | 0.362 | 7.779 | 0.692 |
| Process_MLP | co2 | 2.243 | 0.455 | 2.472 | 0.753 |
| SVR_F | co | 7.537 | 0.411 | 8.282 | 0.655 |
| SVR_F | co2 | 3.220 | 0.655 | 3.867 | 1.001 |
| SVR_P | co | 7.022 | 0.382 | 7.951 | 0.817 |
| SVR_P | co2 | 2.521 | 0.510 | 2.514 | 1.189 |
| SVR_S | co | 13.816 | 0.755 | 14.365 | 1.173 |
| SVR_S | co2 | 4.852 | 0.988 | 5.410 | 1.635 |
| TCN20 | co | 11.410 | 0.624 | 12.651 | 1.092 |
| TCN20 | co2 | 4.075 | 0.831 | 4.586 | 1.592 |
| TCN5 | co | 11.922 | 0.651 | 12.521 | 1.012 |
| TCN5 | co2 | 4.212 | 0.859 | 4.632 | 1.441 |
| TJ_hist5_0.001 | co | 9.170 | 0.499 | 9.240 | 0.951 |
| TJ_hist5_0.001 | co2 | 3.698 | 0.751 | 3.892 | 1.048 |
| TJ_hist5_0.1 | co | 9.529 | 0.520 | 9.120 | 0.778 |
| TJ_hist5_0.1 | co2 | 4.321 | 0.879 | 4.670 | 1.239 |
| TJ_hist5_10.0 | co | 14.540 | 0.794 | 12.742 | 1.059 |
| TJ_hist5_10.0 | co2 | 4.699 | 0.957 | 5.201 | 1.186 |
| TJ_joint_0.001 | co | 8.858 | 0.482 | 8.820 | 0.941 |
| TJ_joint_0.001 | co2 | 3.683 | 0.747 | 3.959 | 1.059 |
| TJ_joint_0.1 | co | 9.995 | 0.545 | 9.567 | 0.832 |
| TJ_joint_0.1 | co2 | 4.467 | 0.909 | 4.903 | 1.111 |
| TJ_joint_10.0 | co | 15.626 | 0.853 | 13.075 | 1.103 |
| TJ_joint_10.0 | co2 | 4.802 | 0.978 | 5.326 | 1.228 |
| TO_a1 | co | 8.570 | 0.468 | 8.465 | 0.798 |
| TO_a1 | co2 | 4.419 | 0.899 | 4.743 | 1.132 |
| TR_0 | co | 9.994 | 0.545 | 9.310 | 0.901 |
| TR_0 | co2 | 4.545 | 0.925 | 4.899 | 1.170 |
| TR_05 | co | 9.239 | 0.504 | 8.782 | 0.829 |
| TR_05 | co2 | 4.237 | 0.862 | 4.606 | 1.063 |
| TR_1 | co | 9.298 | 0.507 | 9.014 | 0.772 |
| TR_1 | co2 | 4.226 | 0.860 | 4.572 | 1.210 |
| T_a001 | co | 8.554 | 0.466 | 8.512 | 0.967 |
| T_a001 | co2 | 3.816 | 0.774 | 3.923 | 1.111 |
| T_a1 | co | 9.994 | 0.545 | 9.310 | 0.901 |
| T_a1 | co2 | 4.545 | 0.925 | 4.899 | 1.170 |
| T_a10 | co | 16.159 | 0.882 | 12.868 | 1.133 |
| T_a10 | co2 | 4.856 | 0.989 | 5.322 | 1.268 |
| Wavelet_Ridge | co | 16.623 | 0.907 | 14.160 | 1.214 |
| Wavelet_Ridge | co2 | 4.814 | 0.980 | 5.333 | 1.204 |
| XGB_F | co | 5.830 | 0.319 | 7.201 | 0.595 |
| XGB_F | co2 | 2.031 | 0.413 | 2.060 | 0.711 |
| XGB_S | co | 14.347 | 0.784 | 14.039 | 1.195 |
| XGB_S | co2 | 4.508 | 0.918 | 4.803 | 1.294 |
| hist5_a1 | co | 13.096 | 0.715 | 12.693 | 0.989 |
| hist5_a1 | co2 | 4.536 | 0.923 | 4.972 | 1.362 |
| hist5_a10 | co | 16.048 | 0.876 | 14.163 | 1.162 |
| hist5_a10 | co2 | 4.710 | 0.959 | 5.191 | 1.189 |
| joint_a1 | co | 15.652 | 0.854 | 14.252 | 1.094 |
| joint_a1 | co2 | 4.799 | 0.977 | 5.322 | 1.240 |
| joint_a10 | co | 17.456 | 0.953 | 14.737 | 1.196 |
| joint_a10 | co2 | 4.816 | 0.981 | 5.316 | 1.230 |
| logshape_a1 | co | 16.346 | 0.892 | 14.697 | 1.106 |
| logshape_a1 | co2 | 4.857 | 0.989 | 5.369 | 1.273 |
| logshape_a10 | co | 17.672 | 0.965 | 14.894 | 1.211 |
| logshape_a10 | co2 | 4.790 | 0.975 | 5.295 | 1.210 |
| raw_a001 | co | 14.952 | 0.816 | 14.167 | 1.061 |
| raw_a001 | co2 | 5.036 | 1.025 | 5.502 | 1.667 |
| raw_a1 | co | 16.876 | 0.921 | 14.709 | 1.284 |
| raw_a1 | co2 | 4.805 | 0.978 | 5.330 | 1.181 |
| raw_a10 | co | 17.872 | 0.976 | 14.651 | 1.235 |
| raw_a10 | co2 | 4.816 | 0.981 | 5.289 | 1.241 |
| shape_a1 | co | 15.641 | 0.854 | 14.219 | 1.100 |
| shape_a1 | co2 | 4.841 | 0.986 | 5.369 | 1.267 |
| shape_a10 | co | 17.449 | 0.953 | 14.731 | 1.196 |
| shape_a10 | co2 | 4.818 | 0.981 | 5.317 | 1.232 |

Table 4. Adoption counts from training-inner decisions; opportunities are output-specific (two gases, three leads, ten folds), not additional independent heats. Zero-count families remain documented fixed controls.

| group | chosen | selected_outputs |
| --- | --- | --- |
| best | ET_F | 8 |
| best | L_P | 4 |
| best | Process_MLP | 32 |
| best | XGB_F | 16 |
| fusion | ET_F | 11 |
| fusion | Fusion_TCN20 | 1 |
| fusion | XGB_F | 48 |
| nonlinear | FFT_MLP | 8 |
| nonlinear | GRU20 | 26 |
| nonlinear | History_MLP | 7 |
| nonlinear | TCN20 | 19 |
| process | ET_P | 2 |
| process | L_P | 5 |
| process | Process_MLP | 53 |
| residual | L_R | 23 |
| residual | PR_05 | 7 |
| residual | PR_1 | 3 |
| residual | TR_05 | 21 |
| residual | TR_1 | 6 |
| spectral | FFT_MLP | 8 |
| spectral | GRU20 | 26 |
| spectral | History_MLP | 7 |
| spectral | TCN20 | 19 |
| temporal | GRU20 | 27 |
| temporal | History_MLP | 10 |
| temporal | TCN20 | 23 |
| temporal_fusion | Fusion_TCN20 | 60 |
| time | T_a001 | 60 |
| traditional | Phase2_H20 | 2 |
| traditional | Phase2_H60 | 27 |
| traditional | hist5_a1 | 31 |

采用或拒绝以该折内层标准化误差为准：未胜出的家族保留真实预测与失败证据，不能用外层最好结果追溯修改选择。每个气体保留传统光谱、非线性/时序与过程/融合候选；最终策略允许两气体及不同提前量使用不同家族。不能由融合绝对RMSE较低自动归因光谱，条件贡献在Phase5对匹配过程基线及输入消融单独验证。

## 交付与局限

每个神经拟合任务保存最佳Checkpoint、预处理buffers、训练/验证曲线、配置、训练及验证炉、种子、实际epoch、参数数与峰值显存；CPU同样保存配置、模型与样本外预测。位置及状态见audit，Checkpoint留在忽略的research/cache/continuous，不发布原始数据或大型权重。完成单位可恢复；若单位内部中断，仅重做该未完成单位，而非重训全部模型。

results含全部固定家族、策略、内层、逐炉与种子指标；被策略实际采用的Phase2模型重建为无原始数据的小型线性/历史系数，并检查与冻结预测一致。源报告、输入指纹、169个早期冻结文件及完整Phase2B冻结清单均验收，实际测试与检查数见audit。

限制：只有十炉；相同已探索数据的后续方法比较；神经超参数仅有限单组；早停六输出平均可能牺牲个别气体/提前量；64波段形态与2047通道CNN分属不同输入表达；部分纯光谱与过程家族竞争条件不同，不能混为同输入优劣；多重比较区间不作严格显著性结论。无论深度结果如何，继续Phase4的整体、分组与自适应组合，不因单个模型失败停止。
