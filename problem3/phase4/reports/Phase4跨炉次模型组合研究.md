# Phase 4：分炉专家、分组与自适应模型组合

## 结论口径

本阶段完整完成单炉专家、整体等权、可靠性、真实分组模型、动态工况权重、全局局部协同及有限异构组合。**与时间基线相比误差降低，不自动等于专家组合优于全局，也不自动等于光谱有效。** 下列直接配对表以相同输入条件的全局模型为参照，所有十炉均保留。最终策略来自每折训练内层，而非外层表中最优的一行。

## 数学机制与严格训练边界

纯光谱和过程可用融合分别建模；每个场景三种适合单炉数据量的固定家族：Ridge、ExtraTrees、LightGBM。单炉专家只拟合自身约千级样本，不用全十炉编码器预训练。固定家族分别给出十个独立模型及10×10迁移矩阵；对角线N/A，非对角才是跨炉预测。六个输出为两气体×0/15/30秒，目标及源时间完全一致。

外层训练九炉/测试一炉，内层训练八炉/验证一炉。每个内层八炉上下文还通过内部七炉LOHO选择全局家族。因此权重、组别、家族选择都不见该内层验证炉。共110个独立上下文（55个训练集合×两场景），每个都重建自己的可靠性和分组。完整十炉迁移矩阵在正式组合之后才生成，正式参数只用当前训练子矩阵，独立验收重新核对这一点。

设训练上下文T的全局目标标准差为s_g，专家k在其他训练炉的可靠性为 `e_kg = mean_(j in T\{k}) RMSE(f_k,j)/s_g`。单炉专家家族按训练内非对角迁移均值选择；全局家族按上下文内部LOHO单独选择，允许两气体及不同提前量各用不同家族。

C0全局：全部当前训练炉统一拟合。C2等权：`sum_k f_k/K`。C3可靠性：`w_k=softmax(-e_k/T)`，T=.3/1/3。C4分组：训练炉光谱/工况状态均值与标准差经训练等权尺度后KMeans（2/3组），少于两炉的组并入最近组；无法维持多组则明确退化整体。每组在成员炉重新训练模型，分别比较当前状态硬组选择和softmax距离软组合，不是把等权专家换个名字。

C5动态：每个训练专家取三段训练轨迹的状态均值作锚点，当前可见状态到该专家最近锚点的标准化欧氏均方距离为d_k(t)。距离权重为`softmax(-d/T)`，可靠性联合权重为`softmax(-(d+e)/T)`；另比较T1、EMA.2的严格左侧平滑。纯光谱路由只看谱形和亮度；融合路由才加入当前因果工艺状态。训练完整记录可用于原型，测试炉全程均值、最终时长/氧耗或未来帧不参与。

C6全局局部：`(1-alpha)f_global + alpha sum_k w_k f_k`，alpha=.25/.5/1，C0提供alpha0。若当前距离超过训练跨炉最近锚点距离的99%分位，则alpha回退0。该距离是工程分布外分数，不是校准置信概率。

异构组合以训练内OOF预测为依据：三家族全局等权及非负、和为1的约束Stacking；双维度候选先将各算法的单炉专家等权，再按算法凸组合。元模型训练样本的每个预测都来自未使用该目标炉的基础模型/专家，不使用自身拟合值。只有训练OOF凸组合相对最佳单算法RMSE改善超过1%才激活，阈值预先固定；否则返回全局。它不是神经Router，也不冒充R08原MoLE复现。

R08提供专家凸组合思路，R09提供局部工况适应动机；本轮为独立实现，没有未知贝叶斯细节或已测烟气在线反馈。动态距离组合未在内层选择中胜出，不再追加神经门控复杂度；这不省略已完成的动态候选验证。

## 固定零提前量对比

Table 1. Every declared ensemble at zero lead. Raw gas RMSE uses m³/s; paired gains here use matched time baselines and must not be misread as gains from combining experts.

| candidate | gas | macro_rmse | macro_nrmse | macro_gain_percent | worst_nrmse |
| --- | --- | --- | --- | --- | --- |
| fusion__algorithm_equal | co | 6.374 | 0.348 | 22.813 | 0.587 |
| fusion__algorithm_equal | co2 | 2.493 | 0.504 | 38.199 | 1.260 |
| fusion__algorithm_stack | co | 6.235 | 0.340 | 24.938 | 0.587 |
| fusion__algorithm_stack | co2 | 2.295 | 0.465 | 42.148 | 0.922 |
| fusion__blend_0.25 | co | 6.377 | 0.348 | 23.137 | 0.603 |
| fusion__blend_0.25 | co2 | 2.273 | 0.460 | 42.725 | 0.949 |
| fusion__blend_0.5 | co | 6.402 | 0.349 | 23.225 | 0.657 |
| fusion__blend_0.5 | co2 | 2.293 | 0.464 | 42.314 | 1.000 |
| fusion__blend_1.0 | co | 6.761 | 0.368 | 18.778 | 0.770 |
| fusion__blend_1.0 | co2 | 2.452 | 0.496 | 38.247 | 1.113 |
| fusion__distance_0.3 | co | 6.917 | 0.376 | 14.545 | 0.784 |
| fusion__distance_0.3 | co2 | 2.474 | 0.500 | 37.317 | 1.110 |
| fusion__distance_1.0 | co | 6.783 | 0.369 | 18.171 | 0.772 |
| fusion__distance_1.0 | co2 | 2.472 | 0.500 | 37.569 | 1.111 |
| fusion__distance_3.0 | co | 6.689 | 0.364 | 21.296 | 0.759 |
| fusion__distance_3.0 | co2 | 2.495 | 0.505 | 37.031 | 1.113 |
| fusion__dual_stack | co | 6.477 | 0.354 | 22.123 | 0.601 |
| fusion__dual_stack | co2 | 2.295 | 0.465 | 41.977 | 0.903 |
| fusion__equal | co | 6.711 | 0.366 | 21.680 | 0.749 |
| fusion__equal | co2 | 2.543 | 0.515 | 35.705 | 1.113 |
| fusion__global | co | 6.457 | 0.352 | 21.414 | 0.587 |
| fusion__global | co2 | 2.295 | 0.465 | 41.977 | 0.903 |
| fusion__group_hard_2 | co | 7.565 | 0.412 | 6.922 | 0.851 |
| fusion__group_hard_2 | co2 | 2.450 | 0.496 | 38.196 | 0.971 |
| fusion__group_hard_3 | co | 7.621 | 0.415 | 6.121 | 0.886 |
| fusion__group_hard_3 | co2 | 2.483 | 0.502 | 37.044 | 0.995 |
| fusion__group_soft_2 | co | 7.019 | 0.382 | 13.398 | 0.735 |
| fusion__group_soft_2 | co2 | 2.281 | 0.462 | 41.828 | 0.811 |
| fusion__group_soft_3 | co | 7.157 | 0.389 | 13.064 | 0.874 |
| fusion__group_soft_3 | co2 | 2.331 | 0.472 | 41.287 | 0.926 |
| fusion__hybrid_0.3 | co | 6.954 | 0.378 | 14.370 | 0.786 |
| fusion__hybrid_0.3 | co2 | 2.468 | 0.499 | 37.689 | 1.122 |
| fusion__hybrid_1.0 | co | 6.795 | 0.370 | 18.048 | 0.772 |
| fusion__hybrid_1.0 | co2 | 2.457 | 0.497 | 38.097 | 1.113 |
| fusion__hybrid_3.0 | co | 6.693 | 0.365 | 21.211 | 0.759 |
| fusion__hybrid_3.0 | co2 | 2.481 | 0.502 | 37.437 | 1.113 |
| fusion__hybrid_ema | co | 6.687 | 0.364 | 20.195 | 0.772 |
| fusion__hybrid_ema | co2 | 2.432 | 0.492 | 38.780 | 1.110 |
| fusion__process_baseline | co | 6.493 | 0.354 | 20.705 | 0.631 |
| fusion__process_baseline | co2 | 2.250 | 0.456 | 42.233 | 0.793 |
| fusion__reliability_0.3 | co | 6.769 | 0.369 | 20.528 | 0.750 |
| fusion__reliability_0.3 | co2 | 2.456 | 0.497 | 38.291 | 1.117 |
| fusion__reliability_1.0 | co | 6.725 | 0.366 | 21.361 | 0.749 |
| fusion__reliability_1.0 | co2 | 2.492 | 0.504 | 37.209 | 1.114 |
| fusion__reliability_3.0 | co | 6.715 | 0.366 | 21.578 | 0.749 |
| fusion__reliability_3.0 | co2 | 2.522 | 0.510 | 36.322 | 1.113 |
| fusion__selected | co | 6.348 | 0.346 | 23.952 | 0.603 |
| fusion__selected | co2 | 2.285 | 0.462 | 42.450 | 0.949 |
| fusion__time_baseline | co | 8.554 | 0.466 | 0.000 | 0.967 |
| fusion__time_baseline | co2 | 3.816 | 0.774 | 0.000 | 1.111 |
| spectral__algorithm_equal | co | 12.199 | 0.667 | -63.442 | 1.048 |
| spectral__algorithm_equal | co2 | 4.205 | 0.857 | -11.808 | 1.316 |
| spectral__algorithm_stack | co | 12.342 | 0.675 | -64.907 | 1.049 |
| spectral__algorithm_stack | co2 | 4.253 | 0.866 | -13.087 | 1.316 |
| spectral__blend_0.25 | co | 13.005 | 0.711 | -75.275 | 1.166 |
| spectral__blend_0.25 | co2 | 4.206 | 0.857 | -12.096 | 1.293 |
| spectral__blend_0.5 | co | 13.495 | 0.738 | -81.415 | 1.222 |
| spectral__blend_0.5 | co2 | 4.338 | 0.884 | -16.122 | 1.279 |
| spectral__blend_1.0 | co | 15.523 | 0.849 | -108.699 | 1.364 |
| spectral__blend_1.0 | co2 | 4.911 | 1.002 | -32.600 | 1.444 |
| spectral__distance_0.3 | co | 15.002 | 0.820 | -103.786 | 1.290 |
| spectral__distance_0.3 | co2 | 4.791 | 0.977 | -28.932 | 1.356 |
| spectral__distance_1.0 | co | 15.469 | 0.846 | -108.235 | 1.375 |
| spectral__distance_1.0 | co2 | 4.953 | 1.010 | -33.057 | 1.501 |
| spectral__distance_3.0 | co | 15.851 | 0.867 | -113.300 | 1.416 |
| spectral__distance_3.0 | co2 | 5.058 | 1.032 | -35.866 | 1.593 |
| spectral__dual_stack | co | 14.561 | 0.797 | -96.375 | 1.418 |
| spectral__dual_stack | co2 | 4.537 | 0.925 | -20.906 | 1.591 |
| spectral__equal | co | 16.175 | 0.885 | -118.017 | 1.440 |
| spectral__equal | co2 | 5.148 | 1.051 | -38.299 | 1.636 |
| spectral__global | co | 12.915 | 0.706 | -74.806 | 1.123 |
| spectral__global | co2 | 4.203 | 0.856 | -11.582 | 1.316 |
| spectral__group_hard_2 | co | 13.956 | 0.763 | -90.256 | 1.165 |
| spectral__group_hard_2 | co2 | 4.599 | 0.936 | -24.630 | 1.238 |
| spectral__group_hard_3 | co | 15.349 | 0.838 | -111.507 | 1.209 |
| spectral__group_hard_3 | co2 | 5.048 | 1.028 | -37.685 | 1.420 |
| spectral__group_soft_2 | co | 13.258 | 0.725 | -79.427 | 1.297 |
| spectral__group_soft_2 | co2 | 4.508 | 0.918 | -21.140 | 1.279 |
| spectral__group_soft_3 | co | 13.458 | 0.735 | -83.607 | 1.156 |
| spectral__group_soft_3 | co2 | 4.534 | 0.924 | -22.247 | 1.279 |
| spectral__hybrid_0.3 | co | 15.277 | 0.835 | -107.131 | 1.316 |
| spectral__hybrid_0.3 | co2 | 4.783 | 0.974 | -30.113 | 1.277 |
| spectral__hybrid_1.0 | co | 15.569 | 0.851 | -109.478 | 1.364 |
| spectral__hybrid_1.0 | co2 | 4.915 | 1.002 | -32.712 | 1.444 |
| spectral__hybrid_3.0 | co | 15.880 | 0.868 | -113.652 | 1.412 |
| spectral__hybrid_3.0 | co2 | 5.040 | 1.028 | -35.643 | 1.571 |
| spectral__hybrid_ema | co | 15.470 | 0.846 | -107.846 | 1.361 |
| spectral__hybrid_ema | co2 | 4.898 | 0.999 | -32.289 | 1.438 |
| spectral__process_baseline | co | 6.493 | 0.354 | 20.705 | 0.631 |
| spectral__process_baseline | co2 | 2.250 | 0.456 | 42.233 | 0.793 |
| spectral__reliability_0.3 | co | 16.339 | 0.893 | -120.087 | 1.404 |
| spectral__reliability_0.3 | co2 | 4.982 | 1.015 | -35.945 | 1.425 |
| spectral__reliability_1.0 | co | 16.237 | 0.888 | -118.770 | 1.429 |
| spectral__reliability_1.0 | co2 | 5.089 | 1.038 | -37.472 | 1.568 |
| spectral__reliability_3.0 | co | 16.197 | 0.886 | -118.281 | 1.436 |
| spectral__reliability_3.0 | co2 | 5.127 | 1.046 | -38.001 | 1.613 |
| spectral__selected | co | 12.199 | 0.667 | -63.442 | 1.048 |
| spectral__selected | co2 | 4.240 | 0.864 | -12.580 | 1.316 |
| spectral__time_baseline | co | 8.554 | 0.466 | 0.000 | 0.967 |
| spectral__time_baseline | co2 | 3.816 | 0.774 | 0.000 | 1.111 |

## 组合机制相对全局的直接增益

Table 2. Paired improvements over the same-scope global model, at zero lead. Intervals resample ten complete heats, not timestamps.

| candidate | gas | mean_gain_percent | ci_low | ci_high | positive_heats | worst_gain_percent |
| --- | --- | --- | --- | --- | --- | --- |
| spectral__algorithm_equal | co | 4.315 | 0.741 | 8.654 | 7 | -2.883 |
| spectral__algorithm_equal | co2 | -0.138 | -2.363 | 1.961 | 5 | -7.082 |
| spectral__algorithm_stack | co | 3.035 | -0.861 | 7.508 | 6 | -5.129 |
| spectral__algorithm_stack | co2 | -1.167 | -4.035 | 1.065 | 3 | -11.149 |
| spectral__blend_0.25 | co | -0.930 | -3.085 | 1.656 | 3 | -4.906 |
| spectral__blend_0.25 | co2 | -0.316 | -2.331 | 1.939 | 4 | -4.068 |
| spectral__blend_0.5 | co | -5.020 | -8.356 | -0.616 | 2 | -10.814 |
| spectral__blend_0.5 | co2 | -3.735 | -7.562 | 0.704 | 3 | -11.680 |
| spectral__blend_1.0 | co | -21.327 | -26.467 | -16.026 | 0 | -31.684 |
| spectral__blend_1.0 | co2 | -18.007 | -28.105 | -6.796 | 3 | -44.272 |
| spectral__distance_0.3 | co | -16.761 | -21.416 | -12.368 | 0 | -27.759 |
| spectral__distance_0.3 | co2 | -15.251 | -23.333 | -6.543 | 3 | -34.973 |
| spectral__distance_1.0 | co | -20.655 | -25.249 | -15.909 | 0 | -30.192 |
| spectral__distance_1.0 | co2 | -18.096 | -29.497 | -6.589 | 3 | -53.296 |
| spectral__distance_3.0 | co | -23.640 | -30.192 | -17.464 | 0 | -44.477 |
| spectral__distance_3.0 | co2 | -20.043 | -33.353 | -7.928 | 1 | -59.220 |
| spectral__dual_stack | co | -12.779 | -19.413 | -6.084 | 0 | -27.829 |
| spectral__dual_stack | co2 | -7.304 | -17.051 | 0.000 | 0 | -48.625 |
| spectral__equal | co | -26.077 | -33.892 | -19.296 | 0 | -54.462 |
| spectral__equal | co2 | -21.923 | -34.826 | -8.779 | 1 | -62.055 |
| spectral__global | co | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| spectral__global | co2 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| spectral__group_hard_2 | co | -8.345 | -10.900 | -5.923 | 0 | -15.313 |
| spectral__group_hard_2 | co2 | -12.705 | -22.765 | -3.514 | 2 | -41.417 |
| spectral__group_hard_3 | co | -23.434 | -35.315 | -12.700 | 0 | -56.213 |
| spectral__group_hard_3 | co2 | -24.594 | -38.291 | -10.348 | 2 | -56.734 |
| spectral__group_soft_2 | co | -2.387 | -7.441 | 3.217 | 3 | -15.527 |
| spectral__group_soft_2 | co2 | -8.886 | -15.514 | -2.418 | 3 | -28.304 |
| spectral__group_soft_3 | co | -6.484 | -13.677 | 1.072 | 3 | -22.700 |
| spectral__group_soft_3 | co2 | -10.258 | -18.416 | -2.737 | 4 | -32.590 |
| spectral__hybrid_0.3 | co | -19.321 | -24.281 | -14.664 | 0 | -31.562 |
| spectral__hybrid_0.3 | co2 | -16.850 | -26.942 | -6.438 | 2 | -38.640 |
| spectral__hybrid_1.0 | co | -21.697 | -26.838 | -16.297 | 0 | -32.313 |
| spectral__hybrid_1.0 | co2 | -18.103 | -28.708 | -6.827 | 3 | -44.274 |
| spectral__hybrid_3.0 | co | -23.966 | -30.596 | -17.948 | 0 | -45.193 |
| spectral__hybrid_3.0 | co2 | -19.989 | -32.692 | -7.157 | 1 | -56.132 |
| spectral__hybrid_ema | co | -21.010 | -26.336 | -15.300 | 0 | -32.552 |
| spectral__hybrid_ema | co2 | -17.732 | -27.984 | -6.421 | 3 | -44.364 |
| spectral__process_baseline | co | 46.218 | 33.733 | 58.318 | 10 | 8.767 |
| spectral__process_baseline | co2 | 44.314 | 26.688 | 57.143 | 9 | -23.184 |
| spectral__reliability_0.3 | co | -28.323 | -37.969 | -20.294 | 0 | -59.009 |
| spectral__reliability_0.3 | co2 | -21.242 | -33.032 | -7.257 | 3 | -43.844 |
| spectral__reliability_1.0 | co | -26.870 | -35.240 | -19.820 | 0 | -56.183 |
| spectral__reliability_1.0 | co2 | -21.674 | -33.805 | -8.871 | 2 | -53.061 |
| spectral__reliability_3.0 | co | -26.353 | -34.465 | -19.874 | 0 | -55.073 |
| spectral__reliability_3.0 | co2 | -21.825 | -35.003 | -8.961 | 1 | -59.000 |
| spectral__selected | co | 4.315 | 0.660 | 8.558 | 7 | -2.883 |
| spectral__selected | co2 | -0.643 | -3.102 | 1.719 | 3 | -7.943 |
| spectral__time_baseline | co | 28.084 | 1.703 | 47.461 | 9 | -70.937 |
| spectral__time_baseline | co2 | 4.472 | -16.504 | 18.394 | 8 | -78.107 |
| fusion__algorithm_equal | co | 1.835 | -3.435 | 8.100 | 4 | -10.401 |
| fusion__algorithm_equal | co2 | -4.965 | -12.885 | 0.000 | 0 | -39.600 |
| fusion__algorithm_stack | co | 4.573 | 1.399 | 8.057 | 6 | -2.947 |
| fusion__algorithm_stack | co2 | 0.406 | -0.643 | 1.862 | 1 | -2.144 |
| fusion__blend_0.25 | co | 2.013 | -0.841 | 4.004 | 9 | -9.572 |
| fusion__blend_0.25 | co2 | 1.462 | -0.617 | 3.412 | 7 | -5.102 |
| fusion__blend_0.5 | co | 2.097 | -3.747 | 6.149 | 8 | -19.475 |
| fusion__blend_0.5 | co2 | 0.600 | -3.512 | 4.912 | 5 | -10.743 |
| fusion__blend_1.0 | co | -3.309 | -15.742 | 6.069 | 7 | -39.991 |
| fusion__blend_1.0 | co2 | -7.553 | -16.295 | 1.589 | 3 | -29.851 |
| fusion__distance_0.3 | co | -7.647 | -25.441 | 5.737 | 6 | -68.629 |
| fusion__distance_0.3 | co2 | -9.384 | -17.190 | -0.800 | 2 | -24.939 |
| fusion__distance_1.0 | co | -3.930 | -16.564 | 6.044 | 7 | -40.248 |
| fusion__distance_1.0 | co2 | -9.098 | -18.771 | 0.429 | 4 | -30.580 |
| fusion__distance_3.0 | co | -1.147 | -10.610 | 4.954 | 6 | -37.955 |
| fusion__distance_3.0 | co2 | -10.389 | -21.159 | 0.232 | 3 | -41.224 |
| fusion__dual_stack | co | 0.863 | -6.600 | 6.444 | 6 | -26.056 |
| fusion__dual_stack | co2 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| fusion__equal | co | -1.179 | -10.549 | 5.578 | 6 | -36.080 |
| fusion__equal | co2 | -13.104 | -25.433 | -1.339 | 2 | -48.415 |
| fusion__global | co | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| fusion__global | co2 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| fusion__group_hard_2 | co | -17.184 | -35.463 | -2.921 | 1 | -87.047 |
| fusion__group_hard_2 | co2 | -6.673 | -14.853 | -0.525 | 2 | -40.615 |
| fusion__group_hard_3 | co | -18.141 | -39.022 | -2.043 | 3 | -87.047 |
| fusion__group_hard_3 | co2 | -9.418 | -18.313 | -1.567 | 2 | -40.615 |
| fusion__group_soft_2 | co | -9.059 | -26.096 | 3.509 | 4 | -71.238 |
| fusion__group_soft_2 | co2 | -0.559 | -10.021 | 6.783 | 6 | -33.057 |
| fusion__group_soft_3 | co | -9.517 | -28.973 | 6.166 | 5 | -71.238 |
| fusion__group_soft_3 | co2 | -0.681 | -9.618 | 7.251 | 4 | -33.057 |
| fusion__hybrid_0.3 | co | -7.854 | -25.284 | 5.165 | 7 | -67.344 |
| fusion__hybrid_0.3 | co2 | -8.274 | -15.731 | 0.756 | 3 | -24.318 |
| fusion__hybrid_1.0 | co | -4.081 | -15.797 | 5.619 | 6 | -40.332 |
| fusion__hybrid_1.0 | co2 | -7.822 | -16.740 | 1.114 | 3 | -29.899 |
| fusion__hybrid_3.0 | co | -1.248 | -9.942 | 4.582 | 6 | -37.969 |
| fusion__hybrid_3.0 | co2 | -9.483 | -20.200 | 0.713 | 4 | -40.245 |
| fusion__hybrid_ema | co | -1.704 | -13.116 | 6.707 | 8 | -40.253 |
| fusion__hybrid_ema | co2 | -6.624 | -16.071 | 2.522 | 3 | -29.722 |
| fusion__process_baseline | co | -0.863 | -8.476 | 6.393 | 5 | -27.767 |
| fusion__process_baseline | co2 | 0.130 | -7.027 | 5.807 | 6 | -25.401 |
| fusion__reliability_0.3 | co | -2.582 | -10.990 | 3.826 | 5 | -36.234 |
| fusion__reliability_0.3 | co2 | -7.354 | -19.336 | 3.998 | 5 | -42.152 |
| fusion__reliability_1.0 | co | -1.550 | -10.546 | 5.039 | 5 | -36.094 |
| fusion__reliability_1.0 | co2 | -9.850 | -21.177 | 1.167 | 4 | -44.667 |
| fusion__reliability_3.0 | co | -1.296 | -10.735 | 5.501 | 6 | -36.081 |
| fusion__reliability_3.0 | co2 | -11.782 | -23.721 | -0.644 | 3 | -46.887 |
| fusion__selected | co | 3.240 | -0.656 | 7.106 | 7 | -9.572 |
| fusion__selected | co2 | 0.887 | -1.550 | 3.535 | 5 | -5.102 |
| fusion__time_baseline | co | -31.229 | -45.102 | -16.993 | 1 | -75.687 |
| fusion__time_baseline | co2 | -83.599 | -113.950 | -55.652 | 0 | -194.217 |

纯光谱单炉等权整体弱于统一模型；动态距离加权虽有时优于等权，仍未消除与强时间趋势的差距。过程可用场景等权也不普遍胜过全局。分组在部分气体/炉次改善，不是统一增益；全局局部小权重及异构组合在部分CO任务更有竞争力。是否形成稳定收益须看上表炉级区间，不能将外层最优的固定算法Stacking直接换成最终选择器。

## 真实选择与分组情况

Table 3. Training-inner strategy counts (two gases, three leads, ten folds per input scenario).

| scenario | chosen | selected_outputs |
| --- | --- | --- |
| fusion | algorithm_equal | 11 |
| fusion | algorithm_stack | 12 |
| fusion | blend_0.25 | 18 |
| fusion | blend_0.5 | 3 |
| fusion | global | 5 |
| fusion | group_soft_2 | 11 |
| spectral | algorithm_equal | 50 |
| spectral | blend_0.25 | 1 |
| spectral | global | 7 |
| spectral | group_soft_2 | 2 |

Table 4. Requested and actual group counts after minimum-size merging; a single group is an explicit fallback.

| scenario | train_heats | requested | actual | contexts |
| --- | --- | --- | --- | --- |
| fusion | 8 | 2 | 2 | 45 |
| fusion | 8 | 3 | 2 | 20 |
| fusion | 8 | 3 | 3 | 25 |
| fusion | 9 | 2 | 2 | 10 |
| fusion | 9 | 3 | 2 | 2 |
| fusion | 9 | 3 | 3 | 8 |
| spectral | 8 | 2 | 2 | 45 |
| spectral | 8 | 3 | 2 | 19 |
| spectral | 8 | 3 | 3 | 26 |
| spectral | 9 | 2 | 2 | 10 |
| spectral | 9 | 3 | 2 | 2 |
| spectral | 9 | 3 | 3 | 8 |

所有单炉固定模型、全局与组模型及上下文参数保留，模型Checkpoint位于外部缓存；训练集合、三段锚点、尺度、可靠性、组成员及路径在audit/context_manifest.json及每炉context.json。动态权重、源专家输出与全局家族输出在routing NPZ，可重新核对组合。selected_local_weights只表示局部贡献（全局/组贡献另列），它本身不是要求和为1的完整专家权重；真正C2/C3/C5/组权重均验收非负归一。

迁移CSV包含所有固定家族、两个气体、三个提前量、全部非对角；NRMSE使用源训练炉尺度，误差本身仍为物理单位。完整矩阵仅诊断，不能用于重新选择外层专家。失败炉、异常工况与不稳定专家全部保留，没有按测试误差删专家。正式权重已通过训练子矩阵独立重算，分组训练范围和OOF元模型范围也验收。

## 复现与局限

`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 ~/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase4.src.run`；任务按精确训练集合与场景保存，可恢复。四CPU进程，每个两线程；跨进程相同CPU模型用文件锁防止重复写入。110个上下文无需重复训练已存在的相同基础模型。数值检查`src/validate.py`，单元/真实检查结果见audit。

只有十个独立炉次，数据早已探索；多候选区间是描述性，不作强因果或独立新数据声称。三段锚点和标准化欧氏距离是有限工程候选，不是真实物理阶段识别；全局与局部并非必然互补。按真实结果保留简单方法，继续Phase5最终选择、消融、鲁棒性及逐帧回放，不新增架构搜索。
