# Spectral transfer analysis：光谱结构与可迁移信息

## 研究发现

亮度差异与跨炉误差有关，但整体亮度归一化并没有消除主要炉间结构：原始64波段的训练折间方差占比约0.350，相对谱形仍约0.336。固定同帧背景分解后，局部正残差只占约2.2%—3.6%的积分，炉间方差占比降至约0.179；相近工艺状态匹配还能进一步减小它的跨炉差异。另一方面，训练炉中稳定的局部谱—过程残差关联，在留出炉上符号保持率较低，提示“表征更稳定”与“烟气映射更稳定”需要分别检验。

## 1. 2047维到264维的逐项对应

原始谱按各自非均匀波长同帧线性插值，得到共同2047点。以共同区间的64个等宽物理波段积分均值m_b，以及全区间积分均值B，构造66维`z=[m_1/max(B,1),...,m_64/max(B,1),B,log(1+B)]`（本共同域B最低约522counts，分母保护未触发）。每波段宽约10.668nm；分母B依赖全部2047通道。波段数值采用边界插值与梯形积分，不是简单按列切片求均值。

264维为`[z(t), mean_left(z), std_left(z), slope_left(z)]`，各66维：索引0—65当前、66—131历史均值、132—197总体标准差、198—263历史OLS斜率。5帧窗口对应t−2秒至t；20帧对应t−9.5秒至t。变化率以真实0.5秒间隔计算。feature_264_mapping.csv列出全部264项，primitive_66_mapping.csv列出每个原语波长/公式，raw_channel_band_weights.csv给出共同网格2047×64积分权重；native_6B_band_weights.csv与native_6C_band_weights.csv进一步将重网格插值与积分复合，逐项映射回两套原始2047通道的物理波长及亮度权重，公式为W_native=W_common·R。

| scenario | family | feature | dimensions | history_frames | composition |
|---|---|---|---|---|---|
| spectral | Ridge | hist5 | 264 | 5 | 4 x 66 optical primitives |
| spectral | ExtraTrees | hist5 | 264 | 5 | 4 x 66 optical primitives |
| spectral | LightGBM | hist5 | 264 | 5 | 4 x 66 optical primitives |
| fusion | Ridge | fusion | 73 | 1 | 7 current process +66 current optical |
| fusion | ExtraTrees | fusion_hist | 271 | 20 | 7 current process +4 x66 optical primitives |
| fusion | LightGBM | fusion | 73 | 1 | 7 current process +66 current optical |

过程7维为时间三次幂、原始累计氧耗一次/二次幂、左2/10秒非负差分流量，除600/3500/10是固定数值尺度。融合输入不是所有模型统一264维。现有波段历史表征压缩了窄局部结构；Phase3全谱CNN已另作对照，因此本轮研究的是显式结构分解，而非首次使用全2047通道。

## 2. 同帧宽背景与局部正结构

定义`B_lambda = clip(Gaussian_sigma5(opening_61(S)),0,S)`，`P_lambda=S−B_lambda`。开运算和高斯仅沿同帧波长轴；61通道跨度约20.023nm，31/121通道为固定无标签敏感性对照。background+peak逐点严格重构原谱，二者非负。

采用这些算子的依据是[Scipy灰度开运算文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_opening.html)与[一维高斯文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html)：空间开运算削弱局部高极大值，随后平滑形成一个操作性宽包络。这里的背景/峰是明确计算尺度下的分量，尚未赋予元素谱线或热辐射参数归属；外部示意图片未参与算法或数据。

| heat | brightness_mean | peak_energy_fraction_mean | background_energy_fraction_mean |
|---|---|---|---|
| 6B03205 | 3837.975 | 0.033 | 0.967 |
| 6B03206 | 7294.317 | 0.022 | 0.978 |
| 6B03270 | 5349.198 | 0.022 | 0.978 |
| 6B03271 | 5956.542 | 0.022 | 0.978 |
| 6C02057 | 11696.466 | 0.027 | 0.973 |
| 6C02058 | 7007.514 | 0.036 | 0.964 |
| 6C02059 | 10896.561 | 0.027 | 0.973 |
| 6C02060 | 10723.711 | 0.028 | 0.972 |
| 6C02107 | 10384.759 | 0.029 | 0.971 |
| 6C02108 | 11178.843 | 0.026 | 0.974 |

平均亮度从约3,838到11,696counts，相差约3.05倍；局部残差的积分占比较小，但小能量比例本身不决定预测信息多少。31/61/121三种尺度的结果均保存，不根据烟气相关性选择最有利尺度。

## 3. 六类表征的炉间差异

分析raw64、亮度B/logB、相对shape64、background/B、peak/B、peak/(background+.01B)。最后一项用当前帧亮度的1%稳定分母，避免暗背景区比值爆炸。除raw/亮度外，各相对表达对纯乘性强度变化保持不变，合成缩放测试已通过。

每个外层只用九训练炉，按波段计算炉均值之间方差与炉内方差的比例，再按波段等权：

| representation | mean | minimum | maximum |
|---|---|---|---|
| background_shape64 | 0.340 | 0.321 | 0.353 |
| brightness | 0.240 | 0.175 | 0.274 |
| peak_background_ratio64 | 0.212 | 0.202 | 0.217 |
| peak_share64 | 0.179 | 0.157 | 0.188 |
| raw64 | 0.350 | 0.305 | 0.382 |
| shape64 | 0.336 | 0.317 | 0.349 |

相对谱形0.336接近原始0.350，表明炉间差异还包含谱形而非仅整体幅值。峰占比0.179、峰背景比0.212更低，提供了有价值的尺度解耦表征；背景相对形状仍为0.340，与原始谱形接近。

## 4. 在相近工艺状态下比较光谱

每个有向炉对，只用源炉当前时间/600和原始累计氧耗/3500的均值方差建立状态尺度；对目标每个已观测状态，在源炉库找到最近状态。将匹配谱差平方均值与源目标独立配对的谱差平方期望比较。没有以最终累计氧耗或最终炉长对齐。

| representation | median_matching_ratio | mean_matching_ratio | improved_pairs |
|---|---|---|---|
| raw64 | 0.916 | 0.917 | 70 |
| brightness | 0.914 | 0.913 | 68 |
| shape64 | 0.888 | 0.872 | 78 |
| background_shape64 | 0.901 | 0.880 | 73 |
| peak_share64 | 0.740 | 0.753 | 84 |
| peak_background_ratio64 | 0.823 | 0.823 | 86 |

峰占比的中位匹配比约0.740，峰背景比0.823，相比raw64约0.916，显示局部结构与当前工艺状态具有更强的一致性。该结果说明条件比较有价值，不等于局部结构已经可准确预测烟气。



同时按用户要求加入原始氧耗的左2秒/10秒差分，构成四维状态（时间、累计氧耗、两种差分），仍只用源炉尺度和冻结既有特征。结果为：

| representation | time_oxygen_median | with_flow_median | flow_better_pairs | pairs |
|---|---|---|---|---|
| raw64 | 0.916 | 0.906 | 49 | 90 |
| brightness | 0.914 | 0.891 | 49 | 90 |
| shape64 | 0.888 | 0.882 | 51 | 90 |
| background_shape64 | 0.901 | 0.893 | 55 | 90 |
| peak_share64 | 0.740 | 0.809 | 31 | 90 |
| peak_background_ratio64 | 0.823 | 0.882 | 28 | 90 |

增加供氧变化约束后，raw/亮度/背景匹配略有改善；局部峰占比的中位比从0.740变为0.809，只有31/90对改善，峰背景比只有28/90对改善。状态变量增多改变了最近邻关系，对局部结构并非单调有利。后续条件化方案应在训练内比较两维与四维状态，而不是默认纳入全部差分。此敏感性不改变原先登记的训练特征选择规则。

## 5. 训练稳定关联能否迁移到留出炉

为直接检查工艺之外的关系，用冻结LightGBM过程模型的整炉OOF残差`r_g=y_g−f_P`。每个外层九训练炉中，训练炉h的过程预测由另外八炉得到，留出炉则由九炉得到。谱特征按当前时间/累计氧耗，从其他训练炉32个最近工艺状态取均值并作差，消除一部分状态均值变化；所有参考库与状态尺度均排除外层目标。

训练规则固定为：九炉Spearman符号一致至少7/9、|中位rho|≥.15，每表征每气体最多5项，按|中位rho|×一致率排序。留出炉只检查固定选择的关联。共十个外层，因相邻波段相关，表中是特征—折计数，独立单位仍为十炉。

| representation | gas | eligible_features | selected_features | heldout_sign_consistent | heldout_median_abs_rho |
|---|---|---|---|---|---|
| background_shape64 | co | 79 | 21 | 6 | 0.190 |
| background_shape64 | co2 | 167 | 39 | 23 | 0.165 |
| brightness | co | 2 | 2 | 0 | 0.217 |
| brightness | co2 | 0 | 0 | 0 | nan |
| peak_background_ratio64 | co | 19 | 14 | 3 | 0.051 |
| peak_background_ratio64 | co2 | 62 | 30 | 18 | 0.103 |
| peak_share64 | co | 16 | 16 | 3 | 0.122 |
| peak_share64 | co2 | 80 | 27 | 13 | 0.051 |
| raw64 | co | 97 | 32 | 17 | 0.199 |
| raw64 | co2 | 67 | 24 | 15 | 0.069 |
| shape64 | co | 74 | 22 | 5 | 0.111 |
| shape64 | co2 | 169 | 39 | 21 | 0.190 |

对CO，相对谱形5/22、背景6/21、峰占比3/16、峰背景比3/14保持训练符号；CO₂相应21/39、23/39、13/27、18/30。raw64的CO为17/32、CO₂15/24。部分外层能提取关联，但没有形成大多数折都支持的统一局部峰映射。因而本轮不据某一个看起来漂亮的谱峰直接指定新输入。

## 结论

最明确的表征发现有两点：亮度归一化不足以消除谱形域差异；工艺状态匹配有助于对齐局部谱结构。当前局部峰表征的跨炉烟气关联仍依赖炉次，下一步应先检验域/工艺条件化，而不是直接将峰背景比视为已确定的优胜特征。

数值与映射：expert_input_mapping、feature_264_mapping、raw_channel_band_weights、spectral_components、spectral_profiles、spectral_between_heat_fraction、spectral_stability_summary及spectral_conditional_associations；图3/5。谱分解数组保存在忽略缓存phase6，audit/spectral_cache.json记录路径和SHA。


## 研究口径

本阶段仅复用c060c72冻结数据、预测和Checkpoint，新预测模型拟合数为0。主任务仍为同一11,799源时刻、0/15/30秒、原始CO/CO₂流量m³/s。3,240条记录是有向迁移单元，不是3,240个独立炉次。统计推断以十炉为基本单位，本报告的边相关、固定效应R²和特征折计数均为描述性诊断。诊断结果用于解释和提出下一步对照，不改写原Final的泛化成绩。

所有输入尺度和参考库来自源炉或外层九个训练炉。目标炉标准差只作为评价分母，不进入预处理或未来模型。谱内归一化只用当前帧；阶段边界取其他九炉当前时间的等权四分位，不用测试炉最终时长/氧量。只在训练九炉选择关联特征，外层观测用于检验已经选定的符号。
