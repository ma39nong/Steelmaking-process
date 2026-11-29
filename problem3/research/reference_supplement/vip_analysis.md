# 已有SIMPLS模型的VIP及跨炉稳定性

**本轮处置：新增解释性分析，有明确收益。** 复用Phase2十个外层训练折、CO与CO₂独立的20组SIMPLS投影；新增回归拟合0次、投影重建0次。贡献曲线显示重复出现的波长区域，并把两气体贡献差异与局部折间波动同时保留下来。

## 1 从已有模型到VIP

数据是原始光谱在共同2047点网格的同帧插值，零提前量、原始烟气目标、共同源支持。每个留出炉的投影仅来自其余九炉；维数直接继承原Stage A内层结果，正则继承Stage B零提前量结果。CO五折为4维、五折8维；CO₂一折4维、九折8维，没有重新挑选潜变量数。

已有数组保存SIMPLS从原标准化X直接得到正交得分的投影R，而不是NIPALS残差矩阵上的权重。令 $Z=(X-mu_T)/s_T, T=ZR, W_{i,n}=1/(|T|N_i)$，响应先按训练炉等权中心化。计算

\[
G=T^\mathsf TWT,\quad c=T^\mathsf TW(y-\bar y_T),\quad
SSY_a=\frac{c_a^2}{G_{aa}},\qquad
VIP_j=\sqrt{2047\,\frac{\sum_a SSY_aR_{ja}^2/\|R_a\|_2^2}{\sum_a SSY_a}}.
\]

这是单位总权重下的响应平方和解释量，乘同一常数不会改变VIP。原SIMPLS使G近似单位阵，因而各成分响应解释量可相加。VIP采用未正则化潜变量的响应解释，原Ridge惩罚只用于复核原模型系数，不被混入SSY定义。

该做法对应[MathWorks官方SIMPLS VIP示例](https://www.mathworks.com/help/stats/plsregress.html)：从原中心化输入形成得分的权重逐列归一化，以得分平方和与响应载荷平方加权。原实现以训练炉等权矩替代普通样本矩。VIP>1是经验参考，[Eigenvector说明](https://www.eigenvectordocs.com/index.php?title=Vip)也区分投影重要性与反复删变量；本轮不据VIP重新筛选预测特征。

## 2 复核与主要结果

重建系数与P206原保存系数的最大绝对差为1.48e-14，得分正交误差最大3.4e-12。每组VIP平方的通道均值均为1。全部中间量来自对应训练炉。

| 气体 | 折间排序相关中位数 | VIP>1集合Jaccard中位数 | 稳定连续区间 | 稳定通道 | 单折独有高值通道 | 与P206系数排序相关 |
|---|---|---|---|---|---|---|
| CO | 0.8574 | 0.5812 | 20 | 249 | 35 | 0.5235 |
| CO₂ | 0.9250 | 0.6742 | 14 | 183 | 420 | 0.4267 |

![VIP contribution](figures/vip_wavelength_contribution.png)

*Figure 2. Wavelength-wise VIP contribution and recurrence across ten overlapping training folds. Upper panels show the median and interquartile range; lower panels count folds with VIP greater than one. The dashed references are descriptive thresholds.*

十折的训练集彼此高度重叠，表中的45对相关/Jaccard用于描述稳定性，不作为45个独立实验。稳定区间在计算前定义为至少8/10折VIP>1、中位数>1，且连续至少5个共同网格通道。完整34个区间见[tables/vip_stable_intervals.csv](tables/vip_stable_intervals.csv)，逐波长曲线见[tables/vip_summary.csv](tables/vip_summary.csv)。

## 3 光谱规律与数学解释

CO在340.54–392.59 nm内呈多段重复贡献，并在587.48–591.82、764.35–772.35 nm形成连续区间；后两段全部10折超过1。CO₂在短波段呈更尖锐、分散的高值，在586.81–593.15与762.01–776.02 nm也有重复贡献。接近共同网格长波端，两气体均存在若干连续高于参考线的区段。

两气体既有共同区域，也有不同的贡献分布。中位VIP曲线的跨气体Spearman相关为0.2694，VIP>1中位集合的Jaccard为0.4355；CO独有285个通道，CO₂独有78个通道。这支持分别解释两气体的光谱映射。

与P206比较，VIP总结各潜变量对响应的加权贡献，绝对回归系数则描述所有成分相加后的净斜率；成分之间的抵消及Ridge收缩会使排序不同。因此，两种图互补，而不是互相替代。CO₂有420个通道仅在一个训练折VIP>1，说明“整体排序较稳定”与“每个局部高值都稳定”不是同一结论。完整20条逐折曲线均在数据表中保留。

## 4 对第三问写作的作用

本分析补上“光谱贡献分布怎样随气体和训练炉变化”的直接图证；可以作为后续正文/附录筛选时的解释图候选。原预测性能、Final身份与正式论文均未改变。VIP高值归属于本数据、本标准化和本PLS投影，不在本轮指定元素谱线或物理因果机制，也不等于新增预测精度收益。

来源：[原SIMPLS](../../phase2/src/probes.py)、[原贡献数组](../../phase2/results/pls_contributions.npz)、[原P206](../../phase2/figures/P206_pls_contribution.png)。本轮数据/代码指纹和逐折复核见[audit/vip_result.json](audit/vip_result.json)、[tables/vip_fold_audit.csv](tables/vip_fold_audit.csv)。
