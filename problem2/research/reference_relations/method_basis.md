# 参考方案2.1、2.2的方法依据及必要修正

本文件是理论补充建议，不修改正式论文，不开展替代信号处理算法实验。

累计耗氧量满足 O(t)=O(0)+∫q(s)ds；在计量口径不重置且供氧流量非负的区间，O非递减。单调性来自累计量的物理定义，不能推导瞬时流量恒定。原始记录的重复值是保持/量化现象的线索，不是独立已知的设备刷新记录。逐炉单调性见results/data_audit.csv。

PCHIP用分段三次Hermite多项式连接保留节点，是C1连续插值。相邻割线斜率异号或为零时设置内点导数为零；同号时采用加权调和平均：若区间长度为h，w1=2h_k+h_(k-1)，w2=h_k+2h_(k-1)，则(w1+w2)/d_k=w1/δ_(k-1)+w2/δ_k。端点使用单侧规则。它保留输入数据单调性、抑制普通三次样条的过冲，并不把不单调的原始数据自动变成单调数据，也不保证设备真实动态已恢复。实际使用SciPy PchipInterpolator，其内点规则文献为Fritsch–Butland；不将参考图所称Fritsch–Carlson当作当前库的精确算法名称。

来源：[SciPy PchipInterpolator及算法参考](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)。

直接差分会放大高频测量误差。以中心差分为例，若两端误差独立、方差σ²，则误差导数方差为σ²/(2Δt²)；实际误差相关时需加入协方差项。正式SG31以31点三次局部多项式拟合后计算该多项式的一阶导数，而不是先生成平滑序列再套一次中心差分。Δt=0.5秒时窗支撑跨度15秒，使用中心点两侧信息，是离线流量估计；不能把半窗7.5秒当作固定测量延迟。短时保留与噪声抑制权衡见既有signal_fidelity报告，本轮不重做该实验。

来源：[SciPy savgol_filter的导数及采样间距定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html)。

气体原始列虽以“浓度”命名，但题设单位m³/s，因此本文解释为瞬时体积流率c_j(t)，累计排放为Q_j(t)=∫c_j(s)ds。若实际单位是体积分数，则必须另乘烟气体积流率，不能直接积分成m³；本项目不采用该不同单位假设。

复合梯形计算为Σ(t_(i+1)-t_i)(c_i+c_(i+1))/2，是分段线性时间表示的精确积分，天然允许非均匀时间步长。对足够光滑函数，单区间误差由二阶导数控制、均匀细分全局为二阶；此阶数描述数值求积，不包括传感器误差、异常点处理误差及未采集动态。当前采用PCHIP回填的采样点进行梯形积分，而非声称对整条PCHIP函数解析积分。

来源：[SciPy cumulative_trapezoid](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.cumulative_trapezoid.html)。

参考2.3中“Pearson要求二元正态所以不适用”不成立：相关系数本身是协方差标准化量，二元正态涉及特定p值和区间推导。保留Pearson描述线性关联，Spearman描述秩单调关联；大量重复值应使用平均秩，不能直接套用无并列秩的1−6Σd²/[n(n²−1)]简式。两者均会受共同趋势影响。

来源：[SciPy pearsonr定义与检验假设](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html)、[SciPy spearmanr](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)。

本轮分块重采样保留成对的时间邻接结构。对明显趋势的原值不直接当作平稳序列循环重采样，而是分别拟合时间趋势，再成对循环重采残差，加回固定设计趋势。报告条件区间及30/60/120秒区块敏感性，不声称该操作已经证明残差平稳或解决共同趋势。炉间异质性始终逐炉显示。

来源：[arch的时间序列区块Bootstrap定义](https://bashtage.github.io/arch/doc/bootstrap/timeseries-bootstraps.html)。本实现使用NumPy编写固定长度成对循环块，没有增加arch依赖；趋势残差适配是本项目明确记录的选择。

参考2.4中τ=a/q+b不能仅由τ=L/v推出。若气体近似塞流且有效容积V、气体体积流量F使用一致温压口径，则τ_transport≈V/F；要进一步换成氧枪流量q，必须建立F与q的关系。化学生成、卷吸、温压和分析仪环节使两者不相同。M2保留为半经验候选；独立事件门槛不满足时不拟合。
