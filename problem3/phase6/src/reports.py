"""Three requested diagnosis reports, grounded in measured tables and mechanisms."""
import json
import numpy as np
import pandas as pd
from .common import *

def run():
    tr=pd.read_csv(P/'results/transfer_diagnostics.csv');zero=tr[tr.horizon_s.eq(0)];pair=pd.read_csv(P/'results/fusion_pair_summary.csv');directions=pd.read_csv(P/'results/directionality.csv');directionstats=directions[directions.horizon_s.eq(0)].groupby(['scenario','family','gas']).absolute_log2_ratio.agg(mean_abs_log2='mean',median_abs_log2='median',pairs_over_factor2=lambda x:int((x>1).sum())).reset_index();grid=pd.read_csv(P/'results/grid_additive_diagnosis.csv');stage=pd.read_csv(P/'results/transfer_stage_summary.csv');gasdir=pd.read_csv(P/'results/gas_direction_consistency.csv');quality=pd.read_csv(P/'results/source_quality.csv');desc=pd.read_csv(P/'results/pair_distribution_descriptors.csv');spec=pd.read_csv(P/'results/spectral_components.csv');stability=pd.read_csv(P/'results/spectral_stability_summary.csv');fraction=pd.read_csv(P/'results/spectral_between_heat_fraction.csv');mapping=pd.read_csv(P/'results/expert_input_mapping.csv');checks=json.loads((P/'audit/validation.json').read_text())
    target=[]
    for (gas,h),q in zero.groupby(['gas','target']):
        s=q[q.scenario.eq('spectral')].groupby('source').target_nrmse.mean();f=q[q.scenario.eq('fusion')].groupby('source').target_nrmse.mean();target.append(dict(gas=gas,target=h,time_nrmse=q.target_time_nrmse.iloc[0],spectral_nrmse=s.mean(),fusion_nrmse=f.mean(),spectral_time_gain=q[q.scenario.eq('spectral')].target_time_gain_percent.mean(),best_spectral_source=s.idxmin(),worst_spectral_source=s.idxmax(),spectral_source_spread=s.max()-s.min()))
    targets=pd.DataFrame(target);targets.to_csv(P/'results/target_summary_zero.csv',index=False);inputs='''\n\n## 研究口径\n\n本阶段仅复用c060c72冻结数据、预测和Checkpoint，新预测模型拟合数为0。主任务仍为同一11,799源时刻、0/15/30秒、原始CO/CO₂流量m³/s。3,240条记录是有向迁移单元，不是3,240个独立炉次。统计推断以十炉为基本单位，本报告的边相关、固定效应R²和特征折计数均为描述性诊断。诊断结果用于解释和提出下一步对照，不改写原Final的泛化成绩。\n\n所有输入尺度和参考库来自源炉或外层九个训练炉。目标炉标准差只作为评价分母，不进入预处理或未来模型。谱内归一化只用当前帧；阶段边界取其他九炉当前时间的等权四分位，不用测试炉最终时长/氧量。只在训练九炉选择关联特征，外层观测用于检验已经选定的符号。\n'''
    text='''# Cross-heat migration diagnosis：跨炉次映射差异诊断

## 主要发现

现有迁移误差具有清晰的“来源炉—目标炉—两者所属网格组”结构。零提前量下，跨网格组纯光谱CO目标尺度NRMSE均值1.298、组内0.849；CO₂分别1.751、1.127。融合方案对应CO0.657/0.547、CO₂1.199/0.984，误差整体下降，但6C02057的CO₂是明确例外。

这是两个层次的发现：工艺可用的现有融合方案改善大多数纯光谱迁移；跨炉光谱映射仍有独立的组间差异。后续最有依据的改进对象，是这种来源—目标配对结构。

## 1. 先统一三个分母与两类基线

对源s→目标t，保存`RMSE_st`、原有`RMSE_st / sigma_source`以及新增`RMSE_st / sigma_target`。sigma_target是当前目标/提前量共同支持上的总体标准差。方向比较统一用目标尺度，避免把源炉波动幅度当成迁移方向差异。

原表gain_percent的基线，是只在源炉拟合的时间Ridge(alpha=.1)向目标迁移；本轮完全复现它。另设目标匹配时间参照：冻结Phase3 policy_time在其他九炉训练和内层选择后，对该目标炉预测。前者控制单源训练条件，后者衡量“该目标是否可被九炉时间规律预测”。因此相对九炉基线的差距同时包含训练信息量与迁移映射差异，不能将它全部归入某一光谱机制。

## 2. 迁移方向与气体差异

每个场景/家族/气体/提前量有45对无向炉对，共1,620对；方向量定义为`log2[(RMSE_A→B/sigma_B)/(RMSE_B→A/sigma_A)]`，绝对值1表示归一化误差相差两倍。

'''+tab(directionstats,['scenario','family','gas','median_abs_log2','pairs_over_factor2'])+'''

方向差异在融合Ridge的CO₂较突出，45对中10对超过两倍；纯光谱树模型的方向差异较小。气体之间也不是一张共同迁移图：

'''+tab(gasdir[gasdir.horizon_s.eq(0)],['scenario','family','gas_direction_spearman','same_harder_direction','pairs'])+'''

例如融合Ridge两气体方向相关为−0.185，只有21/45炉对的较难方向一致。这支持分别分析CO与CO₂、分别建立专家可靠性，而不是给每个源炉一个对全部气体通用的“好坏”标签。

## 3. 目标炉难度与映射不匹配

下表先对三个固定家族等权、再对九个来源等权；最佳/最差来源按三家族均值确定。原始逐家族360个目标诊断单元全部保留。

'''+tab(targets[targets.gas.eq('co')],['target','time_nrmse','spectral_nrmse','fusion_nrmse','best_spectral_source','worst_spectral_source','spectral_source_spread'])+'''\n\n'''+tab(targets[targets.gas.eq('co2')],['target','time_nrmse','spectral_nrmse','fusion_nrmse','best_spectral_source','worst_spectral_source','spectral_source_spread'])+'''

6C02058的CO时间参照NRMSE只有0.244，纯光谱迁入均值1.477，融合后0.627；它是“时间可预测、光谱迁移不匹配”的典型，而不是所有模型都难预测。6C02057的CO₂时间参照2.106，纯光谱1.752、融合3.123，表现为该目标对已有工艺融合关系异常。其原始记录较短，但这里只据已观测的共同域比较，不以最终时长作为输入。

对CO₂，6C02057作为纯光谱来源的平均外迁NRMSE约1.098，是三家族均值下较好的来源；作为目标时又出现明显融合退化。来源可迁移性与目标可预测性应分别描述。source_quality.csv给出每家族、气体和提前量的完整来源排名。

## 4. 工艺可用方案改善了哪些边

'''+tab(pair,['gas','horizon_s','pairs','improved','mean_gain_percent','median_gain_percent'])+'''

用户给出的254/249/238和220/220/220全部复现。零提前量平均相对迁移误差下降CO40.92%、CO₂24.60%；这反映现有完整输入方案间的差异。按目标拆分，6C02057的CO₂只有1/27组改善，26/27组退化，平均相对变化为−82.31%；其他九炉分别有22—26/27组改善，说明总体规律与特定目标例外可以同时成立。

实际特征口径：纯光谱三家族都用hist5(264维)；融合Ridge/LightGBM为当前谱形亮度+工艺(73维)，ExtraTrees为hist20+工艺(271维)。故该对比还伴随历史表达变化；后续若要单独量化工艺加入效应，必须固定相同光谱表达再加/减工艺。原Phase2B的严格输入对照继续作为该问题的证据。

## 5. 来源、目标与配对结构的数学分解

对每个固定任务的90条边，描述性分解`log NRMSE_st = mu + a_s + b_t + epsilon_st`；再增加“来源与目标是否属于不同原始波长网格组”的交互指示项。采用最小二乘分解误差结构，不训练新的烟气预测器。

'''+tab(grid[grid.horizon_s.eq(0)],['scenario','family','gas','additive_r2','extra_r2_grid','multiplicative_cross_grid_error'])+'''

在控制来源和目标主效应后，跨组项给纯光谱解释率增加0.231—0.398，乘性误差约1.385—1.841。这说明组间配对结构不是“某几个源炉普遍较差”或“某几个目标普遍较难”就能概括的。融合任务的额外解释率为0.031—0.114，相应配对障碍减弱。

网格组依据实际原始波长数组SHA：6B四炉340.535—1027.963nm，6C六炉339.390—1023.303nm；全部预测已统一到共同物理网格。该分组同时携带采集和生产批次信息，现有资料没有把仪器、视场与冶炼工况逐项分离。本结论定位的是“与组别一致的域差异”，不是认定重网格错误或某台仪器故障。

进一步核对原Phase4分组：两组KMeans与网格标签的十折平均调整Rand指数为0.597（范围0.550—1.000）；当6C02058在训练集合时，它通常与6B炉同组，留出6C02058后两类分组完全一致。原分组已经捕捉到部分域结构，且6C02058具有跨网格标签的光谱相似性。新方案应与原KMeans直接比较，而不能把“存在两个域”包装成未做过的机制。

## 6. 误差出现在哪个阶段

四段使用其他九炉的当前时间等权四分位。为保证阶段间目标组成一致，另列四段都有样本的九炉；短炉6C02057仍保留在all_available表，未从总体迁移结果删除。

'''+tab(stage[stage.horizon_s.eq(0)&stage.scope.eq('four_stage_targets')],['scenario','gas','stage','heats','mean_target_nrmse','mean_target_time_gain_percent'])+'''

CO纯光谱在第三段误差较高，CO₂则早两段较高。相对时间参照的收益随阶段也变化：较小绝对误差不自动意味着超过该阶段基线。阶段专家应依据当前工艺状态建立，不能只依赖整炉时间拉伸。

## 结论与证据文件

迁移失败有三个明确层次：目标本身的基线难度、来源学习关系的可迁移性、来源与目标间的组别/结构差异。现有融合方案缓解了多数边上的误差，6C02057 CO₂提供了针对工艺条件化的关键反例。优先研究有部分共享的域条件映射，比再增加一种通用网络更有针对性。

数值：transfer_diagnostics.csv、directionality.csv、target_difficulty.csv、source_quality.csv、fusion_pairs.csv、grid_additive_diagnosis.csv及transfer_stage_summary.csv；图1/2/4。所有文件在../results，原始预测/Checkpoint通过audit/reused_fits.json追溯。
'''+inputs
    (P/'reports/cross_heat_migration_diagnosis.md').write_text(text)
    sf=fraction.groupby('representation').between_fraction.agg(mean='mean',minimum='min',maximum='max').reset_index();ss=stability.groupby(['representation','gas'])[['eligible_features','selected_features','heldout_sign_consistent','heldout_median_abs_rho']].agg({'eligible_features':'sum','selected_features':'sum','heldout_sign_consistent':'sum','heldout_median_abs_rho':'median'}).reset_index();ss.to_csv(P/'results/stability_aggregate.csv',index=False);matching=[]
    for name in ['raw64','brightness','shape64','background_shape64','peak_share64','peak_background_ratio64']:
        v=desc[name+'_state_matching_mse_ratio'];matching.append(dict(representation=name,median_matching_ratio=v.median(),mean_matching_ratio=v.mean(),improved_pairs=int((v<1).sum())))
    matching=pd.DataFrame(matching);matching.to_csv(P/'results/state_matching_summary.csv',index=False)
    text='''# Spectral transfer analysis：光谱结构与可迁移信息

## 研究发现

亮度差异与跨炉误差有关，但整体亮度归一化并没有消除主要炉间结构：原始64波段的训练折间方差占比约0.350，相对谱形仍约0.336。固定同帧背景分解后，局部正残差只占约2.2%—3.6%的积分，炉间方差占比降至约0.179；相近工艺状态匹配还能进一步减小它的跨炉差异。另一方面，训练炉中稳定的局部谱—过程残差关联，在留出炉上符号保持率较低，提示“表征更稳定”与“烟气映射更稳定”需要分别检验。

## 1. 2047维到264维的逐项对应

原始谱按各自非均匀波长同帧线性插值，得到共同2047点。以共同区间的64个等宽物理波段积分均值m_b，以及全区间积分均值B，构造66维`z=[m_1/max(B,1),...,m_64/max(B,1),B,log(1+B)]`（本共同域B最低约522counts，分母保护未触发）。每波段宽约10.668nm；分母B依赖全部2047通道。波段数值采用边界插值与梯形积分，不是简单按列切片求均值。

264维为`[z(t), mean_left(z), std_left(z), slope_left(z)]`，各66维：索引0—65当前、66—131历史均值、132—197总体标准差、198—263历史OLS斜率。5帧窗口对应t−2秒至t；20帧对应t−9.5秒至t。变化率以真实0.5秒间隔计算。feature_264_mapping.csv列出全部264项，primitive_66_mapping.csv列出每个原语波长/公式，raw_channel_band_weights.csv给出共同网格2047×64积分权重；native_6B_band_weights.csv与native_6C_band_weights.csv进一步将重网格插值与积分复合，逐项映射回两套原始2047通道的物理波长及亮度权重，公式为W_native=W_common·R。

'''+tab(mapping,['scenario','family','feature','dimensions','history_frames','composition'])+'''

过程7维为时间三次幂、原始累计氧耗一次/二次幂、左2/10秒非负差分流量，除600/3500/10是固定数值尺度。融合输入不是所有模型统一264维。现有波段历史表征压缩了窄局部结构；Phase3全谱CNN已另作对照，因此本轮研究的是显式结构分解，而非首次使用全2047通道。

## 2. 同帧宽背景与局部正结构

定义`B_lambda = clip(Gaussian_sigma5(opening_61(S)),0,S)`，`P_lambda=S−B_lambda`。开运算和高斯仅沿同帧波长轴；61通道跨度约20.023nm，31/121通道为固定无标签敏感性对照。background+peak逐点严格重构原谱，二者非负。

采用这些算子的依据是[Scipy灰度开运算文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_opening.html)与[一维高斯文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html)：空间开运算削弱局部高极大值，随后平滑形成一个操作性宽包络。这里的背景/峰是明确计算尺度下的分量，尚未赋予元素谱线或热辐射参数归属；外部示意图片未参与算法或数据。

'''+tab(spec[spec.opening_channels.eq(61)],['heat','brightness_mean','peak_energy_fraction_mean','background_energy_fraction_mean'])+'''

平均亮度从约3,838到11,696counts，相差约3.05倍；局部残差的积分占比较小，但小能量比例本身不决定预测信息多少。31/61/121三种尺度的结果均保存，不根据烟气相关性选择最有利尺度。

## 3. 六类表征的炉间差异

分析raw64、亮度B/logB、相对shape64、background/B、peak/B、peak/(background+.01B)。最后一项用当前帧亮度的1%稳定分母，避免暗背景区比值爆炸。除raw/亮度外，各相对表达对纯乘性强度变化保持不变，合成缩放测试已通过。

每个外层只用九训练炉，按波段计算炉均值之间方差与炉内方差的比例，再按波段等权：

'''+tab(sf,['representation','mean','minimum','maximum'])+'''

相对谱形0.336接近原始0.350，表明炉间差异还包含谱形而非仅整体幅值。峰占比0.179、峰背景比0.212更低，提供了有价值的尺度解耦表征；背景相对形状仍为0.340，与原始谱形接近。

## 4. 在相近工艺状态下比较光谱

每个有向炉对，只用源炉当前时间/600和原始累计氧耗/3500的均值方差建立状态尺度；对目标每个已观测状态，在源炉库找到最近状态。将匹配谱差平方均值与源目标独立配对的谱差平方期望比较。没有以最终累计氧耗或最终炉长对齐。

'''+tab(matching,['representation','median_matching_ratio','mean_matching_ratio','improved_pairs'])+'''

峰占比的中位匹配比约0.740，峰背景比0.823，相比raw64约0.916，显示局部结构与当前工艺状态具有更强的一致性。该结果说明条件比较有价值，不等于局部结构已经可准确预测烟气。

## 5. 训练稳定关联能否迁移到留出炉

为直接检查工艺之外的关系，用冻结LightGBM过程模型的整炉OOF残差`r_g=y_g−f_P`。每个外层九训练炉中，训练炉h的过程预测由另外八炉得到，留出炉则由九炉得到。谱特征按当前时间/累计氧耗，从其他训练炉32个最近工艺状态取均值并作差，消除一部分状态均值变化；所有参考库与状态尺度均排除外层目标。

训练规则固定为：九炉Spearman符号一致至少7/9、|中位rho|≥.15，每表征每气体最多5项，按|中位rho|×一致率排序。留出炉只检查固定选择的关联。共十个外层，因相邻波段相关，表中是特征—折计数，独立单位仍为十炉。

'''+tab(ss,['representation','gas','eligible_features','selected_features','heldout_sign_consistent','heldout_median_abs_rho'])+'''

对CO，相对谱形5/22、背景6/21、峰占比3/16、峰背景比3/14保持训练符号；CO₂相应21/39、23/39、13/27、18/30。raw64的CO为17/32、CO₂15/24。部分外层能提取关联，但没有形成大多数折都支持的统一局部峰映射。因而本轮不据某一个看起来漂亮的谱峰直接指定新输入。

## 结论

最明确的表征发现有两点：亮度归一化不足以消除谱形域差异；工艺状态匹配有助于对齐局部谱结构。当前局部峰表征的跨炉烟气关联仍依赖炉次，下一步应先检验域/工艺条件化，而不是直接将峰背景比视为已确定的优胜特征。

数值与映射：expert_input_mapping、feature_264_mapping、raw_channel_band_weights、spectral_components、spectral_profiles、spectral_between_heat_fraction、spectral_stability_summary及spectral_conditional_associations；图3/5。谱分解数组保存在忽略缓存phase6，audit/spectral_cache.json记录路径和SHA。
'''+inputs
    flow=pd.read_csv(P/'results/flow_matching_summary.csv')
    passage='\n\n同时按用户要求加入原始氧耗的左2秒/10秒差分，构成四维状态（时间、累计氧耗、两种差分），仍只用源炉尺度和冻结既有特征。结果为：\n\n'+tab(flow,['representation','time_oxygen_median','with_flow_median','flow_better_pairs','pairs'])+'\n\n增加供氧变化约束后，raw/亮度/背景匹配略有改善；局部峰占比的中位比从0.740变为0.809，只有31/90对改善，峰背景比只有28/90对改善。状态变量增多改变了最近邻关系，对局部结构并非单调有利。后续条件化方案应在训练内比较两维与四维状态，而不是默认纳入全部差分。此敏感性不改变原先登记的训练特征选择规则。\n'
    text=text.replace('## 5. 训练稳定关联能否迁移到留出炉',passage+'\n## 5. 训练稳定关联能否迁移到留出炉')
    (P/'reports/spectral_transfer_analysis.md').write_text(text)
    text='''# Targeted model improvement：由诊断驱动的有限改进方案

## 决策

**值得进行一次小规模、机制明确的后续验证，优先检验域条件化的部分共享映射。** 目前不增加通用网络、不开展新一轮全面搜索。第二个候选是工艺条件下的分量残差收缩，先满足训练内信息门槛再拟合。两项方案共用原Final作为冻结参照，本轮只交付设计，没有训练新预测器。

## 方案一：由原始网格元数据确定的部分共享映射（优先）

### 诊断依据与数学机制

零提前量下，控制来源与目标主效应后，跨网格组项为纯光谱解释率增加0.231—0.398；不同组对应乘性误差约1.385—1.841，明显强于仅用源炉质量解释。两组波长数组已按SHA核验，输入时间点到达时即可识别网格类型。现有工况距离专家把不同采集域放入同一个特征距离空间，新方案直接研究条件映射本身，并让组偏差向全局收缩。

候选表达：`yhat_g = f_global,g(x) + gamma_g * delta_domain,g(x)`。全局与域偏差共享相同光谱表达；gamma∈{0,.25,.5,1}，0即全局。域偏差只用本域训练炉，使用按炉OOF残差，目标炉没有已到达标签反馈。域判别只根据训练波长数组形成元数据类型/距离规则，未见网格或本域少于两训练炉退回全局。原KMeans已部分捕捉该结构（平均调整Rand指数0.597），且6C02058常与6B同组，因此元数据分域必须与原KMeans分域同条件比较，不能预设元数据分域更好。6B/6C名称只作报告标签，不作气体监督特征。

### 最小对照与训练边界

先固定现有shape_bright及hist5两个表达，第一轮只用Ridge和四个gamma，复用原正则化范围；训练内部出现明确非线性残差时才复用LightGBM，不新增深网。对照：全局、原KMeans组模型、硬元数据域分开、部分共享、仅元数据均值校正；另保留相同输入的时间与过程参照。它与旧KMeans分组的差别是可观测网格元数据的条件共享和显式收缩，而不是重新命名已有等权专家。

外层留一炉，内层整炉验证决定表达、家族和gamma；元数据规则也仅由当前训练炉构建。目标炉的气体和完整轨迹均不参与域规则、参数及gamma。先固定h0，训练内通过后再按原固定h15/h30复核，不用不同任务RMSE选物理时延。

### 验收与停止

主要指标为十炉等权及逐炉配对改善，分别报告域内/域间、CO/CO₂、原始/清洗标签、快速区间与最差炉。目标是解释并降低组间迁移差距，保持组内性能；以gamma0作为可选回退。若训练内多数折选择gamma0，或收益集中于单一目标炉，则结束该候选，保留简化全局模型。

## 方案二：工艺条件下的背景—局部结构残差收缩（有条件）

### 诊断依据与数学机制

当前时间/累计氧耗匹配使局部峰占比谱差中位比降至0.740，而原始波段为0.916；局部结构炉间方差比例也更低。但训练稳定的谱—烟气残差关联在留出炉上保持率不高，因此该方案的重点是“条件增量门控”，不是假定局部峰普遍更好。

两维时间/累计氧耗匹配优先；四维加入差分的状态只作训练内对照，因为本次局部峰匹配比变差（0.740→0.809）。\n\n候选表达：`yhat_g = f_P,g(p_t) + alpha_g * r_g(q_t,p_t)`，其中q为固定背景形状/峰占比/峰背景比；可选元数据域作为条件。所有波长/分量选择只用当前训练炉，背景开运算主尺度61及固定31/121仅作训练内敏感性。alpha∈{0,.25,.5,1}，以0保证纯工艺对照保留。

与旧PR/L_R的实质差别：旧残差使用264维统一历史统计；本方案显式分解宽背景与局部正结构，并在训练工艺参考条件下表示偏差。不是再把旧残差模型换个名字。第一问因果处理可作为同输入预处理对照，离线重构仍只作诊断。

### 先决门槛与有限对照

在每个外层训练九炉内再做整炉交叉拟合；内层验证炉严格排除于过程基模型、谱分量参考库、尺度和特征选择。只有训练内部验证表明局部结构具有一致的过程残差增量，才拟合该外层候选；否则该折直接alpha0。候选特征与最多5个波段均在内层选择，不能沿用Phase6全十炉解释中最漂亮的波段。

对照：纯过程、过程+原有hist5残差、过程+背景残差、过程+局部结构残差、条件化分量残差。基础预测器固定Ridge优先；训练内显示明确非线性增益才复用LightGBM。保持相同目标、共同源域、相同过程输入与预算，区分分量表达收益和过程基模型改动。

### 验收与停止

以相对同折过程模型的逐炉收益为主要验收，附原始流量、快速变化和最差炉；特征稳定性按折报告。若多折无候选、alpha多为0，或改善仅来自更换过程基模型，则停止扩展分量残差。Phase6发现的相关方向用于提出机制，不作为后续外层的固定监督选择结果。

## 不再单独立项的方向

单纯亮度归一化已有充分对照，且炉间方差从0.350到0.336变化很小，不列为第三个独立新模型。局部谱峰尚无可靠元素归属，不先上元素定名。原KMeans、距离路由和全局局部组合保留为现有参照，不重复训练它们。CNN/TCN/Transformer扩规模与本次失效机制不直接对应，也不列入方案。

## 后续证据定位

本轮是针对已探索十炉的诊断研究。若继续在同十炉检验上述方案，应将其作为扩展研究并完整保留新的预登记、候选范围、内外层边界及比较记录；真正新炉可用于后续独立验证。原Final的数值、模型和图表不覆盖、不更名。

本次建议顺序：先审查上述诊断，再决定是否执行方案一；方案二作为训练证据触发的受控候选。本轮停止于三份报告、数值、图表与复现审查。
'''
    (P/'reports/targeted_model_improvement.md').write_text(text)
    print('Three requested reports complete')
if __name__=='__main__':run()
