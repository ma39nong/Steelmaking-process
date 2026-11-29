"""Concise Chinese research reports from actual supplement outputs."""
import json
import pandas as pd
from .common import P,ROOT,dump

def table(df):
    cols=list(df.columns);lines=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
    for row in df.itertuples(index=False,name=None):lines.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in row)+' |')
    return '\n'.join(lines)

def run():
    a=json.loads((P/'audit/vip_result.json').read_text());fold=pd.read_csv(P/'tables/vip_fold_audit.csv');stable=pd.read_csv(P/'tables/vip_stable_intervals.csv')
    rows=[]
    for gas,label in [('co','CO'),('co2','CO₂')]:
        s=a['gas_stats'][gas];rows.append({'气体':label,'折间排序相关中位数':s['pairwise_fold_spearman_median'],'VIP>1集合Jaccard中位数':s['pairwise_VIPgt1_Jaccard_median'],'稳定连续区间':s['stable_intervals'],'稳定通道':s['stable_channels'],'单折独有高值通道':s['fold_unique_high_channels'],'与P206系数排序相关':s['coefficient_median_spearman']})
    text=r'''# 已有SIMPLS模型的VIP及跨炉稳定性

**本轮处置：新增解释性分析，有明确收益。** 复用Phase2十个外层训练折、CO与CO₂独立的20组SIMPLS投影；新增回归拟合0次、投影重建0次。贡献曲线显示重复出现的波长区域，并把两气体贡献差异与局部折间波动同时保留下来。

## 1 从已有模型到VIP

数据是原始光谱在共同2047点网格的同帧插值，零提前量、原始烟气目标、共同源支持。每个留出炉的投影仅来自其余九炉；维数直接继承原Stage A内层结果，正则继承Stage B零提前量结果。CO五折为4维、五折8维；CO₂一折4维、九折8维，没有重新挑选潜变量数。

已有数组保存SIMPLS从原标准化X直接得到正交得分的投影R，而不是NIPALS残差矩阵上的权重。令 (Z=(X-mu_T)/s_T, T=ZR, W_{i,n}=1/(|T|N_i))，响应先按训练炉等权中心化。计算

\[
G=T^\mathsf TWT,\quad c=T^\mathsf TW(y-\bar y_T),\quad
SSY_a=\frac{c_a^2}{G_{aa}},\qquad
VIP_j=\sqrt{2047\,\frac{\sum_a SSY_aR_{ja}^2/\|R_a\|_2^2}{\sum_a SSY_a}}.
\]

这是单位总权重下的响应平方和解释量，乘同一常数不会改变VIP。原SIMPLS使G近似单位阵，因而各成分响应解释量可相加。VIP采用未正则化潜变量的响应解释，原Ridge惩罚只用于复核原模型系数，不被混入SSY定义。

该做法对应[MathWorks官方SIMPLS VIP示例](https://www.mathworks.com/help/stats/plsregress.html)：从原中心化输入形成得分的权重逐列归一化，以得分平方和与响应载荷平方加权。原实现以训练炉等权矩替代普通样本矩。VIP>1是经验参考，[Eigenvector说明](https://www.eigenvectordocs.com/index.php?title=Vip)也区分投影重要性与反复删变量；本轮不据VIP重新筛选预测特征。

## 2 复核与主要结果

'''
    text+=f"重建系数与P206原保存系数的最大绝对差为{fold.coefficient_max_abs_difference.max():.3g}，得分正交误差最大{fold.score_orthogonality_error.max():.3g}。每组VIP平方的通道均值均为1。全部中间量来自对应训练炉。\n\n"+table(pd.DataFrame(rows))+"\n\n"
    text+=r'''![VIP contribution](figures/vip_wavelength_contribution.png)

*Figure 2. Wavelength-wise VIP contribution and recurrence across ten overlapping training folds. Upper panels show the median and interquartile range; lower panels count folds with VIP greater than one. The dashed references are descriptive thresholds.*

十折的训练集彼此高度重叠，表中的45对相关/Jaccard用于描述稳定性，不作为45个独立实验。稳定区间在计算前定义为至少8/10折VIP>1、中位数>1，且连续至少5个共同网格通道。完整34个区间见[tables/vip_stable_intervals.csv](tables/vip_stable_intervals.csv)，逐波长曲线见[tables/vip_summary.csv](tables/vip_summary.csv)。

## 3 光谱规律与数学解释

CO在340.54–392.59 nm内呈多段重复贡献，并在587.48–591.82、764.35–772.35 nm形成连续区间；后两段全部10折超过1。CO₂在短波段呈更尖锐、分散的高值，在586.81–593.15与762.01–776.02 nm也有重复贡献。接近共同网格长波端，两气体均存在若干连续高于参考线的区段。

两气体既有共同区域，也有不同的贡献分布。'''
    s=a['cross_gas'];text+=f"中位VIP曲线的跨气体Spearman相关为{s['median_curve_spearman']:.4f}，VIP>1中位集合的Jaccard为{s['median_support_Jaccard']:.4f}；CO独有{s['co_only_channels']}个通道，CO₂独有{s['co2_only_channels']}个通道。这支持分别解释两气体的光谱映射。\n\n"
    text+=r'''与P206比较，VIP总结各潜变量对响应的加权贡献，绝对回归系数则描述所有成分相加后的净斜率；成分之间的抵消及Ridge收缩会使排序不同。因此，两种图互补，而不是互相替代。CO₂有420个通道仅在一个训练折VIP>1，说明“整体排序较稳定”与“每个局部高值都稳定”不是同一结论。完整20条逐折曲线均在数据表中保留。

## 4 对第三问写作的作用

本分析补上“光谱贡献分布怎样随气体和训练炉变化”的直接图证；可以作为后续正文/附录筛选时的解释图候选。原预测性能、Final身份与正式论文均未改变。VIP高值归属于本数据、本标准化和本PLS投影，不在本轮指定元素谱线或物理因果机制，也不等于新增预测精度收益。

来源：[原SIMPLS](../../phase2/src/probes.py)、[原贡献数组](../../phase2/results/pls_contributions.npz)、[原P206](../../phase2/figures/P206_pls_contribution.png)。本轮数据/代码指纹和逐折复核见[audit/vip_result.json](audit/vip_result.json)、[tables/vip_fold_audit.csv](tables/vip_fold_audit.csv)。
'''
    (P/'vip_analysis.md').write_text(text)
    hp=P/'audit/history_result.json'
    if hp.exists() and json.loads(hp.read_text())['status']=='completed':
        macro=pd.read_csv(P/'tables/history_macro.csv');gains=pd.read_csv(P/'tables/history_paired_gains.csv')
        htext='# 控制历史烟气和工艺后的光谱增量\n\n已按确认的可用性条件完成H0–H3。输入条件与证据见`audit/history_result.json`。\n\n'+table(macro)+'\n\n'+table(gains)+'\n\n逐炉误差、全部十次删炉敏感性和2000次整炉配对Bootstrap见tables对应文件；独立于Final。\n'
        hstatus='新增实验，无稳定条件光谱增益；CO₂辅助任务有工艺收益（回顾性诊断）'
    else:
        htext=r'''# 控制历史烟气和工艺后的光谱增量：可用性核查

**本轮处置：数据不足，无法验证实际部署条件下的H0–H3。未执行回归拟合，也没有生成增益或p值。** 缺口是实时历史观测的可获得性证据，不是离线烟气数值缺失。

## 1 已核实与待确认的事实

十炉档案均有0.5秒时间轴和有限的`co_raw/co2_raw`，共13,589帧。原始时钟支持构造“严格早于t”的历史索引。现有实时接口`Forecaster.update(heat,time_s,w,spectrum,oxygen)`及`FrameFeatures.update`只接收光谱、时间和原始累计氧耗，没有烟气历史参数。Q2接口中也没有专门的arrival/available/received字段。

因此，还需要确认预测端能否访问分析仪以前已经输出的原始记录，以及接口中的观测时间是否就是可用时间，或是否有额外到达时间数组。这个区别针对信息何时到达预测端，不把第二问的工艺响应时差当成通信到达延迟。

本轮已向用户提出这项确认，当前未取得答复。按任务的可用性门槛，在确认前不把离线标签作为实时历史输入。完整逐炉检查见[audit/history_availability.json](audit/history_availability.json)。这不构成“光谱有增量”或“无增量”的判断。

## 2 已登记、尚未执行的有限实验

| 组别 | 输入 | 对比作用 |
|---|---|---|
| H0 | 同气体原始历史 | 已观测历史的基础预测能力 |
| H1 | H0 + 既有264维hist5 | H1/H0：历史已知后的光谱增量 |
| H2 | H0 + 既有5维pTO | H2/H0：历史已知后的工艺增量 |
| H3 | H0 + pTO + hist5 | H3/H2：控制工艺与历史后的光谱增量；H3/H1：工艺增量 |

历史仅采用同气体0.5、1、2、5、10秒之前的五个原始观测，固定登记，不搜索历史阶数。每个历史记录的可用时刻必须严格小于t，h=0的目标自身不进入输入。CO与CO₂独立拟合；主任务0秒，辅助15/30秒。所有组沿用原共同源索引59至N−121，Ridge λ∈{0.001,0.1,10}，外层十炉、内层九炉，炉次等权标准化与NRMSE选择。

条件式入口[src/history.py](src/history.py)已准备，并对历史索引、未来扰动、迟到记录拒绝及可用性门槛进行测试；本轮没有打开该门槛。若提供的观测时钟被确认等于可用时钟，可据确认记录运行；否则需要逐炉到达时间数组。不能用一个未经确认的布尔值绕过资料缺口。

完整输出将包括每炉MAE/RMSE/R²/训练尺度NRMSE、四个配对对比、2000次整炉配对Bootstrap、全部十次删一炉敏感性及最差炉。它属于信息诊断，始终不替换Final。当前仅交付核查与协议，不将预期输出写成已经获得的结果。
'''
        hstatus='数据不足，无法验证：实际历史烟气可用性尚未确认；0次拟合'
    (P/'spectral_increment_report.md').write_text(htext)
    if hp.exists() and json.loads(hp.read_text())['status']=='completed':
        from .history_report import run as history_report
        history_report()
    captions=r'''# 可编辑图注与来源

## Figure 1. Temporal correspondence and input-specific forecasting strategy

The observation clock is sampled every 0.5 s. Inputs end at t and targets are the original observed CO and CO₂ volumetric flows at t+h, with h=0,15,30 s. Left optical windows contain 5,20,60 frames, spanning 2,9.5,29.5 s respectively; 60 frames define the common warm-up and evaluation support rather than a mandatory 60-frame input to every model. Process inputs use elapsed time, the raw oxygen counter, and strictly left 2/10 s counter differences. The diagram distinguishes process, optical and fusion predictors, and selects the Final branch using training-heat validation scores. Question 2's accepted local lags form a separate statistical reference and do not shift the Final targets.

中文说明：图b以保存的最终采用家族为主展示输入区别，光谱分支还包括33维波长FFT；专家子分支用其兼容的Ridge/ExtraTrees/LightGBM，不表示XGBoost被训练成了该三家族专家。完整全局候选池还包括其他光谱与残差候选，见来源JSON。第二问的窗口不是独立炉次，也不是已确认物理传输延迟。图示是时间索引与求解结构示意，不是新增预测曲线。

正式文件：[PNG](temporal_mapping_figure.png)、[SVG](temporal_mapping_figure.svg)、[PDF](temporal_mapping_figure.pdf)。实际数据、来源SHA、全部Final决策计数见[时间来源](../audit/temporal_mapping_sources.json)、[逐炉支持](../tables/temporal_support.csv)、[分支计数](../tables/final_branch_counts.csv)。

## Figure 2. Wavelength-wise VIP contribution and recurrence across training folds

Upper panels show the median and interquartile range of the inherited single-response SIMPLS VIP over ten overlapping outer-training folds. Lower panels show the number of folds with VIP greater than one. The thresholds summarize recurrence and are not significance tests. CO and CO₂ use their own original training-selected latent dimensions.

正式文件：[PNG](vip_wavelength_contribution.png)、[SVG](vip_wavelength_contribution.svg)、[PDF](vip_wavelength_contribution.pdf)。完整逐折原绘图数据：[vip_per_fold.csv](../tables/vip_per_fold.csv)；图中全部曲线：[vip_summary.csv](../tables/vip_summary.csv)。

全部图内部均为英文，真实Times New Roman，子图标题各自居中置于上方；整图图题保存在本文件而不烧录进图像。正式版宽7.2英寸；每图仅一张当前版宽预览。PDF字体嵌入与导出SHA见[图形清单](../audit/figure_manifest.json)。
'''
    captions+='\n## Figure 3. Paired retrospective information increments\n\nThe four H contrasts compare matched samples and Ridge protocols at leads of 0,15,30 s. Error bars are descriptive 95% whole-heat paired bootstrap intervals. Histories use strictly past raw observations on the sampling clock; actual analyzer arrival times are unavailable. Horizontal offsets separate contrasts only. This figure reports offline diagnosis, not deployed Final performance.\n\nExports: [PNG](historical_increment.png), [SVG](historical_increment.svg), [PDF](historical_increment.pdf). Complete plotting data: [paired gains](../tables/history_paired_gains.csv).\n'
    (P/'figures/captions.md').write_text(captions)
    summary=f'''# 第三问参考方案补充研究综合报告

基准`0aa440b`；独立分支`research/q3-reference-supplement-20261129`。本轮继承现有研究，只补充尚缺的信息解释与时间表达，未重训既有预测模型，新增限定Ridge的信息诊断；Final及正式论文保持冻结。

## 1 本轮结论

**历史烟气控制实验补齐了条件信息证据。** 在采样时钟回顾性条件下，近期烟气提供很强的局部连续性；控制历史与工艺后，hist5光谱未带来稳定跨炉增量。工艺信息则使CO₂在15/30秒的逐炉平均误差改善5.37%/11.66%，各9/10炉改善。这项诊断与Final部署性能分别报告。

**已有PLS投影的光谱贡献区域具有可重复结构，同时呈现气体差异。** CO、CO₂的训练折VIP排序相关中位数为0.8574、0.9250，两气体中位曲线相关为0.2694；两者共享部分波长区域，但其贡献强度与局部分布不同。新图将“哪些区域反复出现”与“哪些高值只见于少数折”同时显示，增强了既有光谱映射的可解释性，没有引入额外预测精度声明。

**时间关系主图已按真实模型构建。** 光谱与工艺输入截至t，预测目标为原始观测时刻t+h；第二问时差进入独立参考层。工艺、光谱及融合分支具有不同输入，Final在气体和提前量层面独立选择；图中没有把不同分支强制拼成一个光谱网络。

**组合机制已经有完整优化定义。** 单炉专家可靠性、工况距离、KMeans分组、全局局部协同与OOF单纯形Stacking均有对应代码；Final用严格小于规则比较全局与组合分支，同分取全局。无需新增同形式凸组合实验。

## 2 各项处置

| 研究项 | 状态 | 交付 |
|---|---|---|
| 原有PLS、固定输入增量、迁移域与Final审查 | 已有成果，无需重复 | [已有成果对应表](existing_work_audit.md) |
| 控制历史烟气后的增量H0–H3 | {hstatus} | [可用性与实验报告](spectral_increment_report.md) |
| 已有SIMPLS VIP | 新增分析，有明确解释收益；0次新增回归拟合 | [VIP报告](vip_analysis.md)及完整数据表 |
| 真实时间对应主图 | 新增图示，有明确表达收益 | [PNG](figures/temporal_mapping_figure.png)、[图注与来源](figures/captions.md) |
| Final组合数学表达 | 已有成果，无需重新训练；完成实际公式整理 | [数学说明](final_strategy_math.md) |
| Granger/相干性 | 完成可行性评估；未运行检验或频带搜索 | [可选方法评估](optional_methods_review.md) |

历史烟气档案完整，原表只保留序列对应的采样时间，没有独立到达时间。用户补充授权后完成采样时钟下的回顾性H0–H3：控制历史与工艺后无稳定光谱增量；工艺使CO₂在15/30秒的配对平均误差改善5.37%/11.66%，各9/10炉同向。这是离线诊断，不是实时可用性验证。

## 3 新证据怎样服务第三问

正式建模叙事可沿“连续信号与原始观测时钟→实时监督样本→分支预测方程→训练内组合优化→十炉验证”展开。新增时间主图适合解释监督任务，VIP适合解释光谱贡献，两者承担不同的证据角色。Phase7域条件映射仍保留原来的气体差异及其局部改进定位；工艺增量仍引用固定输入结果，不重复计算。

本轮没有修改正文、图表正式入口、原始标签、预测跨度和评价范围；没有引入CNN-LSTM、物理谱线归属、新的VTR或更大模型。参考方案对时间逻辑和优化表达的启发已经转化为可核对的图与方程，而其旧附件1全零处置没有沿用。

## 4 复现与验收

独立入口与命令见[README](README.md)。新增数值只读取原训练投影、接口和缓存；训练折/代码/数据SHA及图形来源分别记录在audit目录。全部原有941个已跟踪文件以及相关Q1/Q2数据接口在最终验收中逐文件核对。结果复算、历史未来扰动、实际选择与凸权重复核及图形字体检查见[audit/validation.json](audit/validation.json)。

本轮成果只提交到独立研究分支，不更新`problem-3-tsm`，不修改Final或正式论文。H0–H3已按用户补充授权完成离线研究；实际到达时钟和现场输入接口仍属部署条件，不以回顾性误差代替实时验证。
'''
    (P/'comprehensive_report_zh.md').write_text(summary)
    dump(P/'audit/task_status.json',{'existing_work_audit':'completed','historical_increment':hstatus,'vip':'completed; explanatory benefit, no new predictive fit','temporal_figure':'completed','strategy_math':'completed; inherited mechanism','optional_methods':'reviewed; no additional Granger/coherence scan','final_and_paper':'frozen'})
if __name__=='__main__':
    run()
    from .markdown_math import run as normalize_math
    normalize_math()
