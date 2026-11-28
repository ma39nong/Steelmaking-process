"""Render the Chinese research report directly from frozen numerical results."""
import json
import pandas as pd
from .common import P2,CFG

def table(df):
    def fmt(x):
        if isinstance(x,float):return '—' if pd.isna(x) else f'{x:.3f}'
        return str(x)
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'

def run():
    R=P2/'results';m=pd.read_csv(R/'macro_metrics.csv');d=pd.read_csv(R/'outer_metrics.csv');policy=pd.read_csv(R/'selected_policy.csv');hist=pd.read_csv(R/'history_paired_gain.csv')
    text='''# 第三问 Phase 2：光谱表征与预测时间映射研究报告

## 结论先行

**目前不支持把光谱预测作为超越时间趋势的跨炉次实时预测方案。** 在完整的十折外层留一炉验证中，所有登记的单帧特征—提前量组合，以及全部登记的低维历史窗口—提前量组合，十炉平均配对RMSE改善均为负。时间加光谱的条件信息探针也没有获得稳定增益。这个结论适用于本轮登记的轻量方法与十炉数据，不能外推为光谱中完全不存在预测信息。

**CO保留F1宽带统计和短历史表达；CO₂保留F0全谱控制与F2/F3联合低维候选，分别选择。** CO历史相对单帧的改善稳定，但仍落后于时间基线。CO₂在30秒任务上的20–60帧历史改善值得保留，仍未通过“超越匹配时间基线”的验收。不确定统一最优提前量，不认定存在已验证的实用正向提前量；不进入Phase 3，不训练TCN、VTR或专家集成。

## 1. 冻结基础与输入审查

本轮在`problem-3-tsm`从Phase 1提交`89cf4672703c5f3a0c18cca0ae108f749e8c1b05`开展；第一问、第二问V2及全部Phase 1文件均只读。开始时工作区干净，Phase 1的26项测试通过；源数据与两问接口逐一核验30个SHA256，十炉13,589帧身份、时间轴无新增问题。附件名称调换沿用Phase 1已确认映射，没有新造一个“数据故障”。原始数据、字体与计算缓存不提交。

两套实际波长网格按同一时刻的波长坐标线性插值到340.535–1023.303 nm的2047通道共同网格，不做时间插值。网格两端以实际共同覆盖区间为准。F0保留共同定义域内全谱，不做潜变量截断。标签单位为瞬时体积流量m³/s，沿用题面表格定义与Phase 1接口解释。

所有方法、提前量和窗口采用相同源索引59到n−121，共11,799个源时刻；预留29.5秒最大历史和60秒最大提前量。评价不含初始热身段及末尾无法提供60秒目标的片段；不声称覆盖完整吹炼边界。每炉构造窗口，绝不跨炉拼接。该共同支持是公平对照设计，不是新增缺失数据。

## 2. 实验设计与防泄漏

在第一次正式预测前登记候选与分层选择顺序，见[预注册协议](预注册实验协议.md)及`../configs/protocol.json`；其SHA256随审计锁定。外层十次整炉留出，内层九次整炉留出；每次内层只在八炉拟合。没有随机打散时间点。各训练炉总权重相等，均值、方差、PCA、PLS、回归参数、维数、特征家族、历史及提前量选择均只用相应训练炉。缓存按精确训练炉集合寻址；提前计算单炉二阶量不等于在全十炉拟合变换。几何拟合集合{{FIT_SCOPE}}；数量以`fit_scope.json`为准，未使用十炉合并拟合。

四类表达：F0为2047维标准化全谱Ridge；F1为七个波段各自积分平均强度、谱内标准差、谱内线性斜率、相对全谱亮度，共28维。F1-P边界为340.535/450/550/650/750/850/950/1023.303 nm，继承Phase 1宽带与亮度结构，**不按十炉烟气相关挑选通道**；F1-E保留等宽七段控制。这是宽带形态先验，不是元素谱线鉴定。F2为训练折标准化光谱PCA，候选4/8/16维。F3为SIMPLS，候选2/4/8维，分别单气体监督及训练尺度标准化双气体监督。得分后用Ridge，PLS候选包含lambda=0的PLS回归。单目标SIMPLS用独立NIPALS校验，多目标检查得分正交和全维OLS极限；数学细节见[方法与文献说明](文献使用与数学方法.md)。

A阶段只在零提前量、单帧下选择各家族维数；B固定该维数比较0/5/10/15/20/25/30/40/60秒，每个目标重新拟合监督PLS投影及选择正则；C按A的训练内层成绩每气体选一个低维家族，比较1/5/10/20/40/60帧与0/15/30/60秒。L>1输入为当前、左侧均值、标准差及每秒OLS变化率；L=1只用当前。L帧实际跨度为(L−1)×0.5秒。F0仅保留单帧全谱控制，不开展高维全谱历史笛卡尔积。

D阶段在C候选中按九个内层炉的“光谱RMSE/同目标时间基线RMSE”均值选提前量与窗口，不按不同目标的绝对RMSE选时延。平局优先更短提前量、窗口及更低维数。不同外层折可选择不同任务，D是**训练自适应策略**评价，不是一个固定提前量模型。

时间基线T使用已知目标时间t+τ的1–3次多项式（固定600秒换单位），阶数与Ridge正则只在训练内层选；不用最终吹炼时长、未来氧量或测试炉标签。每个提前量的光谱与T采用相同源时刻和相同目标时刻。T无需在线烟气测量。本轮没有添加历史烟气持续性输入，不能与具有该额外输入的方案混称同条件比较。

输出预先规定非负截断，逐炉保留截断前负预测比例。NRMSE分母为相应外层九个训练炉等权混合目标标准差；R²逐测试炉计算后等权平均。改善=100×(1−RMSE光谱/RMSE时间)，先逐炉配对再平均，**不是先平均RMSE再取比**。快速变化定义为绝对原始目标单步变化率不低于训练炉等权90%分位且大于0；阈值不取自测试炉。区间按十个完整炉次配对bootstrap 2000次，不把11,799个时间点作为独立重复。区间是描述性不确定性，未作多重比较校正，不将最高曲线点包装为独立选择验证。

## 3. 零提前量单帧特征结果

表1. Cross-heat feature comparison at zero lead. All errors are evaluated against raw gas observations; RMSE and MAE use m³/s. F1-E/P denote equal/prior bands; F3-S/J denote single/joint supervision.

'''
    zero=m[(m.stage=='B')&(m.horizon_s=='0')].copy();cols=['gas','family','macro_mae','macro_rmse','macro_r2','macro_nrmse','macro_gain_percent','positive_gain_heats']
    text+=table(zero[cols].rename(columns={'macro_mae':'MAE','macro_rmse':'RMSE','macro_r2':'R²','macro_nrmse':'NRMSE','macro_gain_percent':'Gain (%)','positive_gain_heats':'Positive heats'}))
    text+='''
CO在光谱方案中F1-P最小，NRMSE 0.816，但T为0.463；F1-E为0.832，差距很小，不能声称波段物理先验已带来显著突破。F0为0.840；PCA、单/双气体PLS均更差。CO的F1-P在所有十个外层折均被训练内层选为低维家族；PCA均选8维，单目标PLS选4/8维各五次，联合PLS选4维两次、8维八次。这说明增加潜变量不是稳定跨炉泛化的保证。

CO₂在外层汇总中F0为0.947，F3-J为0.954，F2为0.955，三者接近，均弱于T的0.774；没有可信的唯一特征冠军。训练内层选择F2六次、F3-J三次、F1-P一次，说明选择稳定性不足。PCA全体折选8维六次、16维四次；联合PLS均8维。F3-S没有比联合监督更好的整体结果，联合监督也不能同时解决CO任务。后续应独立选择两种气体的表达，F0继续作为不可省略控制，F2与F3-J保留为CO₂低维候选，而非根据外层微小差距重新锁定胜者。

![Feature comparison](../figures/P201_feature_comparison.png)

Figure P201. Held-out heat NRMSE at zero lead. Dots represent all ten heats; diamonds and whiskers show equal-heat means and heat-bootstrap intervals.

## 4. 预测精度—提前量关系

九个用户初始提前量全部保留。Phase 1约119/120秒边界相关峰不稳定，不据此扩大搜索；第二问有限可靠窗口的约6–40秒响应范围只作参考，不能当光谱延迟真值。下表固定CO的F1-P与CO₂的F0作为可读控制，完整七家族九提前量结果在`macro_metrics.csv`，不是按此表的外层结果选择最终任务。

表2. Prediction accuracy versus lead for fixed feature controls. Negative paired gain means worse error than the time baseline at the same target timestamps.

'''
    lead=m[(m.stage=='B')&(((m.gas=='co')&(m.family=='F1_prior'))|((m.gas=='co2')&(m.family=='F0')))]
    text+=table(lead[['gas','family','horizon_s','macro_rmse','macro_nrmse','macro_gain_percent','gain_ci_low','gain_ci_high']].rename(columns={'macro_rmse':'RMSE','macro_nrmse':'NRMSE','macro_gain_percent':'Gain (%)','gain_ci_low':'CI lower','gain_ci_high':'CI upper'}))
    text+='''
CO₂ F0的RMSE从零提前4.649下降到60秒3.599，但T也从3.816下降至3.524，且目标训练尺度改变；F0的配对改善仍为−5.643%。这不能解释为60秒预测更“准确地找到物理时延”。CO的F1-P在40秒绝对RMSE低于零提前，但60秒NRMSE反而上升，所有任务平均改善仍为负。**本轮没有验证可用的正向提前量；不会因30/60秒的绝对误差更低就设定正式提前量。**

![Feature and lead matrix](../figures/P202_feature_lead.png)

Figure P202. Mean paired improvement and absolute macro RMSE across all registered single-frame feature families and nine prediction leads, on common source times with target-matched baselines.

## 5. 历史窗口的价值与边界

下表报告相对**同炉同提前量、同一训练所选家族的单帧**改善，不与零提前量误差跨目标比较。L=1是C阶段同规则对照，CO₂可能在不同外层折采用不同低维家族。

表3. Paired gains from causal spectral history over the current-frame probe. Intervals resample complete heats.

'''
    h=hist[((hist.gas=='co')&hist.history.isin([5,60]))|((hist.gas=='co2')&(hist.horizon_s==30)&hist.history.isin([5,20,40,60]))]
    text+=table(h[['gas','horizon_s','history','mean_gain_over_single_percent','positive_heats','ci_low','ci_high']].rename(columns={'mean_gain_over_single_percent':'Gain over single (%)','positive_heats':'Positive heats','ci_low':'CI lower','ci_high':'CI upper'}))
    text+='''
CO的5帧窗口在0/15/30/60秒均为十炉全正改善，平均约11.4%–12.5%，保留当前+短历史有直接依据。60帧并非普遍更好：60秒任务相对单帧的区间跨零，且长窗可能在快速变化时带来平滑与域差异问题。CO₂在30秒的20/40/60帧分别改善6.34%/7.54%/8.67%，区间均在零以上；其余任务多数区间跨零，不能宣称通用长记忆必需。30秒60帧CO₂相对时间基线仍为−6.323%，区间[−29.025,14.125]%，五炉有正增益。

**保留历史统计表达，但历史收益不能作为复杂时序模型必然有效的证据。** 本轮没有比较所有家族各自的历史组合，也没有优化F0历史；结论只覆盖已登记的低维家族选择策略。

![History comparison](../figures/P203_history.png)

Figure P203. Prediction performance versus causal history length, for the training-selected low-dimensional feature family in each outer fold. Upper panels compare with matched time baselines; lower panels report NRMSE.

## 6. 训练选择策略、逐炉稳定性与快速变化

CO训练策略选30秒三折、60秒七折；CO₂选30秒九折、15秒一折。该选择表示在候选中相对损失较低，不表示其改善大于零，更不表示统一物理时间。CO的十个内层策略分数均大于1；CO₂也有多折大于1。它们可以在所有候选都输给T时选出一个相对较好的光谱方案。

表4. Train-selected policy evaluated on raw observations. The time baseline is matched separately to each heat's selected prediction target.

'''
    rows=[]
    for gas in ['co','co2']:
        z=d[(d.stage=='D')&(d.gas==gas)&(d.family=='selected')&(d.evaluation_label=='raw')];base=[]
        for _,r in z.iterrows():base.append(d[(d.stage=='B')&(d.gas==gas)&(d.family=='T')&(d.outer_test==r.outer_test)&(d.horizon_s==r.horizon_s)].iloc[0])
        for name,a in [('matched_time',pd.DataFrame(base)),('selected_spectra',z),('time_plus_spectra',d[(d.stage=='D')&(d.gas==gas)&(d.family=='time_plus')&(d.evaluation_label=='raw')])]:
            rows.append(dict(gas=gas,probe=name,MAE=a.mae.mean(),RMSE=a.rmse.mean(),R2=a.r2.mean(),NRMSE=a.nrmse.mean(),rapid_RMSE=a.rapid_rmse.mean()))
    text+=table(pd.DataFrame(rows))
    text+='''
时间加光谱探针在固定的纯光谱所选家族/维数/窗口/正则下重拟合，CO相对纯光谱下降，但仍弱于T；CO₂也无稳定改善。其并未独立优化“时间+光谱”所有参数，因此结论是**本轮条件探针未证明增量信息**，不是已证明任意条件模型都不可能有效。

表5. Per-heat prediction errors for the training-selected spectral policy on raw labels. Every heat is shown; gains use its own target-matched time baseline.

'''
    z=d[(d.stage=='D')&(d.family=='selected')&(d.evaluation_label=='raw')]
    text+=table(z[['outer_test','gas','horizon_s','history','mae','rmse','r2','nrmse','gain_percent','rapid_rmse']])
    text+='''
CO最差NRMSE炉为6B03205（1.166），而最大相对基线退化发生在6C02058（−370.599%），因为该炉T很强。这解释了宏平均配对改善−74.899%比“两个宏RMSE相除”的退化幅度更大；没有删掉这个失败炉。CO₂最差为6C02058，NRMSE 1.553、R² −2.122。CO仅两炉、CO₂五炉超过其各自T；配对改善95%炉级区间分别为[−151.992,−21.327]%和[−31.622,12.849]%。CO₂不确定性跨零，十炉样本不足以声称稳定收益。

快速变化区间CO策略RMSE 11.815，匹配T为8.750；CO₂为4.137，T为3.912。总体平滑误差没有掩盖一个已获成功的突变预测器；中位和最差炉预测曲线可见幅值与形状失配。快速区间通过训练阈值选出，不按测试曲线挑“有利时间段”。

![Heat stability](../figures/P204_heat_stability.png)

Figure P204. All ten held-out heats under the train-selected task policy, with matched time, pure-spectrum and time-plus-spectrum predictions.

![Prediction cases](../figures/P205_prediction_curves.png)

Figure P205. Median and worst held-out cases by pure-spectrum NRMSE, selected only for display. Curves use measurement timestamps and the common support; they do not select or retrain a model.

## 7. 第一问与第二问的实际继承

第一问提供原始/离线重构接口、可靠实际波长和顶码语义。第三问独立因果候选只在当前谱邻域与过去5帧共同支持的孤立偏差处替换；未来扰动不改变此前任何输出，65535与邻域保护防止把顶码当普通尖峰。本轮只替换91个像素，与第一问1043点离线修复仅重合4点；二者定义和信息条件不同，不能以低重合率否定任一方法，也不能把91点宣称物理异常真值。

对照固定D原始输入选出的所有设置，分别重拟合原始、因果处理、第一问离线重构及清洗标签训练。离线重构明确只作诊断；不得纳入正式实时预测成绩。表中clean是第二问V2离线清洗标签，不自动成为更真实的独立测量。

表6. Locked input and label diagnostics, evaluated on both raw and cleaned gas labels. Hyperparameters are inherited from the raw-selected policy.

'''
    diag=m[m.stage=='D'];text+=table(diag[['gas','family','evaluation_label','macro_mae','macro_rmse','macro_r2','macro_nrmse','macro_gain_percent']])
    text+='''
因果/离线/清洗训练与原始成绩差别很小，均未改变成败结论；不应将跨炉预测失败归咎于少量异常值。标签评价对全部11,799个有限目标保留计分，不删除异常掩码点；另列未标异常与标异常误差。D所选目标下CO标异常50点、未标11,749点，CO₂为31与11,768点。掩码表示V2算法标记，不等于所有点都被数值替换；完整逐炉计数与子集误差在`outer_metrics.csv`。没有有效点或异常点的子集以空指标表示，不补零；本轮各快速区间均有样本。

第二问只取训练炉`delay_*_valid_mask`接受的观测窗口；十炉总体CO仅13窗，CO₂仅11窗，外层各自再排除测试炉。训练中位映至CO 15/20/25/30秒、CO₂5/10/20秒。该响应参考策略的配对改善为CO −93.473%、CO₂ −30.179%，并未产生预测优势。第二问“供氧响应—烟气”窗口时差与第三问“光谱—未来烟气”的变量关系不同，**它提供候选时间范围参考，没有验证有效提前量先验**。不读取测试炉事后时差来设定任务，不修改第二问模型，也不使用其离线时间重构结果作为在线输入。

## 8. PLS贡献与文献使用边界

保存零提前量十个独立训练折的PLS投影与标准化回归系数；图P206展示系数中位数及四分位区间。相关通道的系数可互相补偿，多目标投影也因炉间分布而改变；谱线尖峰不能据此命名元素或推断因果机制。单/联合PLS维数选择与性能对照是本轮可检验贡献，未建立可靠物理谱线归属。

![PLS coefficients](../figures/P206_pls_contribution.png)

Figure P206. Median and interquartile ranges of normalized PLS coefficients across training folds at zero lead; these are model associations, not elemental or causal assignments.

继承Phase 1九篇文献笔记及其五篇已得全文、四篇未得全文的状态。Gao用于映射、FFT及时间关联背景，An用于物理特征与训练内时间关系的启发；光谱建模比较论文支持全谱/PLS/波段比较；VTR仅保留时间重构与回归共同作用的思想。缺失全文不填造算法。本轮没有补加FFT、元素线、iPLS或TDPCM：首轮失败与跨炉迁移及强时间趋势相容，异常处理不能挽回；继续按外层结果追加筛选再称独立验证不成立。上述候选并未被证明无效，若今后研究应另登记探索与验证范围。

## 9. 验收答案与后续候选

1. **保留哪些表达？** CO保留F1-P及等宽F1控制；CO₂保留F0控制、F2/F3-J低维候选。没有统一赢家；不把外层F0微小领先用于重选本轮策略。
2. **两气体独立选择吗？** 是。CO稳定选择宽带统计，CO₂低维选择不稳定；联合PLS未统一改善两者。
3. **超越时间趋势吗？** 未通过。所有登记的固定任务平均改善为负，条件信息探针也未显示稳定收益。
4. **有实用正向提前量吗？** 未验证。30/60秒是部分训练策略的相对选择，不能据绝对RMSE较低宣称实用，更不能解释成传输时间。
5. **历史是否必要？** 对改善CO光谱模型有明确依据，短历史即可稳定获益；CO₂只在30秒中等历史下有较一致改善。历史仍不足以跨过T。
6. **应立即引入TCN/VTR等复杂方法吗？** 不应。首要候选是继续保留T与F0/F1轻量控制；若后续另行授权，可先登记训练域迁移、时间残差预测或更充分独立调参的时间+光谱模型，以验证条件增量，再决定TCN。VTR需要比当前窗口响应参考更有支撑的时间异质性假设；混合专家需要独立的训练炉分组/迁移证据。本轮不实现、不自动启动。

这些结论将“历史相对光谱单帧有效”与“光谱超过已知时间趋势”分开；前者部分通过，后者尚未通过。没有为了预设复杂模型而删失败炉、改标签口径或调测试炉时差。

## 10. 数值交付、复现与局限

67,500条内层候选—验证炉记录，1,960条逐炉评价；10份完整外层预测NPZ和选择JSON、炉级宏平均及配对历史收益、PLS投影和系数均保留。六组科研图含PNG/SVG/PDF、真实Times New Roman字体核验、PDF嵌入字体检查和一份版宽检查预览；图题保留为本文可编辑正文，不烧入正式图片。图中包含所有炉、失败炉及误差区间，数据源见图集索引。

复现入口为`python -m problem3.phase2.src.run`，依赖与输入前提见`../README.md`；仅Phase 2目录为当前新增正式成果。防泄漏单元测试涵盖独立线性代数校验、测试炉输入/标签污染不改变拟合、未来光谱扰动不改变历史与因果输出、顶码保护及共同源范围。独立验收重算所有1,960行预测误差、训练尺度和原始标签配对改善，检查每个内层候选有九个完整验证炉、训练选择可从内层表重算，以及冻结文件哈希未变。

限制包括只有十个独立炉次、共同支持不覆盖初末边界、固定零提前量维数可能限制远期任务、C只研究一种训练所选低维家族的历史、时间+光谱未独立完整调参、PLS2未按原文算法代码复现、清洗/离线重构不具实时条件。均已预登记或明确独立诊断，不将局限改写为确定的物理解释。完整测试与审计实测见`../audit/`，提交号由最终Git提交报告；本轮不推送远端。
'''
    # Fit scope is reconstructed from the actual complete run, not assumed.
    scopes=json.loads((P2/'audit/fit_scope.json').read_text())['fit_sets'];n8=sum(len(t)==8 for t in scopes);n9=sum(len(t)==9 for t in scopes)
    text=text.replace('{{FIT_SCOPE}}',f'共{len(scopes)}个，分别为{n8}个八炉集合与{n9}个九炉集合')
    (P2/'reports/Phase2研究报告.md').write_text(text)

if __name__=='__main__':run()
