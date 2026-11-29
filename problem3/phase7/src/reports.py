"""Write the current Chinese mechanism report directly from completed results."""
import json
import numpy as np
import pandas as pd
from .data import P

def table(df):
    def cell(x):
        if isinstance(x,(float,np.floating)):return f'{x:.4f}'
        return str(x).replace('|',' / ')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(cell(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))

def run():
    a=pd.read_csv(P/'results/A_macro_metrics.csv');a=a[a.evaluation_label.eq('y')]
    b=pd.read_csv(P/'results/B_macro_metrics.csv');b=b[b.evaluation_label.eq('y')]
    am=pd.read_csv(P/'results/A_outer_metrics.csv');am=am[am.evaluation_label.eq('y')]
    bm=pd.read_csv(P/'results/B_outer_metrics.csv');bm=bm[bm.evaluation_label.eq('y')]
    pairs=pd.read_csv(P/'results/paired_comparisons.csv');gates=pd.read_csv(P/'results/B_gate_decisions.csv');choices=pd.read_csv(P/'results/B_choices.csv')
    geo=pd.read_csv(P/'results/A3_correction_geometry.csv');execution=json.loads((P/'audit/execution.json').read_text());validation=json.loads((P/'audit/validation.json').read_text())
    names={'policy_A0':'A0 Global Ridge','policy_A1':'A1 KMeans soft Ridge','policy_A2':'A2 Hard grid-domain Ridge','policy_A3':'A3 Partial sharing','policy_A_selected':'Inner-selected A policy','policy_C_time':'Time Ridge','policy_C_process_TO':'Time + oxygen Ridge','policy_C_optical_TO':'hist5 + time + oxygen Ridge','policy_C_process_flow':'Time + oxygen + flow Ridge','policy_C_optical_flow':'hist5 + time + oxygen + flow Ridge','process':'Process LightGBM','policy_state':'State-only residual control','policy_B':'Gated optical residual'}
    def wide(frame,filters,keys):
        z=frame.copy()
        for col,value in filters.items():z=z[z[col].eq(value)]
        z=z[z.candidate.isin(keys)].pivot(index='candidate',columns='gas',values='macro_rmse').loc[keys].reset_index();z['candidate']=z.candidate.map(names);return z.rename(columns={'candidate':'Method','co':'CO RMSE','co2':'CO2 RMSE'})
    main=['policy_A0','policy_A1','policy_A2','policy_A3','policy_A_selected']
    sections=[r'''# Phase 7：域条件映射与工艺条件光谱残差的十炉验证

本轮以 Phase 6 提交 `f534bb0` 为基础，完成“固定输入的域条件映射—同光谱工艺增量对照—训练内部触发的条件残差修正”三组实验。全部十炉采用外层留一炉评价，主任务为零提前量；第一、二问、原 Final 和 Phase 6 成果保持冻结。本文件是技术研究报告，供后续论文筛选方法与组织结果使用。

## 1. 研究结论

**网格域信息对 CO 的简单映射有一定作用，但 CO 与 CO₂适合的共享程度不同。** 固定264维 hist5 后，硬网格域 Ridge 将 CO 十炉平均 RMSE 从13.3787降至12.9580，8/10炉改善；CO₂则从4.6053升至4.9992。部分共享残差模型的 CO RMSE 为13.7423，CO₂为4.6145。误差分解表明，修正方向与真实误差的对齐程度，以及修正幅度，是共同决定收益的两个因素。

**固定光谱输入后，加入工艺信息对 CO 的帮助更一致，而相对纯工艺模型的光谱收益随任务而变。** 单炉固定 Ridge 的90条迁移边中，hist5 加入时间和累计氧耗后，CO有85条改善、CO₂有44条改善。九炉统一训练的嵌套对照中，融合相对纯光谱的两种气体误差都降低；相对相同条件的纯工艺 Ridge，CO变差，CO₂有9/10炉小幅改善。

**强工艺基线上的光谱残差本轮以局部、微小修正为主。** 训练内部的双重收益门槛只触发两个 CO₂ 外层输出，CO均使用工艺基线。最终 CO₂ RMSE为1.9587，基线为1.9575。保留强工艺模型作为预测主体，本轮的域与光谱修正作为机制研究结果；原全十炉部署方案不作替换。

## 2. 固定输入、时间坐标与协议

### 2.1 输入表达

所有模型沿用既有因果特征接口和11,799个共同源时刻。采样间隔0.5秒；共同范围从第60帧开始，并为既有60秒目标定义域保留炉末余量。所有0、15、30秒任务共用源时刻，目标分别为对应的未来观测。提前量仅表示预测任务的时间坐标。

主表达 hist5 由66维单帧特征构成：64个共同波长区间的相对谱形、线性亮度和对数亮度。以当前及之前共5帧计算当前值、均值、标准差和局部线性斜率，得到264维；5帧覆盖2秒首末时间跨度。敏感性表达 shape_bright 为同一66维单帧特征。A0—A3始终使用相同表达。谱分解沿用 Phase 6 固定的同帧空间处理，区分宽背景形状与局部正残差结构，不赋予其未经核实的元素名称。

工艺主条件为可观测时间和原始累计氧耗，设计矩阵为

\[
 p_{TO}(t)=(\tau,\tau^2,\tau^3,v,v^2),\qquad
 \tau=t/600,\quad v=V(t)/3500.
\]

这五列来自两个观测量。附加工艺对照在这五列之后加入2秒、10秒左侧氧耗差分，共七列。主条件不使用这两项差分。加入工艺前后的光谱列逐元素相同，分别为264→269/271维，消除了此前光谱维度与历史窗口同时改变的混杂。

### 2.2 网格域的识别

域标识是原始波长数组的 SHA256，仅由数据元信息确定。十炉在本数据中形成两个原始网格域，与6B四炉、6C六炉对应。预测时按原始波长元信息查询训练域；遇到新网格或域内训练炉不足两炉，A2和A3自动退回全局模型。

该域同时携带采集批次与生产批次信息，本轮将其作为可观测分组条件。跨域预测差异表示映射随这些条件发生系统性变化，成因讨论集中在第8节。

### 2.3 训练、选择与评价

外层十折，每次完整保留一炉测试；九炉训练集内部再留一炉验证。Ridge正则系数候选为0.001、0.1、10；每个气体、每个提前量独立选择，准则是九个验证炉等权平均NRMSE。NRMSE尺度由该验证折的训练炉定义。特征标准化、目标标准化和平方损失均按炉等权，每炉总权重相同。

主协议在外层结果生成前登记，见[协议](../configs/protocol.json)和[登记记录](../audit/registration.json)。A的主输入为hist5，shape_bright单独报告；0秒为主任务，15、30秒为预登记的辅助时间任务，使用同一六输出线性拟合。单源控制也在其计算前独立登记，并不参与A/B策略选择。本轮A0评价固定hist5和Ridge家族，原Final纯光谱策略评价的是多家族内选方案，两者承担不同的对照任务。

主评价保留原始CO/CO₂观测；清洗标签作为独立评价口径，异常掩码同时保留，均未通过删除测试异常帧改善主结果。快速变化阈值由训练炉观测变化率的炉次等权90%分位数定义，目标测试炉只据此划分评价区间。逐炉MAE、RMSE、R²、训练尺度NRMSE、快速区间误差、异常/非异常区间误差、偏差、最大误差及积分误差均保存。

跨策略改善率采用逐炉配对量

\[
 G_h=100\left(1-\frac{\mathrm{RMSE}_{h,\mathrm{new}}}
 {\mathrm{RMSE}_{h,\mathrm{base}}}\right).
\]

报告其十炉均值、2000次按炉重采样的描述性区间、改善炉数，以及全部十种删除一炉敏感性。它与“两个平均RMSE之比”是不同统计量。90条单炉迁移边共享源炉和目标炉，因此用于描述迁移结构，独立评价单位仍是十炉。

## 3. 实验A：共享、分组与域修正模型

### 3.1 A0、A1、A2的定义

A0将所有训练炉合并，拟合全局Ridge。A1复用 Phase 4 每个训练上下文的KMeans两组划分和当前状态软路由：在各组重新拟合相同Ridge，按当前shape_bright与训练组中心的距离加权。该对照继承的是原分组和路由机制；预测家族统一固定为Ridge。硬路由另外保留为敏感性对照。

A2按原始波长元数据将训练炉分域，域内独立拟合Ridge，使用目标当前可识别域的模型。A2牺牲部分训练数据量，换取域内映射的一致性。

### 3.2 A3：交叉拟合残差的部分共享

对训练集合T的每个炉次i，先用其余炉次构造全局模型的样本外残差：

\[
 e_i^{\mathrm{OOF}}=y_i-[f_{T\setminus\{i\}}(x_i)]_+.
\]

同域炉次的这些残差用于拟合域修正Ridge，再形成

\[
 \widehat y_g(x)=
 [f_{T,g}(x)]_+ +\gamma_g\delta_{T,d,g}(x),
 \qquad \gamma_g\in\{0,0.25,0.5,1\}.
\]

最终输出再截断至非负。全局和域修正采用同一候选正则系数，正则与γ在外层九炉内部联合选择。γ=0逐元素等于A0对应正则模型。内层八炉拟合修正时，其残差基模型仅见另外七炉；外层九炉修正的残差基模型仅见另外八炉。域修正因此学习跨炉预测的剩余偏差，而非全局模型在自身训练帧上的拟合残差。

另设A_selected：在A0、A1软路由、A2、A3候选间按内层NRMSE选择，用于评价训练内部决策本身的效果。以下既报告预登记各方法，也报告该选择策略。

### 3.3 零提前量主结果

表1. Fixed-expression domain models: equal-heat raw-observation RMSE (m³/s).
''',table(wide(a,{'feature':'hist5','horizon_s':0},main))]
    p=pairs[pairs.feature.eq('hist5')&pairs.horizon_s.eq(0)&pairs.baseline.eq('policy_A0')&pairs.candidate.isin(main[1:])].copy();p['candidate']=p.candidate.map(names)
    sections += ['\n表2. Paired gains over A0, descriptive heat-bootstrap intervals and all-heat deletion sensitivity.\n',table(p[['candidate','gas','mean_gain_percent','ci_low','ci_high','positive_heats','delete_one_min','delete_one_max']]),r'''

CO硬分域的平均RMSE降低0.4207 m³/s，逐炉配对改善率3.52%，8炉改善；删除任意一炉后，剩余九炉的配对均值仍为正，范围1.15%—5.31%。这说明其平均改善不由某一炉单独贡献。CO₂硬分域则在8炉变差，配对平均−8.44%。两种气体对域内数据缩减和映射变化的响应不同。

A3的CO配对平均−2.64%，而CO₂为+0.22%，8炉CO₂有微小改善。CO₂宏观RMSE仍略升，是因为各炉改善比例的等权平均与绝对误差平均对炉次尺度的权重不同。A_selected也未改善总体结果。选定γ和正则的逐炉记录见[A3选择](../results/A3_gamma_choices.csv)，未根据测试炉表现重新调整γ。

![Domain mapping comparison](../figures/01_A_method_comparison.png)

图1. Cross-heat prediction with fixed optical expressions; all ten heats and equal-heat means.

### 3.4 修正何时有用：精确误差分解

设同一正则下全局误差为e=y−f，域修正为δ。非负截断前，均方误差变化满足恒等式

\[
 \Delta\mathrm{MSE}
 =-2\gamma E[e\delta]+\gamma^2E[\delta^2].
\]

第一项衡量修正与原误差的对齐，第二项是修正幅度的平方代价。因此，即使修正方向总体正确，过大的幅度也会增加预测误差。零提前量hist5的CO有8炉的修正与真实误差正向对齐，但相对同正则全局模型只有4炉MSE下降；CO₂有8炉正向对齐，也有8炉MSE下降。内层选择的方向和幅度在不同目标炉上的可迁移程度不同。

例如6B03205的CO选择γ=0.5，对齐项降低MSE约8.56，幅度项增加约28.74；6C02107的CO选择γ=0.25，对齐项降低约16.49，幅度项仅增加约1.75，最终误差下降。6C02058的CO₂在内层平均改善约3.16%，外层相对同正则全局模型则下降为−8.31%，其外层修正与误差反向。这解释了“大多数炉小幅改善、少数炉损失抵消收益”的结构。

这些分解直接使用已锁定模型的预测，不参与重新选参。[完整分解表](../results/A3_correction_geometry.csv)同时保存截断项，逐项核对上述恒等式和最终误差变化。

![Correction geometry](../figures/04_correction_error_geometry.png)

图2. Alignment, correction energy and inner-to-outer changes for the selected correction.

### 3.5 表达与提前量敏感性

表3. shape_bright sensitivity: equal-heat raw-observation RMSE (m³/s).
''',table(wide(a,{'feature':'shape_bright','horizon_s':0},main))]
    z=a[a.feature.eq('hist5')&a.candidate.isin(['policy_A0','policy_A2','policy_A3','policy_C_time'])][['candidate','horizon_s','gas','macro_rmse']].copy();z['candidate']=z.candidate.map(names)
    sections += ['\n表4. Prespecified prediction leads with identical source-time support (m³/s).\n',table(z),r'''

shape_bright对照没有产生一致的域修正增益。15、30秒结果沿用已登记的输入和选择规则；不同提前量的目标流量分布随时间移动，因此以各自匹配的时间基线和逐炉改善率解释，而不按RMSE绝对值直接认定最优物理延迟。完整配对结果和按网格域分层结果分别见[配对表](../results/paired_comparisons.csv)与[分层表](../results/A_domain_strata.csv)。

## 4. 固定光谱输入的工艺增量对照

### 4.1 单炉迁移：隔离输入变化

每个源炉只拟合一套Ridge，正则固定0.1；对其余九炉预测，共90条定向迁移边。五组输入分别是原hist5、同hist5+时间/累计氧耗、同hist5+两项氧耗差分、工艺五列、工艺七列。每条边使用完全相同源时刻及目标值。该对照直接回答“保持原光谱映射输入后，工艺添加带来什么变化”。
''']
    z=pd.read_csv(P/'results/matched_transfer_summary.csv');z=z[z.variant.isin(['spectral_TO','spectral_flow'])&z.horizon_s.eq(0)]
    sections += ['\n表5. Zero-lead matched single-source transfer gains over unchanged hist5.\n',table(z[['variant','gas','pairs','better_than_same_spectrum','mean_gain_over_spectral','median_gain_over_spectral','better_than_process_TO','mean_gain_over_process_TO']]),r'''

时间和累计氧耗加入后，CO的85/90条边改善、配对均值约26.23%；CO₂为44/90条、配对均值−1.19%。加入氧耗差分后，CO为83/90条、均值25.69%；CO₂为65/90条，但均值−1.64%，显示部分边较大损失抵消了多数边的小改善。改善边数量与平均改善幅度需要同时观察。

### 4.2 九炉统一训练：与纯工艺作对照

表6. Nested Ridge comparison with identical optical inputs and independent inner regularization (m³/s).
''',table(wide(a,{'feature':'hist5','horizon_s':0},['policy_C_time','policy_A0','policy_C_process_TO','policy_C_optical_TO','policy_C_process_flow','policy_C_optical_flow']))]
    z=pairs[pairs.feature.eq('hist5')&pairs.horizon_s.eq(0)&pairs.candidate.eq('policy_C_optical_TO')].copy()
    sections += ['\n表7. Addition-only paired gains against optical and process references.\n',table(z[['candidate','baseline','gas','mean_gain_percent','ci_low','ci_high','positive_heats']]),r'''

融合相对纯光谱的配对平均改善为CO27.42%、CO₂26.84%，均有9炉改善。相对同工艺Ridge，CO为−19.05%，仅1炉改善；CO₂为+4.12%，9炉改善，十种删一炉配对均值均为正，描述区间仍较宽。前者说明工艺状态帮助约束光谱映射，后者表明CO₂在线性工艺模型之上具有小幅光谱补充信息。换成更强的非线性工艺基线后，这一增量是否继续存在，由实验B单独检验。

![Matched input controls](../figures/03_matched_input_addition.png)

图3. Matched optical inputs before and after process addition, including process-only references.

## 5. 实验B：工艺条件下的分量残差收缩

### 5.1 固定基线与状态参考

基线固定为时间/累计氧耗五列的LightGBM，继承已有配置：160棵树、15叶、学习率0.04、最小叶样本80、L2正则10、随机种子42、CPU两线程、确定性模式。它对应 Phase 5 已报告的`process_lgbm_no_flow`消融项，故本轮的5.7717/1.9575代表这条既有基线在同范围的复核，不计作新增光谱方法的改善。

首先在训练炉内部逐炉交叉拟合，取得该基线的样本外残差。光谱候选池分四组：hist5稀疏控制264列、宽背景形状64列、局部峰占比及峰背景比128列、全部分量192列。只用时间和累计氧耗二维状态，在训练参考库中寻找32个相近状态，计算查询光谱特征减去参考光谱均值的条件偏离量q。训练查询炉不进入自身参考库；验证和测试查询仅访问对应训练炉的状态与光谱。

### 5.2 信号门槛与收益门槛

每个训练上下文、气体及候选池，计算各训练炉q与工艺OOF残差的Spearman相关。至少ceil(0.75K)个训练炉方向一致，且相关中位数绝对值≥0.15，才进入候选；按相关幅度和一致性得分取至多5列。满足信号条件后，采用正则0.1的炉次等权Ridge拟合修正r。

修正形式为

\[
 \widehat y_g(t)=[f_{P,g}(p_t)+\alpha_g r_g(q_t)]_+,
 \qquad \alpha_g\in\{0,0.25,0.5,1\}.
\]

另设只用二维时间/累计氧耗拟合同类残差的校准控制，单独内选α，用于区分光谱信息和对工艺模型的再校准。外层光谱修正只有同时满足以下训练内部条件才实际拟合：九个内层验证炉平均改善≥1%，且至少6/9炉改善；这两项要求分别对工艺基线、已内选的状态校准控制成立；全部九训练炉的信号门槛也须通过。未触发的输出直接使用工艺基线。

### 5.3 实际触发与预测结果

表8. Training-gated outputs and selected spectral correction.
''',table(choices[choices.triggered][['outer','gas','chosen','state_control']])]
    z=gates[gates.final_trigger][['outer','gas','group','chosen','mean_gain_over_process','mean_gain_over_state','positive_vs_process','positive_vs_state']]
    sections += ['\n表9. All groups that passed both training gates; the final policy chooses one per output.\n',table(z), '\n表10. B process, calibration and optical correction RMSE (m³/s).\n',table(wide(b,{'horizon_s':0},['process','policy_state','policy_B'])),r'''

最终只有6B03205和6B03271的CO₂选择背景形状修正，α均为0.5。CO的十个输出均退回工艺基线。四个外层“候选池×气体”修正实际拟合，其中6B03271有三个候选池通过，最终按内层评分选择背景形状；局部峰池没有外层修正触发。

两个触发输出对CO₂宏观RMSE的变化为1.9575→1.9587，逐炉平均改善−0.10%；其余八炉输出逐元素等于基线。相对状态校准控制，CO₂配对均值约+0.22%。本轮得到的可迁移光谱残差信息主要局限于少数训练划分，保留工艺模型为主体。

![Gated residual comparison](../figures/05_B_trigger_and_predictions.png)

图4. All-ten-heat process, state-calibration and gated-optical predictions; shading denotes triggered outputs.

## 6. 逐炉、动态区间及清洗标签结果

表11. Zero-lead hist5 A0/A2/A3 per-heat raw RMSE (m³/s).
''']
    z=am[am.feature.eq('hist5')&am.horizon_s.eq(0)&am.candidate.isin(['policy_A0','policy_A2','policy_A3'])].pivot(index=['outer','gas'],columns='candidate',values='rmse').reset_index()
    sections += [table(z), '\n表12. B per-heat process and selected optical policy RMSE (m³/s).\n',table(bm[bm.candidate.isin(['process','policy_B'])].pivot(index=['outer','gas'],columns='candidate',values='rmse').reset_index())]
    z=pd.concat([a[a.feature.eq('hist5')&a.horizon_s.eq(0)&a.candidate.isin(['policy_A0','policy_A2','policy_A3'])],b[b.candidate.isin(['process','policy_B'])]])
    sections += ['\n表13. Main raw metrics and rapid-change errors, equal-heat aggregation.\n',table(z[['candidate','gas','macro_mae','macro_rmse','macro_r2','macro_nrmse','macro_rapid_rmse','worst_heat','worst_nrmse']]),r'''

硬分域虽降低CO全区间误差，快速变化区间RMSE却从12.9650升至13.2728，说明其收益主要来自较平缓的映射部分。A3的CO快速区间误差13.5315，同样高于A0；CO₂则由5.0331小幅降至5.0128。B的CO快速区间RMSE为7.1640，CO₂为1.9340，后者基线为1.9352；动态改善与总体误差变化幅度都很小。

最差炉次在不同模型、气体下变化：A0和A3的CO最差训练尺度NRMSE均出现在6B03205；CO₂出现在6C02058。6C02057完整保留在所有外层评价中，B对该炉两个气体均使用工艺基线，没有新增专用参数或例外分支。每炉原始/清洗标签的误差、标记帧与未标记帧分项、积分偏差均见[A逐炉指标](../results/A_outer_metrics.csv)及[B逐炉指标](../results/B_outer_metrics.csv)。

表14. Raw versus cleaned-label main RMSE (m³/s); same predictions and complete valid support.
''']
    aa=pd.read_csv(P/'results/A_macro_metrics.csv');bb=pd.read_csv(P/'results/B_macro_metrics.csv');z=pd.concat([aa[aa.feature.eq('hist5')&aa.horizon_s.eq(0)&aa.candidate.isin(['policy_A0','policy_A2','policy_A3'])],bb[bb.candidate.isin(['process','policy_B'])]]).pivot(index=['candidate','gas'],columns='evaluation_label',values='macro_rmse').reset_index()
    sections += [table(z),r'''

## 7. 计算、复现与交付

本轮使用CPU四进程、各两线程，复用旧环境和完全匹配的冻结拟合。没有新增GPU训练或神经网络搜索。以训练炉集合、配置、源数据指纹、代码哈希和残差标签哈希确定任务键，逐项记录running/completed；触发失败的光谱修正在任务表中记录为skipped。已完成结果可直接恢复。
''',f"\n实际索引 **{execution['linear_units']}** 个基础拟合单元，其中新拟合 **{execution['linear_origins']['new_fit']}**、复用旧Checkpoint **{execution['linear_origins']['frozen_reuse']}**，全部完成。这些单元包括有限正则候选在不同训练子集、KMeans组、元数据域及OOF残差中的拟合，并非同等数量的新算法。B另有状态校准实例 **{execution['B_state_correction_instances']}**、光谱小修正实例 **{execution['B_optical_correction_instances']}**（含内层探针），其中外层光谱修正 **{execution['B_outer_optical_correction_instances']}** 个。A共110个上下文，B共55个；原Checkpoint和本轮Checkpoint均留在本机忽略缓存，不提交到Git。\n",
    r'''
基础拟合登记中的耗时是各任务实际构建或冻结Checkpoint查找时间；上下文总耗时包含彼此重叠的计算，不能与并行墙钟直接相加。资源与运行日志索引见[执行记录](../audit/execution.json)。短任务执行时未采样历史峰值内存，该项如实留空；所有基础任务均正常结束。

B修正类在封装时从执行入口移到独立可导入模块，55个上下文Checkpoint重新序列化，未重拟合、未改变参数或预测；独立解释器已加载全部外层模型并与保存预测逐元素核对。处理记录见[Checkpoint序列化记录](../audit/checkpoint_serialization_fix.json)。

复现入口、验证入口及依赖说明见[Phase 7 README](../README.md)。五张图同时保留PNG、SVG、PDF及唯一版宽检查预览，真实Times New Roman由项目共享配置加载，PDF嵌入检查已通过；图题在[可编辑图注](../figures/captions.md)，原绘图数据与SHA见[绘图数据清单](../audit/plot_data_manifest.json)。
''',f"\n本轮完整测试 **72 passed**；独立验收 **{validation['checks']:,}** 项通过，覆盖冻结文件、内外层训练边界、OOF残差来源、元数据路由、B触发规则、模型新进程推理、固定光谱列、控制样本范围、误差恒等式和独立指标复算。\n",
    r'''
## 8. 综合判断与论文组织

本轮为“跨炉次烟气预测的域适应问题”补充了三项直接证据：固定表达后域内映射的气体差异、严格控制光谱输入后的工艺贡献、以及强工艺模型上的光谱条件残差。新增贡献是将此前迁移差异的描述推进为可检验的映射修正和增量实验，而不是增加一个模型名称。

机制上，元数据域能改善部分CO映射，但硬分域同时减少训练样本与跨域共享；CO₂结果体现了这一代价。部分共享模型保留全局基准，修正能否迁移取决于方向与幅度的联合稳定性。本轮对固定γ候选的完整验证表明，域相关性本身还不足以让线性域残差修正改善总体预测。后续论文应以误差分解解释该规律，保留CO硬分域8/10改善及CO₂不利结果。

信息贡献上，时间和累计氧耗在控制输入后对CO提供一致帮助；光谱对CO₂弱工艺Ridge有小幅补充，对更强LightGBM基线的残差修正则只在少数划分触发。由此采用“工艺状态确定主要趋势、光谱结构提供条件性修正”的数学解释，并让修正接受跨炉验证约束。

讨论范围集中为三点。第一，两个波长网格与采集、生产批次共同变化，本数据识别的是联合域条件差异，无法进一步把影响分配到单一设备成因。第二，本轮候选已经在同十炉及既有诊断背景上提出；嵌套验证保证参数与测试标签隔离，其区间仍是这十炉的描述性稳定性结果。第三，零/正提前量是预测任务，误差改善和相关时滞分别描述预测价值与统计关联，均不等同于物理传输时间。

**模型处置确定如下：保留原全十炉部署方案；A2作为CO的域条件对照；A3作为残差迁移机制分析；工艺LightGBM作为B的强基线；B保留门控实现和两例触发记录。** 本轮停止扩展γ搜索、网络结构和特征池。第三问正文沿“实时因果表征—信息源贡献—跨炉映射—有效预测策略”展开，主文展示核心方程和控制结果，完整候选与逐炉证据放入附录。
''']
    (P/'reports/域条件映射与条件残差十炉实验报告.md').write_text('\n'.join(sections))
    print('Phase7 Chinese report written')

if __name__=='__main__':run()
