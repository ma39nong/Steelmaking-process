"""Competition manuscript: model, evidence, answer. No numerical pipeline changes."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import pandas as pd
from .delay_audit import write_csv

ROOT=Path(__file__).resolve().parents[2]
REPORTS=ROOT/'problem2/final/reports'


def relations_evidence():
    """Read the fixed supplementary study; never rerun statistics for writing."""
    from .final_text import table,LABELS
    folder=ROOT/'problem2/research/reference_relations/results'
    path=folder/'correlations.csv';frame=pd.read_csv(path)
    provenance=json.loads((folder/'provenance.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==next(r['sha256'] for r in provenance['outputs'] if r['path']=='correlations.csv')
    primary=frame[frame.block_seconds_requested==60];metrics={};evidence=[]
    def rows(expression,relation,transform,interval=0):
        q=primary[(primary.expression==expression)&(primary.relation==relation)&(primary['transform']==transform)&(primary.interval_s==interval)].sort_values('heat_id')
        assert len(q)==10 and q.heat_id.nunique()==10
        return q
    for gas in ['co','co2']:
        rel=gas+'_cumulative'
        for transform in ['level','detrended']:
            q=rows('levels',rel,transform);name=gas+'_cumulative_'+transform
            metrics[name]=float(q.pearson.median())
            evidence.append(dict(metric=name,aggregation='median of ten within-heat Pearson coefficients',value=metrics[name],conditions=10,condition='levels; separate linear time trends; '+transform,source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for interval in [10,20]:
            q=rows('increments',rel,'detrended',interval);name=f'{gas}_increment_{interval}'
            metrics[name]=float(q.pearson.median());metrics[name+'_min']=float(q.pearson.min());metrics[name+'_max']=float(q.pearson.max())
            evidence.append(dict(metric=name,aggregation='median of ten within-heat Pearson coefficients',value=metrics[name],conditions=10,condition=f'nonoverlapping {interval} s increments; remove separate linear time trends of increment series',source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for interval in [10,20]:
        co=rows('increments','co_cumulative','detrended',interval).set_index('heat_id').pearson
        co2=rows('increments','co2_cumulative','detrended',interval).set_index('heat_id').pearson
        assert int((co2>co).sum())==9 and list(co2[co2<=co].index)==['6C02057']
    level_rows=[]
    for heat in sorted(primary.heat_id.unique()):
        for rel in ['co_instantaneous','co2_instantaneous','co_cumulative','co2_cumulative']:
            a=rows('levels',rel,'level').set_index('heat_id').loc[heat];b=rows('levels',rel,'detrended').set_index('heat_id').loc[heat]
            level_rows.append([heat,LABELS[rel],f'{a.pearson:.3f} → {b.pearson:.3f}',f'{a.spearman:.3f} → {b.spearman:.3f}'])
    local_rows=[]
    for heat in sorted(primary.heat_id.unique()):
        for gas in ['co','co2']:
            for interval in [10,20]:
                a=rows('increments',gas+'_cumulative','level',interval).set_index('heat_id').loc[heat]
                b=rows('increments',gas+'_cumulative','detrended',interval).set_index('heat_id').loc[heat]
                ci=lambda key: f'[{b[key+"_low"]:.3f}, {b[key+"_high"]:.3f}]' if pd.notna(b[key+'_low']) else '时间支持不足'
                local_rows.append([heat,gas.upper(),interval,f'{a.pearson:.3f} → {b.pearson:.3f}',f'{b.spearman:.3f}',ci('pearson'),ci('spearman')])
    t5=table(['炉号','关系','Pearson 原值→去趋势','Spearman 原值→去趋势'],level_rows)
    t6=table(['炉号','气体','增量间隔 s','Pearson 原值→去趋势','去趋势Spearman','Pearson条件95%区间','Spearman条件95%区间'],local_rows)
    return metrics,evidence,t5,t6


def research_evidence():
    folder=ROOT/'problem2/research/signal_fidelity/results'
    gas=pd.read_csv(folder/'gas_fidelity.csv');source=pd.read_csv(folder/'source_fidelity.csv');control=pd.read_csv(folder/'negative_controls.csv')
    evidence=[]
    def value(name,frame,field,condition,file):
        v=float(frame[field].median());path=folder/file
        evidence.append(dict(metric=name,aggregation='median',value=v,conditions=len(frame),condition=condition,
                             source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return v
    result={}
    for g in ['co','co2']:
        for method in ['acquisition_only','formal']:
            q=gas[(gas.domain=='raw_background')&(gas.gas==g)&(gas.duration_s==2)&(gas.amplitude_multiplier==.5)&(gas.acquisition=='grid_0.01')&(gas.method==method)]
            result[g+'_'+method]=value(g+'_'+method,q,'peak_ratio','2 s triangle; 0.5 whole-record gas SD amplitude; raw heat backgrounds; stored grid 0.01','gas_fidelity.csv')
    for method in ['formal','SG11']:
        q=source[(source.domain=='raw_background')&(source.duration_s==4)&(source.acquisition=='grid_0.01')&(source.method==method)]
        result[method+'_peak']=value(method+'_peak',q,'peak_ratio','4 s triangle; median background flow amplitude; integrate flow before cumulative acquisition; stored grid 0.01','source_fidelity.csv')
        q=control[(control.signal=='oxygen')&(control.acquisition=='empirical_hold')&(control.method==method)]
        result[method+'_ripple']=value(method+'_ripple',q,'constant_flow_ripple_cv','constant true flow 5 m3/s; ten recorded nonzero-update schedules as competing hold hypotheses','negative_controls.csv')
    spike=control[(control.signal.isin(['co','co2']))&(control.acquisition=='grid_0.01')]
    for method in ['formal','hampel_window5']:
        q=spike[spike.method==method];result[method+'_spike_detected']=int(q.corrupted_point_flagged.sum());result[method+'_spike_conditions']=len(q)
        evidence.append(dict(metric=method+'_spike_detected',aggregation='count',value=result[method+'_spike_detected'],conditions=len(q),
                             condition='one 10-SD gas logging spike per heat and gas; stored grid 0.01',source=str((folder/'negative_controls.csv').relative_to(ROOT)),sha256=hashlib.sha256((folder/'negative_controls.csv').read_bytes()).hexdigest()))
    path=ROOT/'problem2/final/results/raw_injection_validation.json';r=json.loads(path.read_text());rows=[v for h in r for v in h['rows']]
    result['spike_recall']=float(np.mean([v['recall'] for v in rows]));assert len(rows)==90
    evidence.append(dict(metric='historical_spike_recall',aggregation='mean',value=result['spike_recall'],conditions=len(rows),condition='10 heats x 3 signals x 3 seeds; 20 spikes per trial',source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    path=ROOT/'problem2/research/measurement_chain/results/background_trials.csv'
    chain=pd.read_csv(path);selected=chain[(chain.scenario=='known_addition')&(chain.duration_s==4)]
    for method in ['direct_flow','raw_counter_chain']:
        q=selected[selected.method==method]
        assert len(q)==1200 and np.array_equal(q.correct.to_numpy(),(q.accepted & (q.error_s.abs()<=1)).to_numpy())
        result[method+'_correct']=int(q.correct.sum());result[method+'_conditions']=len(q)
        evidence.append(dict(metric=method+'_4s_delay_correct',aggregation='count',value=result[method+'_correct'],conditions=len(q),
                             condition='4 s triangular paired addition; same gas injection and cleaning; accepted and absolute delay error <=1 s; conditions are not independent physical events',
                             source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    event_folder=ROOT/'problem2/research/real_event_validation/results'
    candidates=pd.read_csv(event_folder/'source_candidates.csv')
    unique=candidates.drop_duplicates(['heat_id','event_id'])
    pairs=pd.read_csv(event_folder/'previous_unique_pairs.csv')
    assert len(unique)==959 and (unique.other_sources_within_60s==0).sum()==0
    assert len(pairs)==4 and dict(pairs.method.value_counts())=={'v2':3,'events':1}
    assert (pairs.source_polarity==-1).all() and not pairs.validated_physical_match.any()
    for name,value,conditions,file in [('shared_source_candidates',len(unique),959,'source_candidates.csv'),('isolated_source_candidates',int((unique.other_sources_within_60s==0).sum()),959,'source_candidates.csv'),('event_candidate_pairs',len(pairs),4,'previous_unique_pairs.csv'),('physically_confirmed_pairs',int(pairs.validated_physical_match.sum()),4,'previous_unique_pairs.csv')]:
        path=event_folder/file
        evidence.append(dict(metric=name,aggregation='event audit count',value=value,conditions=conditions,condition='source candidates deduplicated across gases; candidates are not confirmed physical events',source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return result,evidence


def render(a,cfg,t):
    from .final_text import table
    e,evidence=research_evidence()
    r,re,ts5,ts6=relations_evidence();evidence.extend(re)
    compare=table(['导数估计','4 s供氧脉冲峰值保留中位数 / %','恒定流量伪波动中位数 / %'],[
        ['31点SG',f"{100*e['formal_peak']:.1f}",f"{100*e['formal_ripple']:.1f}"],['11点SG',f"{100*e['SG11_peak']:.1f}",f"{100*e['SG11_ripple']:.1f}"]])
    chapter=r'''# 基于稳健重构的转炉工艺量计算与烟气响应分析

针对累计耗氧量与烟气观测中的异常和离散更新，采用稳健重构、平滑微分及数值积分建立六类工艺曲线，并从耗氧进程和局部响应两个尺度分析供氧与排放的关系。

## 6.1 工艺变量与连续信号重构

采用附件1至附件10提供的十炉炼钢工艺数据，以0.5 s为时间采样间隔，提取累计耗氧量、CO和CO₂瞬时体积流量三个变量。对第 \(h\) 炉，令 \(t_i=0.5(s_i-s_0)\)，以 \(O_h(t)\) 表示累计耗氧量，\(C_{g,h}(t)\) 表示气体 \(g\in\{\mathrm{CO},\mathrm{CO_2}\}\) 的瞬时体积流量，单位分别为m³和m³/s。十炉记录时长为387–777 s，分别在各自观测区间内重构。

表1 十炉数据规模及耗氧、排放总量

'''+t['t1']+r'''
对每个工艺序列 \(x_i\)，在9点邻域 \(\mathcal N_i\) 中计算中位数与稳健尺度：

\[
m_i=\operatorname{median}_{j\in\mathcal N_i}x_j,\qquad
\sigma_i=1.4826\operatorname{median}_{j\in\mathcal N_i}|x_j-m_i|.
\]

当 \(|x_i-m_i|>6\sigma_i\) 时标记异常；局部尺度为零时，结合两侧平台和邻域尺度识别孤立尖峰，非有限值及负值同时剔除。利用其余观测构造PCHIP连续函数 \(\widehat O_h(t)\) 和 \(\widehat C_{g,h}(t)\)。该插值保持节点取值及局部单调形态，避免普通三次样条在平台和突变附近产生额外过冲，并对重构值施加非负约束。

'''+f'''9点Hampel在90组孤立尖峰注入试验中的平均召回率为{100*e['spike_recall']:.1f}%；在另一组20个已知强孤立尖峰对照中全部检出，5点窗口检出{e['hampel_window5_spike_detected']}个。9点窗口在该对照中具有更强的尖峰抑制能力，因此选用该参数进行连续信号重构。

在2 s低幅烟气响应试验中，CO与CO₂的峰值保留中位数由采集后的{100*e['co_acquisition_only']:.1f}%和{100*e['co2_acquisition_only']:.1f}%降至清洗后的{100*e['co_formal']:.1f}%和{100*e['co2_formal']:.1f}%。这一结果表明异常剔除同时削弱了短时响应，动态信息保留在6.4节进一步检验。具体注入条件见补充材料。

'''+r'''## 6.2 氧枪流量与烟气排放量

氧枪流量由累计耗氧量的平滑导数估计：

\[
\widehat q_h(t_i)=\max\left\{0,\operatorname{SGDeriv}_{31,3}[\widehat O_h](t_i)\right\}.
\]

采用31点、三阶Savitzky–Golay局部多项式，窗口首末跨度为15 s。原始累计耗氧记录约一半相邻值重复，正增量中位数约4.73 m³；直接差分会将离散更新放大为流量脉冲。平滑窗口因而需要兼顾动态保留与更新波动抑制。表2比较31点与11点方案的两项受控结果。

表2 SG导数估计的短峰保留与伪波动权衡

'''+compare+r'''
表注：两项指标来自不同受控条件，分别衡量4 s脉冲峰值保留与恒定流量下的伪波动；后者为估计流量标准差与真流量之比。采集保持机制为实验假设，详细设置见补充材料。

'''+f'''31点SG的恒定流量伪波动中位数为{100*e['formal_ripple']:.1f}%，低于11点方案的{100*e['SG11_ripple']:.1f}%；在另一组4 s脉冲试验中，两方案的峰值保留率分别为{100*e['formal_peak']:.1f}%和{100*e['SG11_peak']:.1f}%。缩短窗口改善短峰保留，同时增大恒定流量下的伪波动。综合流量稳定性与累计量一致性，选取31点SG进行流量重构，十炉反积分相对误差绝对值均小于0.08%。

'''+r'''烟气累计排放量定义为

\[
\widehat E_{g,h}(t)=\int_0^t\widehat C_{g,h}(u)\,\mathrm du,
\]

在采样节点采用复合梯形公式：

\[
\widehat E_{g,h}(t_i)=\sum_{j=1}^{i}
\frac{\widehat C_{g,h}(t_{j-1})+\widehat C_{g,h}(t_j)}{2}(t_j-t_{j-1}).
\]

累计量从记录起点计，单位为m³。十炉CO累计排放量均高于CO₂，各炉末端总量见表1。图1给出氧枪流量、累计耗氧量、CO与CO₂瞬时流量及累计排放量六类连续曲线；图2展示累计记录的更新结构和平滑导数的尺度差异。

![六类连续工艺曲线](../figures/ten_heats_six_process_curves.png)

图1 十炉氧枪流量、累计耗氧量与两种烟气的瞬时流量及累计排放量

![累计耗氧量与流量估计](../figures/oxygen_flow_review.png)

图2 累计耗氧记录的离散更新特征与不同SG窗口下的流量估计

## 6.3 累计耗氧量与四类烟气变量的关系

以累计耗氧量为自变量，分别研究CO、CO₂瞬时流量及其累计排放量。逐炉计算相关系数，通过共同趋势对照与局部增量区分全程进展和同段变化，再以耗氧进度分层和趋势拟合描述排放形态。

为识别累计变量共同增长的影响，构造末端总排放量相同的恒定速率参照

\[
E^{(0)}_{g,h}(t)=E_{g,h}(T_h)\frac{t}{T_h}.
\]

表3 四类耗氧关系的相关系数及恒定排放参照

'''+t['t2']+r'''
CO瞬时流量与累计耗氧量的Pearson系数为0.537–0.930，表现出明显的同向进程关系；CO₂相应为−0.199–0.249，单一线性关系较弱。两类累计排放与耗氧量高度相关，恒定排放参照的相关系数同样达到0.997–1.000。这表明即使排放速率恒定，共同累积也会形成高度相关。图3和图4分别展示瞬时流量与累计排放的关系。

进一步分别对累计耗氧量与累计排放量拟合线性时间趋势，以各自残差计算相关系数。CO的Pearson炉间中位数由@@co_cumulative_level@@降至@@co_cumulative_detrended@@，CO₂由@@co2_cumulative_level@@降至@@co2_cumulative_detrended@@；去趋势后的逐炉范围分别为−0.598–0.904和−0.250–0.869。共同时间趋势明显增强了累计量的原值相关，去趋势后关联强度及符号呈现炉次差异（附录表S5）。

![耗氧进度与瞬时烟气流量](../figures/oxygen_instantaneous_relationships.png)

图3 耗氧进度与CO、CO₂瞬时流量

![耗氧进度与累计排放](../figures/oxygen_cumulative_relationships.png)

图4 耗氧进度与CO、CO₂累计排放

在不重叠区间内计算 \(\Delta O\) 与 \(\Delta C_g\)、\(\Delta E_g\) 的相关，保留0.5、5和15 s结果，并补充10、20 s累计量增量。对跨度 \(\ell\)，定义 \(\Delta_\ell O_h(t)=O_h(t+\ell)-O_h(t)\) 与 \(\Delta_\ell E_{g,h}(t)=E_{g,h}(t+\ell)-E_{g,h}(t)\)，区间端点按时间轴插值定位。15 s尺度下，CO与CO₂累计增量的Pearson炉间中位数分别为0.356和0.596（图6、附录表S1）。

为检验局部增量自身的缓慢趋势，对两类增量分别移除线性时间趋势。10、20 s尺度下，CO的Pearson炉间中位数为@@co_increment_10@@、@@co_increment_20@@，CO₂为@@co2_increment_10@@、@@co2_increment_20@@。两个尺度上均有9炉的CO₂系数高于CO；例外为6C02057，其CO₂系数分别为−0.157、−0.146。20 s尺度的逐炉范围为CO −0.203–0.402、CO₂ −0.146–0.792（附录表S6）。因此，CO₂在当前数据的10–20 s尺度上表现出更强的同段耗氧—排放增量关联，但逐炉关联存在差异。

原值、去趋势和增量分别表征全程进展、线性时间进程之外的剩余关联与同段变化。上述结果区分了CO的总体进程相关和CO₂较强的局部增量关联；这些同段统计不等同于供氧引起烟气响应的因果关系或响应时滞。

为比较不同炉次的排放进程，定义无量纲耗氧进度

\[
p_h(t)=\frac{\widehat O_h(t)-\widehat O_h(0)}{\widehat O_h(T_h)-\widehat O_h(0)},
\]

将其划分为五个等耗氧阶段，作为进度统计区间而非操作记录标注的冶炼阶段。每段以排放积分增量除以持续时间得到平均流量，以 \(\Delta E_g/\Delta O\) 得到排放与耗氧的表观体积比。阶段边界由累计耗氧量插值定位，边界处同氧量平台取最后时刻。

表4 五个等耗氧阶段的烟气排放统计

'''+t['t4']+r'''
CO阶段平均流量中位数由第一阶段2.11 m³/s升至第三阶段42.61 m³/s，随后保持高位；CO₂在第二阶段达到19.58 m³/s，之后下降，呈先升后降的阶段特征。两种气体具有不同的耗氧进程形态，CO₂的阶段转折解释了其全程线性相关较弱的现象。

在 \(p\in[0,1]\) 内，用线性与二次多项式描述上述进程：

\[
f_1(p)=c_0+c_1p,\qquad f_2(p)=c_0+c_1p+c_2p^2.
\]

用两种多项式比较线性增长与阶段转折的描述能力，系数见附录表S2，跨炉验证结果见表5。

表5 线性与二次耗氧趋势的留一炉次验证

'''+t['t6']+r'''
CO瞬时流量的二次趋势将宏平均MAE由8.923降至6.204 m³/s，R²由0.596提高至0.792；CO₂的R²由−0.044提高至0.309，正R²炉数由2增至9。二次项有效刻画了CO₂阶段转折。累计CO₂的两种趋势MAE接近，增加二次项的跨炉收益较小。因此，以二次趋势刻画瞬时流量的阶段转折，以6.2节的积分结果确定累计排放总量。

阶段置信区间采用2000次整炉Bootstrap；趋势拟合使各炉总权重相等，并以留一炉次法评价跨炉表现。耗氧进度由末端耗氧总量归一化，故上述趋势用于观测进度区间内的离线描述。

![耗氧阶段统计](../figures/oxygen_stage_statistics.png)

图5 五个等耗氧阶段的烟气流量与排放耗氧体积比

![原值与增量相关](../figures/oxygen_trend_diagnostics.png)

图6 四类耗氧关系的原值与多尺度增量相关

## 6.4 不同氧枪流量下的候选时滞估计与可辨识性

以供氧变化与随后烟气变化的局部对应关系估计时滞。对 \(\widehat q_h\) 和 \(\widehat C_{g,h}\) 分别作一阶差分，并减去21点居中滚动中位数，得到动态分量 \(u_h\) 与 \(v_{g,h}\)。在121点窗口 \(W_k\) 内计算

\[
\widehat\tau_{g,h,k}=\underset{\tau\in\{0,0.5,\ldots,60\}}{\arg\max}
\operatorname{corr}\!\left(u_h(t),v_{g,h}(t+\tau)\right)_{t\in W_k}.
\]

正迟延表示烟气变化晚于供氧变化。窗口首末跨度60 s，中心每2.5 s移动一次。要求源窗口与未平移烟气窗口的动态标准差均不低于各自全炉标准差的5%，并保留最大相关系数不低于0.35、与相隔至少2.5 s竞争峰的相关系数差不低于0.05、且最优值不在搜索端点的估计。峰宽与显著性用于诊断，不参与筛选。

十炉共有2241个候选中心，CO通过13个，CO₂通过11个，比例分别为0.58%和0.49%。以全部候选中心的氧枪流量三分位数划分低、中、高流量，分层边界约为4.652和5.199 m³/s，两种气体使用相同边界。表6给出各层时滞的中位数、范围与覆盖情况。

表6 不同氧枪流量下的候选烟气时滞

'''+t['delaytable']+r'''
表注：各项均为窗口级候选估计，重叠窗口不作为独立事件计数。

事件级复核保留了原有24个接受窗口，但这些窗口存在时间重叠。959个共享氧枪源候选中，满足前后各60 s内无其他候选这一隔离条件的数量为0。已有4条事件候选配对中，3条来自局部互相关的事件适配，1条来自直接事件方法，均对应局部下降变化，未获得独立工艺记录对物理响应身份的确认。因此，表6的窗口数不作为独立物理事件样本，流量分层用于描述局部互相关的候选估计特征。

由表6可知，低、中、高流量区间内CO的候选时滞中位数分别为27.5、7.5和40.0 s，呈先减小后增大的非单调特征；CO₂的候选时滞中位数分别为7.5、15.0和36.5 s，表现为逐层增大。现有窗口级候选估计未呈现一致的流量增加、时滞减小趋势。其中，高流量区间的两类烟气估计均来自炉次6C02057，炉次差异与流量效应尚未分离。

'''+f'''进一步以真实炉次背景上的合成信号注入检验处理链的时滞恢复能力。在相同烟气注入与清洗条件下，4 s供氧脉冲直接叠加至流量序列时，{e['direct_flow_conditions']}组配对受控条件中有{e['direct_flow_correct']}组正确恢复时滞；将脉冲积分为累计耗氧量并经过重构后，正确恢复数降至{e['raw_counter_chain_correct']}组。该试验量化了累计量重构对已知短时动态及其时滞恢复的影响，测量对象是处理链恢复能力，而非真实工艺的物理时滞。

综合分层统计与事件复核，当前数据不足以判定氧枪流量与烟气物理响应时滞的函数关系；窗口候选的非单调变化既不确立也不否定题设的递减规律。由于缺少经确认的独立响应事件，固定、线性及反比例流量—时滞模型均不进行拟合。本文保留表6的候选估计，在第三问沿用原始时间轴，引入炉口光谱信息建立烟气预测模型。
'''
    for key,value in r.items():chapter=chapter.replace('@@'+key+'@@',f'{value:.3f}')
    assert '@@' not in chapter
    supplement=r'''# 问题二补充统计与验证

以下结果补充正文中的方法选择和关系分析。正文仅保留直接回答题目所需的模型与主要结果。

异常检测召回率来自十炉、三信号、三随机种子的90组孤立尖峰注入。短烟气响应试验向十炉背景注入宽2 s、峰高为原序列全程标准差0.5倍的三角响应，施加0.01 m³/s存储网格后比较清洗前后的峰值；强尖峰对照则向每炉、每种气体加入一个幅度为原序列标准差10倍的孤立记录尖峰。峰值保留统计为中位数，召回率统计为试验平均值。

正文表2的峰值保留试验在十炉原始背景上加入4 s三角流量脉冲，幅值取各炉流量中位数，先积分成累计量，再施加0.01 m³存储网格并完成重构。恒定流量对照以5 m³/s真流量和各炉记录的非零更新时刻构造保持输入，伪波动为估计流量标准差与真流量之比。记录更新时刻仅用于构造保持假设，不据此认定仪表更新机制。

正文6.4节的1200组配对条件覆盖十炉、两种气体、30个固定种子及15/30 s已知迟延。两入口使用相同供氧脉冲与烟气注入、清洗结果；正确恢复要求通过局部互相关筛选且迟延误差不超过1 s。累计量入口将已知流量先积分，再加到原始累计耗氧量并经过Hampel、PCHIP和31点SG。条件共享抽样背景，不代表1200个独立物理事件。完整数值见[测量链注入结果](../../research/measurement_chain/results/background_trials.csv)。

表S1 四类关系的多尺度增量相关

'''+t['t3']+r'''
表S2 十炉等权线性与二次趋势系数

'''+t['t5']+r'''
表S3 逐炉流量反积分一致性及窗口敏感性

'''+t['t7']+r'''
表S4 积分辨识对照的关键验证结果

| 验证条件 | 普通积分 | 弱形式积分 | 解释 |
|---|---|---|---|
| 混合宽度、独立种子加噪，正确恢复 | 44/60 | 60/60 | 同一一阶加纯迟延模型，误差≤1 s且通过筛选 |
| 4 s响应加噪，正确恢复 | 30/60 | 60/60 | 短响应点估计改善 |
| 30 s响应无噪声，正确恢复 | 6/6 | 5/6 | 弱形式1例剖面过宽被拒绝 |
| 4 s响应、迟延15 s、T=8 s，名义95%区间覆盖 | 0/10 | 5/10 | 短响应区间未得到可靠校准 |
| 两级响应无噪声，真纯迟延15 s | 16.5 s | 17.0 s | 模型失配下点估计仍偏离纯迟延 |
| 十炉真实数据，弱形式通过炉数 | — | CO：0/10；CO₂：0/10 | 未通过可辨识性和连续留出验收 |

弱形式改善受控噪声下的点估计，但未通过完整采用验收，故不列为正文采用的方法，也不用于流量—时滞回归。其置信区间以一阶模型与噪声假设为条件，不能解释为仪表延迟和工艺迟延的物理分离。该对照与正文累计排放的数值积分用途不同，不替换后者。

表S5 四类关系的逐炉线性去趋势对照

'''+ts5+r'''
表S6 10、20 s局部增量的逐炉关联及条件区间

'''+ts6+r'''
表注：先按时间轴构造不重叠耗氧量和累计排放增量，再分别移除增量的线性时间趋势；CO₂高于CO的逐炉比较采用相同炉次、相同跨度与相同处理口径，仅为描述性比较，不作气体差异显著性检验。表中Spearman采用含并列值的平均秩。

分块Bootstrap对每炉成对的线性趋势残差循环抽取区块，加回固定时间位置上的拟合趋势，并在每次重采样后重新拟合去趋势项。每组1000次，预设区块长度30、60、120 s，以60 s为主设置；至少具有8个记录区块等价长度才输出95%百分位区间。区间以拟合趋势及残差近似平稳为条件，不将累计量原值作为平稳序列直接重采样。30 s设置下十炉均满足时间支持，60 s下9炉满足、6C02057不足，120 s下十炉均不足；相应空缺不以独立时间点抽样区间替代。

完整的逐炉Pearson、Spearman、各区块长度区间以及有效时滞中心的对齐敏感性分别见[统计结果](../../research/reference_relations/results/correlations.csv)与[对齐对照](../../research/reference_relations/results/aligned_correlations.csv)。对齐仅使用原算法有效中心，未跨无效区间插值；选择后中心少且重叠，未据此推断全记录关系。正文保留原时间轴上的四类关联分析。反比例时滞假设未获得独立事件支持，不纳入正式模型。

工程数据字典、接口检查和复现命令见[接口说明](数据字典与接口说明.md)、[交接说明](数据交接与第三问使用说明.md)及[复现说明](实验配置与复现说明.md)。完整受控条件见[信号保真验证](../../research/signal_fidelity/results/REPORT.md)与[弱形式验证](../../research/weak_integral/results/REPORT.md)。
'''
    return chapter,supplement,evidence


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--review',action='store_true');args=parser.parse_args()
    if args.review:
        from .final_manuscript_review import run
        run();return
    from .final_text import write_reports
    cfg=json.loads((ROOT/'problem2/configs/final_analysis.json').read_text());a={}
    for path in (ROOT/cfg['output_dir']).glob('*.csv'):
        def convert(v):
            if v=='True':return True
            if v=='False':return False
            if v=='':return None
            try:return float(v) if any(c in v for c in '.eE') else int(v)
            except ValueError:return v
        with path.open() as f:a[path.stem]=[{k:convert(v) for k,v in row.items()} for row in csv.DictReader(f)]
    write_reports([],a,cfg,manuscript_only=True)




def english_section():
    return r'''% Includable section, not a standalone document.
\section{Process Reconstruction and Flue-Gas Response}
\subsection{Process variables and continuous reconstruction}
We use ten heats sampled every 0.5 s. Cumulative oxygen $O_h$ is measured in $\mathrm{m^3}$ and the CO and CO$_2$ fields represent instantaneous volume rates $C_{g,h}$ in $\mathrm{m^3/s}$. A nine-point Hampel detector with threshold six removes isolated outliers, followed by nonnegative PCHIP reconstruction. Mean recall in 90 specified spike-injection trials is 96.5\%. For 2 s triangular gas responses of amplitude one-half of the record standard deviation, median peak retention after the stored-value grid is 86.9\% for CO and 87.5\% for CO$_2$; after cleaning it is 28.6\% and 37.7\%. A five-point detector preserves more short responses but detects only 15 of 20 strong logging spikes, versus 20 for the nine-point method. We retain the latter for process curves and cumulative quantities.
\subsection{Flow and emission calculations}
Oxygen flow is estimated using a nonnegative 31-point cubic Savitzky--Golay derivative, spanning 15 s. In separate controlled conditions, shortening the window to 11 points raises median 4 s pulse retention from 35.0\% to 77.3\%, but increases spurious variation for constant flow under hypothesized recorded holds from 1.6\% to 11.8\%. Reintegration errors for all ten heats are below 0.08\%. Together these results support the 31-point choice for stable flow reconstruction; short-pulse timing is evaluated in the delay experiment. Gas emissions are evaluated by trapezoidal integration of $C_{g,h}$ from the record start.
\subsection{Four oxygen--emission relationships}
Within-heat Pearson and Spearman coefficients, nonoverlapping increments, and five equal oxygen-progress stages distinguish overall progress from local dynamics. The normalized progress is $p_h=(O_h-O_h(0))/(O_h(T_h)-O_h(0))$. CO increases from a first-stage median of 2.11 to a third-stage median of 42.61 $\mathrm{m^3/s}$, then stays high. CO$_2$ peaks in stage two at 19.58 $\mathrm{m^3/s}$. Equal-heat-weight quadratic trends improve leave-one-heat-out $R^2$ from 0.596 to 0.792 for CO and from $-0.044$ to 0.309 for CO$_2$. A constant-emission comparator also has cumulative correlation above 0.997. Removing separate linear time trends reduces median cumulative correlations from 0.973 to 0.354 for CO and from 0.996 to 0.340 for CO$_2$. For nonoverlapping 10 and 20 s oxygen and emission increments, further linear detrending gives median correlations of 0.177 and 0.179 for CO, compared with 0.565 and 0.644 for CO$_2$. CO$_2$ exceeds CO in nine of ten heats at both scales; heat 6C02057 is the exception. This distinguishes overall progress from same-interval association, without identifying causal response delays. Paired residual block-bootstrap sensitivity and conditional intervals are documented in the supplement; records with fewer than eight block equivalents have no reported interval. Progress uses the final oxygen total; validation therefore describes retrospective trends.
\subsection{Candidate delay estimates and identifiability at different oxygen flows}
Local correlations of detrended first differences use 121-point windows, 2.5 s center spacing, and a 0--60 s lag search. Dynamic excitation, correlation at least 0.35, peak separation at least 0.05, and an interior optimum define acceptance. CO has 13 accepted windows and CO$_2$ has 11 out of 2241 centers. CO median lags of 27.5, 7.5 and 40.0 s form a nonmonotone ordering; CO$_2$ medians of 7.5, 15.0 and 36.5 s increase across flow groups. These window-level estimates do not show a consistent decreasing trend. Both high-flow gas groups come from heat 6C02057, so heat differences and flow effects remain confounded. Event review retained all 24 overlapping windows. None of 959 shared source candidates met the isolation rule requiring no other candidate within 60 s on either side. The four existing candidate pairs, three from a correlation-event adapter and one from direct event matching, all describe local decreases and lack independent physical confirmation. These statistics describe correlation windows rather than independent response events.

In synthetic-signal injections on real heat backgrounds, with identical gas injection and cleaning, 1199 of 1200 paired controlled conditions recover the known delay when a 4 s oxygen pulse is added directly to flow. Recovery drops to 3 when the pulse is first integrated into cumulative oxygen and then reconstructed. This quantifies processing-chain recovery of known short dynamics; it does not validate a physical process delay.

The current data do not identify a physical oxygen-flow--delay function. Nonmonotone candidate lags neither establish nor refute the expected decreasing physical relation. With no independently confirmed response events, fixed, linear and inverse-flow delay models are not fitted. We retain the flow-stratified candidate estimates and use the original time axis with furnace-mouth spectra for Problem 3 prediction.
'''


if __name__=='__main__':main()
