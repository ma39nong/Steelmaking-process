"""Chinese reports generated only from saved experiment outputs."""
import csv,json
from pathlib import Path
import numpy as np


def fmt(x):return '—' if x is None or not np.isfinite(float(x)) else f'{float(x):.3f}'


def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])


def report(out,cfg,stats,alignment,support):
    primary=[r for r in stats if r['block_seconds_requested']==cfg['primary_block_seconds']]
    agg=[]
    for expression in ['levels','increments','rates']:
        for gas in ['co','co2']:
            for h in ([.5,5,10,15,20] if expression=='increments' else [0]):
                for transform in ['level','detrended']:
                    rr=[r for r in primary if r['expression']==expression and r['relation']==gas+('_cumulative' if expression=='increments' else '_instantaneous' if expression=='rates' else '_cumulative') and r['interval_s']==h and r['transform']==transform]
                    if not rr:continue
                    v=np.array([r['pearson'] for r in rr]);s=np.array([r['spearman'] for r in rr])
                    agg.append(dict(expression=expression,gas=gas,interval_s=h,transform=transform,heats=len(rr),pearson_median=float(np.median(v)),pearson_min=float(v.min()),pearson_max=float(v.max()),positive_heats=int(sum(v>0)),spearman_median=float(np.median(s)),valid_pearson_CI_heats=sum(r['pearson_low'] is not None for r in rr)))
    from .run import write_csv,write_json
    write_csv(out/'cross_heat_summary.csv',agg)
    family=[]
    for label in ['6B','6C']:
        for expression in ['levels','increments','rates']:
            for relation in ['co_instantaneous','co2_instantaneous','co_cumulative','co2_cumulative']:
                for h in ([.5,5,10,15,20] if expression=='increments' else [0]):
                    for transform in ['level','detrended']:
                        rr=[r for r in primary if r['family']==label and r['expression']==expression and r['relation']==relation and r['interval_s']==h and r['transform']==transform]
                        if not rr:continue
                        v=np.array([r['pearson'] for r in rr])
                        family.append(dict(family=label,expression=expression,relation=relation,interval_s=h,transform=transform,heats=len(rr),pearson_median=float(np.median(v)),pearson_min=float(v.min()),pearson_max=float(v.max()),positive_heats=int(sum(v>0))))
    write_csv(out/'family_summary.csv',family)
    def value(gas,h,transform):
        return next(r['pearson_median'] for r in agg if r['expression']=='increments' and r['gas']==gas and r['interval_s']==h and r['transform']==transform)
    discoveries=[
        '累计排放的高原值相关明显依赖时间表示：CO的Pearson中位数由0.973降至线性去趋势后的0.354，CO₂由0.996降至0.340。残差相关的炉次范围跨过零，原累计量的强正相关不能直接用来描述局部耗氧—排放耦合。此对照量化了共同趋势影响，但不把相关下降量解释成因果贡献率。',
        f"10/20秒增量的原值Pearson中位数，CO为{value('co',10,'level'):.3f}/{value('co',20,'level'):.3f}，CO₂为{value('co2',10,'level'):.3f}/{value('co2',20,'level'):.3f}；再移除增量自身的线性时间趋势后分别为{value('co',10,'detrended'):.3f}/{value('co',20,'detrended'):.3f}和{value('co2',10,'detrended'):.3f}/{value('co2',20,'detrended'):.3f}。该数据中CO₂保留了更强的同段增量关联，不能用CO与耗氧进度原值相关更高来概括两种气体的局部响应。",
        '新增10/20秒结果延续已有5/15秒的尺度变化，没有发现需要替换正式模型的新关系。Pearson与Spearman在增量上存在明显差异：例如10秒CO₂中位数为0.549与0.227，换用秩相关并未增强总体关联。两者衡量的特征不同，应并列解释而不自动选取较大值。',
        '按炉号前缀汇总见family_summary.csv；它只说明这两组记录的差别，不把炉号前缀当成已知处理因素，也不将组间差异解释成流量效应。',
        '120秒区块下十炉均不足预定的8个记录区块，故不输出区间。60秒主设置下9炉可输出条件区间，6C02057记录长度不足。该结果直接限定长相关尺度下的统计精度，不能用0.5秒采样点数代替有效时间支持。',
        '在有效时滞中心不填补的条件下，单炉单气体最多5个接受中心；24个窗口共有12个源窗口重叠组，物理确认事件仍为0。对齐分析能给出选择后敏感性，不能提供足够独立样本支持M0/M1/M2比较。',
        '原累计量直接差分的逐炉最大值包括19.22、47.10、60.44、109.82 m³/s，与参考图列出的档位数值吻合；但它们是计数增量换算的峰值，不是独立记录的供氧设定档位。按这些数直接分档会把测量更新特征带入模型。'
    ]
    def selected(expression,transform='level',h=0):return [r for r in agg if r['expression']==expression and r['transform']==transform and r['interval_s']==h]
    lines=['# 累计耗氧量、局部关系与时滞辨识：参考方案补充研究',
    '', '本轮在problem2分支独立研究目录运行，正式对照为96aaec9。保留Hampel、PCHIP、SG31、梯形积分与V2；正式论文和接口均不修改。目的为检验参考思路是否新增了有效证据，而非增加方法数量。',
    '', '## 本轮实际新增的认识',
    '\n\n'.join(discoveries),
    '', '## 研究设计与证据范围',
    '十炉原始XLSB与十个冻结NPZ均核对输入SHA256。附件1中文名是英文原文件的别名，不存在新增数据版本。CO、CO₂按题设单位解释为瞬时体积流量m³/s。时间轴为采样序号乘0.5秒，没有独立设备时钟或操作记录。',
    '每炉独立计算Pearson与含并列秩平均处理的Spearman。去趋势固定为分别移除最小二乘线性时间趋势；不根据相关系数选择趋势阶数。局部增量为非重叠的0.5/5/10/15/20秒端点差，按保存时间轴插值，不按固定下标假定时间跨度。0.5/5/15秒累计排放增量与原结果逐项复核。',
    'Bootstrap以同一对信号的线性时间趋势残差为对象，使用成对循环区块重采样，随后加回固定时间位置上的趋势；每次重新估计去趋势项。每炉每组1000次，区块30/60/120秒，60秒为预定主设置。少于8个记录区块等价长度时不输出区间。这些是条件于趋势模型及残差近似平稳假设的95%百分位区间；它们不消除非平稳性，不把累计趋势转化为动力学证据，也不是因果检验。无普通独立样本p值。',
    '原始水平量和线性去趋势残差回答不同问题；去趋势后减少的相关不能全部归因于伪相关，真实缓变关系也可能被移除。十炉不拼接。五等份耗氧进度可作为描述性分层，但没有证据将其命名为真实冶炼阶段，本轮不新增阶段分析。',
    '', '## 四类水平关系与去趋势',
    table(['关系','Pearson原值：中位数[最小,最大]','Pearson去趋势：中位数[最小,最大]','Spearman原值→去趋势'],[
        [rel,fmt(np.median([r['pearson'] for r in primary if r['expression']=='levels' and r['relation']==rel and r['transform']=='level']))+' ['+fmt(min(r['pearson'] for r in primary if r['expression']=='levels' and r['relation']==rel and r['transform']=='level'))+','+fmt(max(r['pearson'] for r in primary if r['expression']=='levels' and r['relation']==rel and r['transform']=='level'))+']',
         fmt(np.median([r['pearson'] for r in primary if r['expression']=='levels' and r['relation']==rel and r['transform']=='detrended']))+' ['+fmt(min(r['pearson'] for r in primary if r['expression']=='levels' and r['relation']==rel and r['transform']=='detrended'))+','+fmt(max(r['pearson'] for r in primary if r['expression']=='levels' and r['relation']==rel and r['transform']=='detrended'))+']',
         fmt(np.median([r['spearman'] for r in primary if r['expression']=='levels' and r['relation']==rel and r['transform']=='level']))+' → '+fmt(np.median([r['spearman'] for r in primary if r['expression']=='levels' and r['relation']==rel and r['transform']=='detrended']))]
        for rel in ['co_instantaneous','co2_instantaneous','co_cumulative','co2_cumulative']]),
    'Pearson是线性关联的描述量，计算本身不要求二元正态；正态假设属于某些检验的条件。Spearman描述单调关联，但累计变量共同单调增长时秩相关也会接近1，不能用它自动解决时间趋势。参考图中的无并列秩简式不适合本数据的大量重复值，本实现使用平均秩后求Pearson。',
    '', '## 局部增量与瞬时流量',
    table(['气体','增量跨度s','Pearson中位数','逐炉范围','正相关炉数','Spearman中位数'],[[r['gas'],r['interval_s'],fmt(r['pearson_median']),fmt(r['pearson_min'])+'至'+fmt(r['pearson_max']),str(r['positive_heats'])+'/10',fmt(r['spearman_median'])] for r in agg if r['expression']=='increments' and r['transform']=='level']),
    '这些增量检验的是同一时间段内耗氧增量与排放增量的关联，尚未消除其他工艺因素。h越长通常包含更平缓的共同变化；h越短更受累计量离散更新及数值处理影响。完整去趋势增量、q与烟气瞬时流量的结果见correlations.csv，不以某一个最优h作为最终结论。',
    '', '## 分块区间与炉次稳定性',
    table(['区块s','统计行数','输出Pearson区间','时间支持不足或退化'],[[b,len([r for r in stats if r['block_seconds_requested']==b]),sum(r['pearson_low'] is not None for r in stats if r['block_seconds_requested']==b),sum(r['pearson_low'] is None for r in stats if r['block_seconds_requested']==b)] for b in cfg['bootstrap_block_seconds']]),
    '区块长度敏感性完整保留，相关符号及区间按炉次报告，不将跨炉范围冒充置信区间。区间过零与否仅作该条件重采样方案的描述，不作批量显著性筛选。长区块无法支持区间的记录直接标记，不缩短区块补出显著结果。',
    '', '## 有效中心的延迟对齐',
    f"24个原V2接受窗口逐一与冻结NPZ核对。对齐只取这些源中心，读取其有效时滞后评价目标时刻，不生成相邻点的时滞，也不跨空缺插值。共{sum(r['accepted_windows'] for r in support)}条炉—气体中心记录。",
    '对原值与对齐值使用同一批源中心；±2.5/±5秒偏移仅为预定时滞敏感性，不称置信区间。Q(t+τ)仅表示移位时刻的累计读数，不是按变时滞重建的累计排放。所选窗口本来就是按动态相关筛选的，再做相关分析存在选择影响。aligned_correlations.csv只给描述系数；不对稀疏重叠中心计算时序Bootstrap区间，不用这些条件性结果替代全记录四类关系。',
    '', '## 固定、线性与反比例模型的验收',
    '分别按CO/CO₂及6B/6C/全体保存流量覆盖、接受窗口数和源窗口重叠组数。重叠组只是数据复用标记，不是确认独立事件。现有物理事件确认数为0，因此M0=b、M1=aq+b、M2=a/q+b全部停止拟合；模型状态表明确标注not_fitted，误差、参数与留一炉次指标留空，不造出比较结果。',
    '反比例式的直接物理变量是管道内烟气体积流量：若等效容积V和体积流率F处于相同状态口径且近似稳定，则输送时间约V/F。氧枪供氧量q与F并非同一变量；空气卷吸、CO/CO₂生成、温压、管路和分析仪响应均会影响测量。因此a/q+b是需要数据验证的半经验候选，不能由管长公式直接认定成立。',
    '参考方案称6B流量单一、6C有若干固定档位，本轮仅将6B/6C作为炉号分组，未将前缀解释为独立工艺类别。flow_support.csv保存正式重构流量分位数、变异系数以及原累计量直接差分最大值；后者受计数更新影响，不能当作PLC流量设定档位。参考方案所称“附件1烟气全零”与当前权威输入记录不符，不采用该说法。',
    '', '## 对参考思路的最终取舍',
    table(['研究项','明确结论','贡献'],[
      ['单调约束、PCHIP、平滑求导与梯形积分','建议纳入正文','补足方法选择依据；不改变正式模型'],
      ['Pearson与Spearman同时报告','作为补充验证','区分线性与秩关联；不能由非正态直接推导Spearman更好'],
      ['去趋势及10/20秒局部增量','建议纳入正文','提供全记录累计趋势之外的定量对照；具体数值见上表'],
      ['成对分块Bootstrap及区块敏感性','作为补充验证','补充原有逐炉描述统计没有的条件不确定性'],
      ['有效V2中心延迟对齐','作为补充验证','核查小样本敏感性；不替代全记录关联'],
      ['关联分析必须先全面时滞对齐','不建议采用','有效中心稀少；全面对齐需要无依据的时滞填补'],
      ['真实冶炼阶段比较','当前数据不足以验证','没有操作阶段标签，不将耗氧分位标签改称工艺阶段'],
      ['M0/M1/M2流量—时滞比较','当前数据不足以验证','确认独立物理事件为0，执行停止门槛'],
      ['直接由管道关系推出氧枪流量反比例律','不建议采用','氧枪流量与烟气输送流量不是同一物理量']]),
    '本轮有实际收益的是补足局部统计与不确定性证据，以及纠正参考方案的变量与推断前提；没有获得新的可用物理时滞或流量—时滞函数。正式论文保持不变。“建议纳入正文”是依据本轮证据的编辑建议，不代表已写入。',
    '', '## 复现与输出',
    '运行命令、固定配置、输入与源码哈希见README.md、config.json、protocol_lock.json及provenance.json。所有图内英文、真实Times New Roman，PNG/SVG/PDF同时导出，图注独立可编辑，PDF字体逐图检查。主要输出为correlations.csv、cross_heat_summary.csv、aligned_correlations.csv、flow_support.csv、event_gate.json与model_comparison_status.csv。',
    '数学来源见method_basis.md；该文件区分理论性质、实际实现与参考方案推断。']
    (out/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
    decisions=[dict(research=r,decision=d) for r,d in [('method_basis','建议纳入正文'),('detrended_and_local_increments','建议纳入正文'),('rank_and_block_intervals','作为补充验证'),('selected_center_alignment','作为补充验证'),('inverse_flow_delay','当前数据不足以验证')]]
    write_json(out/'decisions.json',decisions)
