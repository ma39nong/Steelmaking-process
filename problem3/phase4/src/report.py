import json
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE
from problem3.phase2b.src.report import table
P=BASE/'phase4'
def run():
    d=pd.read_csv(P/'results/outer_metrics.csv');m=pd.read_csv(P/'results/macro_metrics.csv');choice=pd.read_csv(P/'results/choices.csv');paired=[];rng=np.random.default_rng(2026)
    for scenario in ['spectral','fusion']:
        z=d[d.candidate.str.startswith(scenario+'__')&(d.evaluation_label=='y')]
        for (name,gas,tau),a in z.groupby(['candidate','gas','horizon_s']):
            for reference in ['global','equal']:
                b=z[(z.candidate==scenario+'__'+reference)&(z.gas==gas)&(z.horizon_s==tau)].set_index('outer').loc[a.outer];gain=100*(1-a.rmse.to_numpy()/b.rmse.to_numpy());lo,hi=np.quantile(gain[rng.integers(0,10,(2000,10))].mean(1),[.025,.975]);paired.append(dict(scenario=scenario,candidate=name,gas=gas,horizon_s=int(tau),reference=reference,mean_gain_percent=float(gain.mean()),ci_low=float(lo),ci_high=float(hi),positive_heats=int((gain>0).sum()),worst_gain_percent=float(gain.min())))
    gain=pd.DataFrame(paired);gain.to_csv(P/'results/paired_increment.csv',index=False);counts=choice.groupby(['scenario','chosen']).size().reset_index(name='selected_outputs');counts.to_csv(P/'results/strategy_counts.csv',index=False)
    text='''# Phase 4：分炉专家、分组与自适应模型组合

## 结论口径

本阶段完整完成单炉专家、整体等权、可靠性、真实分组模型、动态工况权重、全局局部协同及有限异构组合。**与时间基线相比误差降低，不自动等于专家组合优于全局，也不自动等于光谱有效。** 下列直接配对表以相同输入条件的全局模型为参照，所有十炉均保留。最终策略来自每折训练内层，而非外层表中最优的一行。

## 数学机制与严格训练边界

纯光谱和过程可用融合分别建模；每个场景三种适合单炉数据量的固定家族：Ridge、ExtraTrees、LightGBM。单炉专家只拟合自身约千级样本，不用全十炉编码器预训练。固定家族分别给出十个独立模型及10×10迁移矩阵；对角线N/A，非对角才是跨炉预测。六个输出为两气体×0/15/30秒，目标及源时间完全一致。

外层训练九炉/测试一炉，内层训练八炉/验证一炉。每个内层八炉上下文还通过内部七炉LOHO选择全局家族。因此权重、组别、家族选择都不见该内层验证炉。共110个独立上下文（55个训练集合×两场景），每个都重建自己的可靠性和分组。完整十炉迁移矩阵在正式组合之后才生成，正式参数只用当前训练子矩阵，独立验收重新核对这一点。

设训练上下文T的全局目标标准差为s_g，专家k在其他训练炉的可靠性为 `e_kg = mean_(j in T\\{k}) RMSE(f_k,j)/s_g`。单炉专家家族按训练内非对角迁移均值选择；全局家族按上下文内部LOHO单独选择，允许两气体及不同提前量各用不同家族。

C0全局：全部当前训练炉统一拟合。C2等权：`sum_k f_k/K`。C3可靠性：`w_k=softmax(-e_k/T)`，T=.3/1/3。C4分组：训练炉光谱/工况状态均值与标准差经训练等权尺度后KMeans（2/3组），少于两炉的组并入最近组；无法维持多组则明确退化整体。每组在成员炉重新训练模型，分别比较当前状态硬组选择和softmax距离软组合，不是把等权专家换个名字。

C5动态：每个训练专家取三段训练轨迹的状态均值作锚点，当前可见状态到该专家最近锚点的标准化欧氏均方距离为d_k(t)。距离权重为`softmax(-d/T)`，可靠性联合权重为`softmax(-(d+e)/T)`；另比较T1、EMA.2的严格左侧平滑。纯光谱路由只看谱形和亮度；融合路由才加入当前因果工艺状态。训练完整记录可用于原型，测试炉全程均值、最终时长/氧耗或未来帧不参与。

C6全局局部：`(1-alpha)f_global + alpha sum_k w_k f_k`，alpha=.25/.5/1，C0提供alpha0。若当前距离超过训练跨炉最近锚点距离的99%分位，则alpha回退0。该距离是工程分布外分数，不是校准置信概率。

异构组合以训练内OOF预测为依据：三家族全局等权及非负、和为1的约束Stacking；双维度候选先将各算法的单炉专家等权，再按算法凸组合。元模型训练样本的每个预测都来自未使用该目标炉的基础模型/专家，不使用自身拟合值。只有训练OOF凸组合相对最佳单算法RMSE改善超过1%才激活，阈值预先固定；否则返回全局。它不是神经Router，也不冒充R08原MoLE复现。

R08提供专家凸组合思路，R09提供局部工况适应动机；本轮为独立实现，没有未知贝叶斯细节或已测烟气在线反馈。动态距离组合未在内层选择中胜出，不再追加神经门控复杂度；这不省略已完成的动态候选验证。

## 固定零提前量对比

Table 1. Every declared ensemble at zero lead. Raw gas RMSE uses m³/s; paired gains here use matched time baselines and must not be misread as gains from combining experts.

'''
    text+=table(m[(m.horizon_s==0)&(m.evaluation_label=='y')][['candidate','gas','macro_rmse','macro_nrmse','macro_gain_percent','worst_nrmse']])
    text+='\n## 组合机制相对全局的直接增益\n\nTable 2. Paired improvements over the same-scope global model, at zero lead. Intervals resample ten complete heats, not timestamps.\n\n'
    text+=table(gain[(gain.horizon_s==0)&(gain.reference=='global')][['candidate','gas','mean_gain_percent','ci_low','ci_high','positive_heats','worst_gain_percent']])
    text+='''
纯光谱单炉等权整体弱于统一模型；动态距离加权虽有时优于等权，仍未消除与强时间趋势的差距。过程可用场景等权也不普遍胜过全局。分组在部分气体/炉次改善，不是统一增益；全局局部小权重及异构组合在部分CO任务更有竞争力。是否形成稳定收益须看上表炉级区间，不能将外层最优的固定算法Stacking直接换成最终选择器。

## 真实选择与分组情况

Table 3. Training-inner strategy counts (two gases, three leads, ten folds per input scenario).

'''+table(counts)
    groups=pd.read_csv(P/'audit/actual_group_counts.csv').groupby(['scenario','train_heats','requested','actual']).size().reset_index(name='contexts');text+='\nTable 4. Requested and actual group counts after minimum-size merging; a single group is an explicit fallback.\n\n'+table(groups)
    text+='''
所有单炉固定模型、全局与组模型及上下文参数保留，模型Checkpoint位于外部缓存；训练集合、三段锚点、尺度、可靠性、组成员及路径在audit/context_manifest.json及每炉context.json。动态权重、源专家输出与全局家族输出在routing NPZ，可重新核对组合。selected_local_weights只表示局部贡献（全局/组贡献另列），它本身不是要求和为1的完整专家权重；真正C2/C3/C5/组权重均验收非负归一。

迁移CSV包含所有固定家族、两个气体、三个提前量、全部非对角；NRMSE使用源训练炉尺度，误差本身仍为物理单位。完整矩阵仅诊断，不能用于重新选择外层专家。失败炉、异常工况与不稳定专家全部保留，没有按测试误差删专家。正式权重已通过训练子矩阵独立重算，分组训练范围和OOF元模型范围也验收。

## 复现与局限

`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 ~/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase4.src.run`；任务按精确训练集合与场景保存，可恢复。四CPU进程，每个两线程；跨进程相同CPU模型用文件锁防止重复写入。110个上下文无需重复训练已存在的相同基础模型。数值检查`src/validate.py`，单元/真实检查结果见audit。

只有十个独立炉次，数据早已探索；多候选区间是描述性，不作强因果或独立新数据声称。三段锚点和标准化欧氏距离是有限工程候选，不是真实物理阶段识别；全局与局部并非必然互补。按真实结果保留简单方法，继续Phase5最终选择、消融、鲁棒性及逐帧回放，不新增架构搜索。
'''
    (P/'reports/Phase4跨炉次模型组合研究.md').write_text(text)
if __name__=='__main__':run()
