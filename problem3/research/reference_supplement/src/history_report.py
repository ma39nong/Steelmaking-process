"""Retrospective H diagnostic report, written only after completed numerical jobs."""
import json
import pandas as pd
from .common import P
from .reports import table

def run():
    a=json.loads((P/'audit/history_result.json').read_text());assert a['status']=='completed'
    macro=pd.read_csv(P/'tables/history_macro.csv');paired=pd.read_csv(P/'tables/history_paired_gains.csv');dele=pd.read_csv(P/'tables/history_deletion_sensitivity.csv')
    pivot=macro.pivot(index=['gas','horizon_s'],columns='model',values='rmse').reset_index();pivot.columns.name=None
    chosen=pd.read_csv(P/'tables/history_choices.csv')
    primary=paired[paired.comparison=='H3/H2'][['gas','horizon_s','paired_mean_gain_percent','ci_low','ci_high','positive_heats']]
    text=r'''# 历史烟气、工艺与光谱的离线增量信息诊断

**本轮处置：新增实验，无稳定的条件光谱增益；CO₂的正提前量任务呈现明确的工艺补充收益。** H0–H3完成全部十炉外层、九炉内层验证。实验采用采样时钟下严格过去的原始观测，属于回顾性诊断；当前Final及部署输入保持原样。

## 1 时间记录与研究条件

逐一检查十个原始工作簿表头及Q2接口：原表含序列、2047个光谱通道、累计氧耗和两气体；没有独立绝对采集时间或到达时间字段。相对采样时钟由 (t_n=0.5(Sequence_n-Sequence_0)\) 建立。十炉原始CO/CO₂观测完整且有限，共13,589帧；接口未记录数据包到达预测端的时刻。原有实时接口也没有烟气历史参数。

用户补充授权允许在只有采样时间时进行回顾性分析。因此，本实验假设采样时刻早于t的原始烟气在离线回放中可见，不把该假设称为实际到达证明。第二问的工艺响应时差没有被用作到达延迟或标签位移。核查与授权分别见[audit/history_availability.json](audit/history_availability.json)、[configs/history_authorization.json](configs/history_authorization.json)。

## 2 监督样本与求解

对气体g，固定历史向量

\[
a_g(t_n)=[y_g^{raw}(t_{n-1}),y_g^{raw}(t_{n-2}),y_g^{raw}(t_{n-4}),y_g^{raw}(t_{n-10}),y_g^{raw}(t_{n-20})],
\]

即0.5、1、2、5、10秒前五个值。所有索引严格小于n，且不跨炉；不读取清洗观测，不加入同一时刻烟气或另一气体。hist5沿用264维当前/过去光谱统计，pTO沿用五维时间与累计氧耗。

| 模型 | 输入 | 维数 |
|---|---|---:|
| H0 | (a_g(t)\) | 5 |
| H1 | ([a_g(t),hist5(t)]\) | 269 |
| H2 | ([a_g(t),pTO(t)]\) | 10 |
| H3 | ([a_g(t),pTO(t),hist5(t)]\) | 274 |

目标统一为原始 (y_g(t+h)\)，h=0/15/30 s；共同源索引59至N−121，共11,799点。每个外层留一炉，在其余九炉内逐炉验证λ∈{0.001,0.1,10}，按训练尺度NRMSE选λ，完全同分取候选顺序中较小λ。标准化、均值、尺度、回归系数只来自相应拟合炉，训练损失每炉等权，输出截断非负。两气体、三个任务、四组输入分别选择。

'''
    text+=f"共复用/生成{a['fit_sets']}个唯一训练集合×气体×输入组的矩阵求解单元，每单元一次特征分解服务三个λ和三个目标；这不是新增{a['fit_sets']}种算法。240个外层输出独立记录选择、指标及来源，缓存保留系数、预测、配置和运行状态。没有重新训练已有模型或扩展候选。\n\n## 3 实际预测误差\n\n十炉等权平均RMSE，单位m³/s：\n\n"+table(pivot)+"\n\n"
    text+=r'''零提前量时，H0只需从最近0.5秒前及更早的观测估计当前值，原观测的连续性使误差很小；15/30秒预测误差随跨度增大。这一结果刻画“已知近期烟气”的信息条件，不与不接收烟气历史的Final混排。

## 4 条件光谱增量与工艺增量

逐炉改善为 (100(1-R_{new,i}/R_{base,i})\)，十炉等权平均；正值为改善。下表聚焦H3/H2，即同时控制烟气历史与工艺后的光谱增量，区间为2000次整炉配对Bootstrap的描述性95%范围。

'''
    text+=table(primary)+'\n\n'
    text+=r'''CO在三个跨度上，加入光谱后平均误差均增加，且三个配对区间均低于0；CO₂零提前量略差，15/30秒结果分散，配对区间跨0。由此，固定hist5与本轮Ridge协议下，光谱未表现出跨炉一致的条件增量。

另一个清楚的规律来自H2/H0：CO₂在15/30秒各有9/10炉改善，逐炉平均改善5.3726%/11.6559%，描述性95%区间分别为[3.0539%,7.4221%]、[7.6866%,15.2930%]。同一比较在CO上平均为−2.3149%/−0.1482%，表现不同。这说明工艺状态有助于CO₂较长跨度的外推，而近期烟气历史已覆盖CO的多数局部动态。

H1/H0的CO₂在15/30秒分别有+1.1866%/+2.2161%的平均改善，但区间均跨0；当再控制工艺后，H3/H2转为负均值。H3/H1的CO₂在30秒改善+6.1343%，8/10炉同向，区间[1.1664%,10.7906%]，对应的是加入工艺的作用。

![Retrospective increments](figures/historical_increment.png)

*Figure 3. Paired prediction-error changes in retrospective sampling-clock diagnosis. Bars show descriptive 95% whole-heat bootstrap intervals; positive values indicate lower RMSE. Horizontal offsets separate the four contrasts at the same prescribed lead.*

## 5 删炉敏感性与失败案例

'''
    sensitivity=dele[(dele.gas=='co2')&(dele.comparison=='H2/H0')&(dele.horizon_s>0)].groupby('horizon_s').remaining_mean_gain_percent.agg(['min','max']).reset_index()
    text+='CO₂的H2/H0在删除任意一炉后仍为正：\n\n'+table(sensitivity)+'\n\n'
    text+=r'''CO的H3/H2在0/15/30秒全部删炉结果保持负值；CO₂的H3/H2在0/15秒也全部为负，30秒删炉范围包含轻微正值。H1/H0在CO的15/30秒虽各有6炉改善，少数炉的较大退化使平均改善为负，说明应同时保留方向计数和幅度。

最差炉随输入与跨度变化：零提前量两气体均为6C02057；多数正提前量任务为6C02059，而CO的H3@30秒最差为6C02057，RMSE 8.2709。逐炉结果完整保留，不以单一异常炉决定结论。

完整MAE、RMSE、R²、训练尺度NRMSE、最差炉见[tables/history_macro.csv](tables/history_macro.csv)及[逐炉表](tables/history_per_heat.csv)；全部24个配对对比见[改善表](tables/history_paired_gains.csv)，240个删炉结果见[敏感性表](tables/history_deletion_sensitivity.csv)。区间以十炉为重采样单位，已保留全部删炉检查；本轮不另外增加移动区块扫描。

## 6 数学解释与处置

将预测信息分为近期气体历史、工艺进程和光谱结构，历史分量提供局部连续性，工艺分量提供随预测跨度增长的阶段约束。光谱在PLS中具有结构性贡献，但它能解释响应并不等于在上述两个条件源之后仍能稳定降低外推误差。高维hist5进入有限炉次Ridge后，还会改变正则化与迁移误差的平衡。

因此，本轮结论限定为既定输入、Ridge与采样时钟条件下的增量表现，不延伸为“光谱完全没有信息”。不再追加模型搜索以改变该结果。H0–H3只用于离线信息诊断；Final、模型选择器和实际实时能力均不更新。
'''
    (P/'spectral_increment_report.md').write_text(text)
if __name__=='__main__':run()
