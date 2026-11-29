import pandas as pd,numpy as np,json
from problem3.continuous.src.common import BASE,dump
P=BASE/'phase2b'
def table(df):
    def f(x):return f'{x:.3f}' if isinstance(x,float) else str(x)
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(f(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'
def run():
    m=pd.read_csv(P/'results/macro_metrics.csv');df=pd.read_csv(P/'results/outer_metrics.csv');c=pd.read_csv(P/'results/choices.csv');rows=[];rng=np.random.default_rng(2026)
    for gas in ['co','co2']:
        for h in [0,15,30]:
            a=df[(df.candidate=='policy_fusion')&(df.gas==gas)&(df.horizon_s==h)&(df.evaluation_label=='y')].set_index('outer');b=df[(df.candidate=='policy_process')&(df.gas==gas)&(df.horizon_s==h)&(df.evaluation_label=='y')].set_index('outer').loc[a.index];gain=100*(1-a.rmse.to_numpy()/b.rmse.to_numpy());lo,hi=np.quantile(gain[rng.integers(0,10,(2000,10))].mean(1),[.025,.975]);rows.append(dict(gas=gas,horizon_s=h,paired_gain_over_process_percent=gain.mean(),ci_low=lo,ci_high=hi,positive_heats=int((gain>0).sum())))
    paired=pd.DataFrame(rows);paired.to_csv(P/'results/conditional_gain.csv',index=False)
    text='''# Phase 2B：预测瓶颈与增量信息研究

## 主要结论

E2中时间+光谱独立调参对照的交付遗漏已单独补齐，详见[E2必要对照补全与更正](E2必要对照补全与更正.md)。仅修正原先将过程融合混写为时间融合的说明，原数值表、预测及核心算法均未改写。完整阶段结论需同时读取该必要对照。

因果工艺进度和有限非线性模型带来明显改善；**没有把融合模型超过时间基线等同于光谱带来额外收益**。纯光谱模型仍未得到稳定超过时间趋势的证据。按训练内层选择的多源融合与纯过程基线非常接近，光谱条件增益需单独看下面的配对表。依据这些发现继续Phase 3，不扩展Phase 2C；有限CNN/TCN等候选检验尚未学习的局部结构与时间动态，不预设神经网络获胜。

## 输入、协议及因果性

基础为c8aaa31。第一问、第二问、Phase 1/2全部只读，原始30个输入指纹核验通过。共同源索引59至n−121，十炉11,799个源时刻；三个固定提前量0/15/30秒，两个气体分别评价。没有把不同目标的绝对RMSE用于挑选提前量。本阶段使用当前时间的三阶基函数，按各目标训练回归；与Phase 2不同，它固定三阶、仅选择正则，不能声称时间基线数值逐点沿用了Phase 2。目标时刻和源范围与其完全一致。

外层十折整炉留出，内层九折整炉留出，训练损失与X/Y尺度每炉等权。32个预登记有限配置，1,760个精确训练集合任务：45个八炉集合与10个九炉集合各32配置。只有训练集合与配置完全相同时复用CPU模型；缓存不参与全十炉特征拟合。每个输出独立从内层均值NRMSE选择配置；六输出Ridge数学上是六个独立回归，LightGBM也独立拟合六个目标。这里的六目标为两气体×三个提前量，不增加独立炉次数。

E1：保留绝对亮度与log亮度、原始七宽带统计、64个固定物理波段的均值归一化谱形、对数中心化谱形、亮度+谱形、5帧左历史统计。64波段用于受控形态比较，**没有把它冒充2047全通道端到端学习**；完整通道留给Phase 3 CNN，Phase 2 F0仍为冻结控制。分样本归一化只看当前谱，不用整炉均值。波段无未核实元素身份。

E2：严格按炉交叉拟合的时间趋势残差；时间三阶趋势+光谱独立调参Ridge见必要对照补全，不与表中的过程融合混称；残差标签由实际拟合集合内留一炉基线产生。收缩权重0/.5/1都在内层选择，0允许退化为基线。基线固定lambda=.1，残差lambda=.1，因此其结果不等同于最优非线性过程基线的残差能力边界。

E3：只用当前原始累计氧耗、当前时间及左侧2秒/10秒差分得到的非负流量，不用第二问SG31离线流量、清洗氧耗、最终氧量、最终炉长。差分只看当前和已经观测的历史。累计氧耗除3500、时间除600只是固定单位换算，不是按测试炉最终值归一化。

E4：LightGBM在纯光谱、纯过程、融合及过程趋势残差中各一组有限配置：160树、15叶、lr .04、最小叶80、lambda10、2线程。四个CPU进程并行，不做完整笛卡尔积搜索。所有模型在原始标签上评价；训练选择策略另在清洗标签上诊断，保留全部异常点并列出掩码子集误差。

## 十炉结果

Table 1. Training-selected policies at fixed prediction leads. Errors use raw instantaneous gas flows (m³/s). Gains are paired against the target-matched time policy, averaged equally over ten heats.

'''
    text+=table(m[m.candidate.str.startswith('policy_')&(m.evaluation_label=='y')][['candidate','gas','horizon_s','macro_rmse','macro_nrmse','macro_gain_percent','gain_ci_low','gain_ci_high','positive_heats']])
    text+='\nTable 2. Incremental gain of the separately tuned fusion policy over the separately tuned process-only policy, on the same held-out heats and timestamps.\n\n'+table(paired)
    text+='''
工艺基线在零提前量CO/CO₂ RMSE为6.215/2.110，融合为6.067/2.122；单看绝对误差无法证明光谱对两气体都有效。CO₂过程基线已经很强，融合没有稳定额外收益。纯光谱在30秒CO₂相对时间均值收益约0.116%，炉级区间跨零，不能称稳定提前预测成功。

亮度与谱形解耦是合理的受控输入比较，但归一化未消除全部跨炉差异。历史和光谱修正有时改善个别炉次；低维线性残差整体未胜过已调过程基线。非线性过程进度是当前最有力的保留方向，后续必须保持纯光谱模型与去光谱的过程对照。

## Phase 3保留与拒绝依据

保留纯光谱原始宽带、亮度/谱形及短历史控制；保留按气体独立的内层选择。过程LightGBM、过程Ridge与融合模型均进入后续有限候选。相对谱形、FFT、小波、全通道CNN和因果时序属于不同表达机制，按预登记小网络继续检验；其是否竞争只能由各外层训练内层决定，不能根据本表外层排名锁定赢家。没有明显证据支持复杂变量级时差重构，暂不展开VTR、TDPCM或ABCA；这些不是已经被证明无效，而是没有足够依据优先占用有限预算。

本阶段不是新独立数据验证；仍为已有十炉上的后续研究。区间仅按十炉配对bootstrap 2000次，描述性、不校正全部候选的多重比较。完整逐炉、快速区间、异常子集、清洗标签、积分误差、配置选择和样本外预测见results；所有失败炉保留。

## 复现与验收

环境位于仓库外`~/.cache/apmcm-b/venv-q3`，只读复用原项目科学计算包，新增GPU/树模型依赖仅安装在独立环境。CPU任务与Checkpoint保存于忽略的`problem3/research/cache/continuous`，路径和运行状态见audit/job_manifest.json，元数据和预测可按入口恢复；不附带原始数据或字体。

运行：`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 ~/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase2b.src.run`。相同精确任务完成后直接复用，不重新训练。`src/validate.py`独立重算每条评价、核对内层选择、完整源范围与169个原冻结文件；单元测试覆盖因果过程/历史、测试标签隔离和残差交叉拟合。实际数量与结果见audit/tests.txt和validation.json。本阶段完成并本地提交后继续Phase 3，不推送、不撰写正式论文。
'''
    (P/'reports/Phase2B研究报告.md').write_text(text)
if __name__=='__main__':run()
