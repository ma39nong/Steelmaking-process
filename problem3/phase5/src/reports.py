"""Generate the Phase5 technical report directly from frozen numerical tables."""
import json
import pandas as pd
from problem3.continuous.src.common import BASE
P=BASE/'phase5';F=BASE/'final'
def table(df,columns,decimals=3):
    a=df[columns];lines=['| '+' | '.join(columns)+' |','|'+'---|'*len(columns)]
    for row in a.itertuples(index=False,name=None):lines.append('| '+' | '.join(f'{v:.{decimals}f}' if isinstance(v,float) else str(v) for v in row)+' |')
    return '\n'.join(lines)
def run():
    m=pd.read_csv(F/'tables/comparison_macro.csv');z=m[m.horizon_s.eq(0)&m.candidate.isin(['time','process','pure','global_fusion','fusion_equal','fusion_group','fusion_adaptive','fusion_collaboration','final'])];lead=m[m.candidate.isin(['time','process','pure','final'])];paired=pd.read_csv(F/'tables/paired_comparisons.csv');ab=pd.read_csv(F/'tables/ablation_macro.csv');lat=pd.read_csv(F/'tables/realtime_summary.csv');v=json.loads((P/'audit/validation.json').read_text());text='''# Phase 5 最终实验验证报告

## 结论与输入条件

连续任务已完成十炉全部验证。主要任务为同一源时刻的0/15/30秒瞬时CO、CO₂流量预测，单位统一为 **m³/s**，积分单位m³。主结论仍是：纯光谱CO不能稳定超过时间趋势；CO₂在正向提前量有探索性信号，但未证明稳定收益；工艺可用模型显著优于时间基线，却没有证明光谱在工艺变量之外稳定增益。专家组合不是默认有效，复杂网络没有取得预设胜利。

“最终策略”指严格每外层九炉训练、九次内层验证后选择的整条流水线。它可以在不同炉次、气体和提前量选择不同家族，不等同于看完十炉测试结果后找一个最好固定家族。部署全十炉模型另存，不能把其训练CV选优值当成独立泛化分数。所有输入条件单独报告，纯光谱推理允许完全不提供氧耗。

## 固定任务、共同支持与嵌套选择

原始13,589帧，2Hz。固定60帧预热和最大60秒预测域，主比较源索引59至n−121，共11,799个时刻；每个模型/提前量均使用完全相同源时刻。0、15、30秒三个输出映射分别为原标签索引i、i+30、i+60；主域保留Phase2最大60秒任务的一致支持，不因为后续只保留30秒就重新扩大主域。完整可用域单独评价。

Phase3每个输出的训练内层最佳全局候选，与Phase4同条件的内层最佳组合比较平均训练尺度NRMSE；较低者入选，同分保留全局。任何外层观测均不参与该选择。全部归一化、目标尺度、早停、家族、分组、可靠性和权重都在当前训练边界内。没有用测试炉事后时滞校正目标。传统模型CPU、神经模型GPU；本阶段无新架构搜索。

## 零提前量主要比较

'''+table(z,['candidate','gas','macro_rmse','macro_mae','macro_r2','macro_nrmse','macro_rapid_rmse'])+'''

“fusion_equal/group/adaptive/collaboration”是各自类别的内层选参版本。完整固定家族和固定22种策略见Phase3/4原始表，不用此处显示子集替代全结果。主最终CO/CO₂ RMSE为6.599457/2.323976；时间8.554/3.816；纯光谱11.108814/4.001901。最高排名的固定候选与严格选择策略不同，是小炉次数下的选择不稳定现象，保留差异，不事后换名。

## 提前量与条件增量

'''+table(lead,['candidate','gas','horizon_s','macro_rmse','macro_gain_percent','gain_ci_low','gain_ci_high'])+'''

相同源域只是公平比较的必要条件；不同提前量的标签不同，不能按RMSE较小就断言该提前量最优。另给基于九个内层炉的匹配时间基线误差比策略，若没有平均正收益则退回0秒：纯CO全部0秒、纯CO₂全部30秒；工艺可用最终CO八炉0秒、两炉15秒，CO₂全部0秒。训练内选择不是正向提前量已被物理验证。

相对工艺策略的逐炉配对结果如下，2000次炉次Bootstrap，描述性95%区间：

'''+table(paired[(paired.candidate=='final')&(paired.baseline=='process')],['gas','horizon_s','mean_paired_gain_percent','ci_low','ci_high','positive_heats'])+'''

零提前量最终相对时间的CO约20.31%、CO₂约41.15%改善；相对过程CO−3.32%、CO₂+3.12%，均不能证明稳定正增量。纯CO₂30秒相对时间平均+5.05%，区间跨零。预测提前量是任务定义，统计关联时滞是经验关系，物理传输/响应延迟需要独立机制和测量；三者不能互换。第二问可靠窗口时滞仅提供候选范围参考，未按外层测试炉时滞择优。

## 真实变化、清洗标签和积分

快速区间阈值为当前训练炉原始烟气差分绝对值的炉次等权90%分位，不使用测试分位。最终零提前量快速区间RMSE为CO7.740465、CO₂2.347020；总体较低误差不代表已准确跟踪所有骤变。全十炉曲线显示6B03205平台偏差、6B03270炉末偏差及6C02057突然落零等失败，均保留。

原始标签是主评价，第二问V2清洗标签只作并行诊断；训练仍用原始标签，没有把清洗后评价冒充独立实测。清洗标签零提前量最终RMSE为6.599430/2.323965，接近原标签结果。逐炉提供Q2异常掩码内/外误差和样本数，不删除困难标签来改善主指标。

积分按相同源/目标支持用梯形法dx=.5秒，因流量m³/s所以体积单位m³。零提前量最终有符号相对积分误差十炉均值CO−0.890%、CO₂+2.330%；该均值可发生正负抵消，逐炉积分误差及绝对值必须一起查看，不能据均值声称总排放普遍准确。非零提前量积分对应各自目标时间域。

## 实际采用模块消融

固定种子42、同家族、相同训练范围；神经消融重新在九个内层炉早停，外层只用内层最佳epoch中位数。历史消融对训练选择的纯光谱家族把历史设1帧；FFT本来无历史则不强行改动。去流量消融保留时间与原始累计氧耗，把因果2秒/10秒差分列置零；MLP仍同输入宽度，Ridge两边独立内层选择同范围alpha。

'''+table(ab[ab.horizon_s.eq(0)],['candidate','gas','macro_rmse'])+'''

历史纯光谱CO由12.916降至11.044，CO₂由4.335降至4.009，但仍未超越强基线。去除差分流量使MLP、LightGBM、Ridge宏观误差均降低；这说明差分不是已证实必要模块，可能放大计数噪声或跨炉差异。为了不按新外层结果回改主选择器，主结果保持原协议；该发现应指导未来新数据研究。组别/权重/全局局部融合的消融在Phase4 C0—C6配对中已完整给出，不另造一组无意义网络。

敏感性证据继承训练内alpha .001/.1/10、5/20帧神经历史、Phase2 1/5/10/20/40/60帧、潜变量维度、固定提前量及Phase4温度.3/1/3、2/3组、收缩.25/.5/1。没有根据外层结果扩大新网格。深度种子42/123/2026的变化单独保存，与炉间变化不混为独立样本。

## 有限输入扰动

固定Checkpoint，六条件×十炉：原输入；0.05%随机通道缺失（同帧波长插值）；连续10通道缺失；0.5%帧平均亮度标准差的高斯噪声；整炉−5%至+5%线性亮度漂移；1%随机整帧缺失（只前向保持）。随机种子2026加炉编号。仅代表受控压力幅度，不是估计真实故障概率，不是新独立工业试验。

零提前量最终CO RMSE约6.598—6.599、CO₂2.323—2.324，纯光谱CO约11.040—11.111、CO₂4.000—4.012。扰动对总体误差影响小，与主策略高度依赖工艺输入、光谱历史平滑相符；不是所有严重故障均已可靠处理。相同条件的兼容全局/等权专家也一并报告，未只测试胜出模型。未扰动的重新推理必须与档案预测一致，通过后才计算扰动差异。

## 无标签逐帧回放与扩展定义域

Forecaster.update只接收炉ID、当前时间、当前2047维光谱/物理波长和当前原始氧耗；不接收烟气标签、整炉时长或未来帧。先加载Checkpoint和合成帧预热GPU，再开始单帧计时。每帧同时计算纯光谱/最终/时间/过程四类任务×三个提前量；特征、CPU/GPU传输、推理与CUDA同步都计入时间。换炉重置60帧历史；首帧全缺失拒绝；部分通道同帧插值、后续全帧只保持过去观测。

13,589包全部回放，60帧预热后12,999包有预测，首预测索引59即29.5秒。共同11,799时刻对照档案最大绝对差2.0981e−5（容差3e−4）。这是数值舍入量级的批量/单帧一致，不是仅检查GPU可用。

'''+table(lat[(lat.heat=='all')],['component','n','mean','median','p95','p99','max','above_half_second'],6)+'''

时间单位秒，四任务合计均值5.446ms、P95 10.685ms、最大18.865ms，未出现超过0.5秒的包。仅满足本机软件回放吞吐与因果接口要求；未验证现场采集通信、PLC接入、计数器重置故障、长期运行及真实新炉次漂移。

扩展域每个提前量使用所有模型可预测且目标存在的时刻：0秒12,999、15秒12,699、30秒12,399；不能与主域混为一张“提高后”的表。零提前量最终扩展域RMSE为CO7.884、CO₂2.652，明显高于主域6.599/2.324；过程7.787/2.632。炉末证据较弱，模型并未解决所有阶段。

## 全十炉未来使用版本

在严格验证完成后，把十炉全部作为训练资料，以既有候选的十折OOF尺度误差选择未来模型，按原先epoch中位数重训神经模型。主六输出选择XGB_F；独立纯光谱CO选择GRU20，CO₂选择FFT_MLP；过程参照L_P为主、30秒CO₂为Process_MLP。两个场景都保留完整十源Ridge/ExtraTrees/LightGBM专家、训练OOF组合权重与分组对象，即便它们未成为默认主模型。没有用全十炉模型重新评分并宣称泛化。

计划与小型模型索引在final/models；实际Checkpoint位于忽略的research/cache/continuous，SHA和训练炉清单在审计表。全十炉模型和九炉LOHO模型角色明确不同。没有把原始数据、字体或Checkpoint夹带提交。

## 审查、修正与交付

'''+f'全部研究测试58项通过；Phase5独立检查{v["checks"]:,}项通过，核对冻结文件、原目标索引、训练选择、每炉指标、积分、模型SHA、回放和全十炉部署范围。'+'''

本阶段开发中，扰动批量适配器最初漏用原推理的非负截断，由未扰动一致性断言发现并修复；测试的NaN预热区比较改用equal_nan。部署候选过滤明确排除纯任务中的过程残差与辅助过程基线。这些只修正新适配器/入口，没有修改已冻结Phase2B/3/4或主选择结果。图表排版检查纠正草稿轴单位为m³/s，数值及积分公式始终未改。

主入口final/README.md，CSV见final/tables和results；20个逐炉气体完整观测/预测CSV保存在忽略缓存，通过prediction_csv_manifest定位、校验与重建。原始光谱继续只读引用第一问正式接口。12张实际图均含PNG/SVG/PDF及独立可编辑图注，Times New Roman真实字形和PDF嵌入已检查。当前报告为内部技术交付，不是正式论文正文。
'''
    (P/'reports/Phase5最终实验验证.md').write_text(text)
    (P/'README.md').write_text('# Phase 5 完成\n\n[技术报告](reports/Phase5最终实验验证.md)；[最终交付入口](../final/README.md)。\n\nselect/lead_policy严格训练内选择；runtime无标签逐帧接口；replay十炉软件回放；ablations受控消融；robustness固定权重扰动；deploy全十炉未来使用版本。audit保存登记、Checkpoint运行状态引用及独立验证。数值、图表与模型索引在final。58项全研究测试通过，独立检查11,813项通过。\n')
if __name__=='__main__':run()
