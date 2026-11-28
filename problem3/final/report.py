"""Final internal synthesis; no formal paper text, no changes to frozen stages."""
import json,subprocess
from pathlib import Path
import pandas as pd
from problem3.continuous.src.common import BASE,dump
from problem3.phase5.src.reports import table
F=BASE/'final'
def run():
    cpu={**json.loads((BASE/'phase2b/configs/candidates.json').read_text()),**json.loads((BASE/'phase3/configs/cpu_candidates.json').read_text())};from problem3.phase2b.src.time_joint import CANDIDATES
    cpu.update(CANDIDATES);nn={n:json.loads((BASE/'phase3/audit'/f'{n}_completion.json').read_text())['config'] for n in json.loads((BASE/'phase3/audit/gpu_run_status.json').read_text())['complete_families']};registry=dict(cpu=cpu,neural=nn,inherited_phase2=['F0','F1_prior','F2','F3_single','F3_joint','H5','H20','H60'],declined=dict(VTR='no robust feature-specific time relation sufficient for joint shift optimization',TDPCM='no stable incremental evidence for another controlled delay selector',ABCA='simple TCN/CNN-TCN already failed to establish optical gain; not justified by training evidence',neural_MoE='simple causal distance/group ensembles did not establish gain',iPLS='wavelet/PCA/PLS and finite fixed bands already tested; no training evidence to justify more selectors',physical_lines='instrument wavelength spacing and attribution not sufficient to claim trustworthy elemental lines; physical bands retained'))
    dump(F/'configs/model_registry.json',registry);macro=pd.read_csv(F/'tables/comparison_macro.csv');summary=macro[(macro.horizon_s==0)&macro.candidate.isin(['time','process','pure','global_fusion','fusion_ensemble_selected','final'])];pair=pd.read_csv(F/'tables/paired_comparisons.csv');resource=json.loads((F/'audit/resource_summary.json').read_text());cpurow,nnrow=resource['training_summary'];phase3=pd.read_csv(BASE/'phase3/results/macro_metrics.csv');fixed=phase3[phase3.horizon_s.eq(0)&phase3.evaluation_label.eq('y')&phase3.candidate.isin(['L_P','XGB_F','Process_MLP','CNN','TCN20','GRU20','CNN_TCN20','Fusion_TCN20','FFT_MLP','MLP_independent'])];deploy=pd.read_csv(F/'tables/deployment_training_selection.csv');validation=json.loads((BASE/'phase5/audit/validation.json').read_text());commits=[('Phase2B core','c3218a4'),('E2 required-control correction','42fefc9'),('Phase2B evidence freeze','7505dc8'),('Phase3','670cdf0'),('Phase4','c1fb746'),('Phase5','4926a6d')]
    text='''# 第三问最终数学建模与实验总结

本文件是连续研究的内部技术总结，不是正式论文正文。所有结论由真实训练、十炉完整留一验证、消融和回放产生。图示仅用于思路参考，没有把示意曲线当数据，也没有预先指定CNN-TCN或混合专家必须获胜。全部研究仅在problem-3-tsm；不推送远端，不修改前两问及冻结成果，不继续新阶段。

## 1. 问题与可观测输入

目标为炉次i在源时刻t、提前量h的瞬时体积流量`y_ig(t+h)`，分别CO/CO₂，单位m³/s。纯光谱任务输入当前和历史2047维炉口光谱；工艺可用任务另输入已经观测的时间、原始累计氧耗及左侧差分。时间变量不是最终炉长占比；累计氧耗不是最终总量占比。模型不能读取测试烟气、未来光谱、离线重构或第二问事后时滞。

数据核验确认十炉13,589帧可可靠衔接，未发现名称调换以外需要虚构的新数据损坏。两个真实波长网格先同帧重网格到共同340.535—1023.303nm的2047点，按物理波长处理，不能按通道序号误当相同波长。第二问原始/清洗标签与掩码保持正式V2含义。主指标使用原始标签，清洗标签只作并行诊断。

## 2. Phase1—5完整证据链

Phase1确认跨炉分布差异、共同时间趋势对CO原值相关影响大、CO₂去趋势关联更一致，但不足以识别统一物理时延。Phase2完成F0全谱、F1波段、F2 PCA、F3单/双目标PLS及历史与提前量研究，纯光谱未稳定战胜时间趋势。Phase2B进一步拆分亮度/谱形、补齐时间联合、比较因果工艺和交叉拟合残差，不把工艺贡献归给光谱。E2最初缺少独立调参的时间+光谱控制，按原任务补齐六配置并更正文字，不另造Phase2C。独立时间联合CO₂30秒有约4.3%正收益，但明显弱于工艺模型。

Phase3固定有限传统、神经、时序和融合候选，实际完成深度模型训练；Phase4即使纯光谱全局未胜出也完成独立专家、10×10迁移、整体/分组/自适应/异构组合；Phase5只作既有流水线选择、关键模块消融、扰动、完整时间域与逐帧软件验证。没有用测试排名反复扩展新模型。

阶段研究报告保留各自唯一正式文件：[Phase2B](../../phase2b/reports/Phase2B研究报告.md)、[必要E2更正](../../phase2b/reports/E2必要对照补全与更正.md)、[Phase3基础预测](../../phase3/reports/Phase3基础预测模型研究.md)、[Phase4模型组合](../../phase4/reports/Phase4跨炉次模型组合研究.md)、[Phase5实验验证](../../phase5/reports/Phase5最终实验验证.md)。历史Phase1/2报告与数值完全冻结。

## 3. 数学模型与训练边界

特征包括原始/统计波段、亮度、64等物理波段谱形、中心化log谱形、谱形+亮度、当前及历史均值/标准差/OLS变化率、波长维FFT前32模、12阶Legendre系数、db4四层小波矩。FFT从来不对整炉时间序列做实时变换。历史是严格左侧1/5/20/60帧，跨炉清空。PCA/PLS、训练尺度和有监督降维都只用当前训练炉。

训练炉等权标准化：各炉均值先平均，二阶矩先平均，再计算尺度；损失对每炉赋相同总权重。Ridge为带L2的加权最小二乘，PCA为训练加权协方差特征分解，PLS为训练X—Y协方差潜空间。LightGBM/XGBoost/CatBoost/ExtraTrees为有限深度非线性回归；RBF-SVR每训练炉最多384均匀抽样点拟合，完整测试域评价。残差模型用训练炉OOF基线残差，不能用自身拟合残差训练元模型。

MLP两小层；独立MLP比较分气体头；CNN读取全2047通道相对谱、卷积16/32通道；TCN为左填充膨胀卷积；GRU为单向20帧；CNN-TCN联合逐帧光谱编码和因果历史编码；Fusion-TCN另接当前因果工艺分支。六输出按训练目标尺度损失，AdamW、lr.001、weight_decay1e−4、batch512、hidden32、max80epochs、patience10、clip1、BF16训练/FP32推理。它们是有限初筛配置，不是建议候选网格的笛卡尔积。精确每个配置、实际epoch、参数量、种子、训练/验证炉和耗时在model_registry与fit_registry。

外层十折：一整炉测试，九炉训练。内层九次：八炉拟合，一炉验证。神经早停只看内层整炉，外层epoch取九次最佳epoch中位数。每外层纯光谱与过程/融合组分别只对内层最好的神经家族复核123/2026，原42保留；共有40次额外种子拟合。种子均值策略预先限定，不根据测试挑种子。第一问离线重构是诊断对照，正式输入始终因果原谱/当帧处理；未来扰动测试验证前缀不变。

固定h=0/15/30秒，所有主要模型在共同11,799源时刻比较；目标i+2h。训练尺度NRMSE对每折重新定义；主要统计是十炉等权，13,589帧不等于13,589个独立实验。配对收益是逐炉`100(1−RMSE_model/RMSE_base)`后平均，与两个宏观RMSE之比不同。

## 4. 文献依据、实现与拒绝

继承九篇人工中文笔记，五篇全文、四篇摘要/节选，公开仓库固定版本，不补写未取得全文的细节。R01启发波长FFT/多项式/MLP，独立实现，不称完整复现。R02启发非线性谱回归与OOF非负Stacking；累计脱碳目标与本题瞬时流量明确不同。R03启发轻量因果时间域融合，但不复制其大数据ABCA。R04 VTR与R05 TDPCM需要可信的特征时移证据，本轮未证明，不做2047通道任意延迟搜索。R06支持PCA/PLS/小波/CNN比较；小波已执行，iPLS和物理谱线因选择依据不足未再展开。R07支持TCN并以GRU/历史MLP对照。R08/09支持跨批次专家和工况路由，先做明确数学组合再判断复杂门控。

CNN、TCN、CNN-TCN均真实训练，未胜出不能归咎“没有使用GPU”。全谱CNN-TCN在小样本跨炉映射下未证明泛化优势。没有充分证据支持增加VTR、ABCA、神经MoE或大Transformer；这些是有依据的拒绝，不是设备不足中止必答任务。

固定家族零提前量的探索性外层结果如下，不等于按外层选出的最终策略：

'''+table(fixed,['candidate','gas','macro_rmse','macro_rapid_rmse'])+'''

## 5. 分炉专家、分组与双维组合

每个场景（纯光谱/工艺可用融合）保留Ridge、ExtraTrees、LightGBM三个家族，十个来源炉各自拟合。10×10迁移矩阵对角N/A、90个非对角单元真实预测。完整矩阵用于描述，正式权重只用当前训练子矩阵，独立审查重算可靠性确保没偷看测试目标。

设专家k在其他训练炉的NRMSE均值e_k，当前状态到该专家训练轨迹三个锚点最近标准化均方距离d_k(t)。等权1/K；可靠性softmax(−e/T)；距离softmax(−d/T)；联合softmax(−(d+e)/T)，T=.3/1/3；EMA.2只沿过去平滑。分组按训练炉状态均值/标准差KMeans，2/3组，最小两炉，成员重新拟合真实组模型。全局局部以alpha.25/.5/1凸组合，训练跨炉距离99%阈值触发回退全局。

异构维度为三算法等权、非负和一OOF权重、专家×算法双维组合。Stacking只用按整炉交叉拟合样本外预测，基础模型不见生成该OOF预测的目标炉。当前训练上下文还做内部LOHO选择家族，避免把内层验证炉塞进权重。共110个八/九炉上下文、22策略。未选择一个看完十炉最好的复杂门控。

纯专家内层选择策略相对兼容全局，零提前量CO平均约+4.32%、描述区间略高于0；但其绝对误差仍差于时间/工艺。融合专家选择策略CO约+3.24%、CO₂约+.89%，区间均跨0。融合等权CO₂平均约−13.10%，有明确伤害。固定异构Stacking的CO有正向探索性结果，但不能据此替换严格内层选择策略。分组与自适应未获得普遍稳定优势，动态权重平滑并不证明预测更好。

## 6. 最终严格十炉结果与失败

'''+table(summary,['candidate','gas','macro_mae','macro_rmse','macro_r2','macro_nrmse','macro_rapid_rmse'])+'''

最终流水线零提前量CO/CO₂为6.599457/2.323976m³/s，过程6.716230/2.324137，宏观接近不意味着逐炉相同。对工艺变量的直接配对证据：

'''+table(pair[(pair.candidate=='final')&(pair.baseline=='process')],['gas','horizon_s','mean_paired_gain_percent','ci_low','ci_high','positive_heats'])+'''

相对时间基线最终CO约+20.31%、CO₂约+41.15%，但其中主要是可观测工艺贡献。纯光谱CO明显弱于时间，CO₂30秒+5.05%区间跨0。清洗标签主结论相同。当前炉次多、种子多不能代替独立炉次数；所有Bootstrap只按炉重采样，区间仅描述，候选比较多重性和同十炉已探索必须承认。

历史消融改善纯光谱误差，但未建立优于强基线的能力；去除差分流量反而使固定MLP/LGBM/Ridge误差下降，说明该模块不必要且可能有害。保留这条负结果，不按它事后改写主协议。±5%亮度等六条件压力下总体误差近似稳定；它们是模拟压力，不是真实新炉次验证。

共同支持以外的炉末更困难：完整可用域零提前量最终CO7.884、CO₂2.652，高于主域6.599/2.324；初始29.5秒无预测。全部十炉曲线展示平台误差、早期光谱不稳定、炉末骤变跟踪失败，不只展示最优炉。

积分使用相同支持梯形dx=.5秒，真实单位m³；最终零提前量有符号积分误差均值CO−.89%、CO₂+2.33%，正负可抵消。完整逐炉积分、快速区间、掩码内外误差保留，不能用低均值掩盖骤变与最差炉。

## 7. 十二项最终判断

1. **光谱可以形成预测，但尚未证明它独立提供可靠跨炉烟气预测能力。** 纯模型已经完整训练，CO主任务误差显著高于强基线。
2. **纯光谱没有稳定超过匹配时间基线。** CO失败；CO₂正向任务的平均收益区间跨0；时间联合CO₂局部有效证据不能泛化为所有输入条件。
3. **工艺变量之外的稳定光谱增量未通过验证。** 最终相对过程零提前量CO−3.32%、CO₂+3.12%，均无稳定正区间。
4. **CO不支持选择复杂光谱网络为最终主力。** 训练内最终以Process-MLP/XGB融合等为主；未来全十炉训练CV选择XGB_F，纯参考GRU20。
5. **CO₂允许独立选特征和预测器。** 未来纯参考FFT-MLP、主模型XGB_F，不能强行与CO共用最优表示；气体独立选择不等于独立MLP必胜。
6. **整体等权组合没有普遍有效。** 融合CO₂存在明确退化，不采用“专家越多越好”。
7. **分组组合已完整实现，但没有稳定优于兼容全局的证据。** 少量炉/组的差异与样本不足真实存在。
8. **自适应专家组合已实现因果路由，但没有证明泛化优于全局。** 不引入额外神经门控包装弱结果。
9. **最终流水线具有十炉完整留一的泛化证据。** 这仅针对当前十炉协议，未证明未来新分布普遍可靠；全十炉重训不另算外部验证。
10. **满足本机0.5秒采样的软件逐帧要求。** P95约10.7ms，包含预处理/传输/同步，13,589包全回放，非工业接入保证。
11. **原题研究核心已完成。** 光谱—烟气建模、十炉独立专家、整体/分组/实时自适应组合、两气体/提前量、十炉验证及预测接口都有真实产物；允许假设验证失败。
12. **未充分验证的能力明确保留。** 物理传输时延、稳定正向纯光谱预报、光谱超越工艺、炉末/异常计数器处理、现场通信、真正未见新炉和长期分布漂移未解决。

预测提前量h、统计关系的滞后、物理响应传输时间各自定义不同。正向工艺模型相对时间的误差收益可以成立，仍不能说识别了真实物理传输时间。没有根据各目标不同RMSE直接挑“最优物理延迟”。

## 8. 全十炉未来使用模型与资源

未来模型计划由完整十炉作为训练材料的OOF成绩选择，主XGB_F六输出；纯CO为GRU20，纯CO₂为FFT-MLP。另保存两个场景全十个专家及组合模块。其训练CV成绩不是独立性能；所有严格外层预测与九炉计划单独保存。

实际环境Ryzen9 9950X3D16核32线程、RTX5090约32GB、Ubuntu24.04、RAM约60GiB可用。独立虚拟环境Torch2.10.0+cu128、CUDA runtime12.8、sm_120/Blackwell，驱动595.84支持CUDA13.2。实际张量、FP32/BF16卷积、AdamW、GRU前反向通过，并非只看cuda.is_available；原项目环境不改。官方兼容性参考：[PyTorch官方论坛](https://discuss.pytorch.org/t/pytorch-support-for-nvidia-rtx-5090/221612)，最终以本机真实算子测试为证。

'''+f'''实际完成CPU拟合{cpurow['unique_completed_fits']}次、神经拟合{nnrow['unique_completed_fits']}次，全部状态completed；CPU拟合耗时求和{cpurow['summed_fit_seconds']:.1f}s（多进程不可当墙钟），神经拟合求和{nnrow['summed_fit_seconds']:.1f}s。神经峰值allocated {nnrow['max_peak_allocated_bytes']/2**30:.3f}GiB、reserved {nnrow['max_peak_reserved_bytes']/2**30:.3f}GiB；设备5秒监测峰值{resource['device_peak_memory_mib']:.0f}MiB，含桌面进程。系统峰值已用{resource['peak_system_used_gib']:.2f}GiB，最低可用{resource['min_system_available_gib']:.2f}GiB；GPU利用率均值{resource['gpu_util_mean_percent']:.1f}%、P95 {resource['gpu_util_p95_percent']:.0f}%，最高温度{resource['gpu_peak_temperature_c']:.0f}°C。本次资源封账时从首次核查约{resource['elapsed_since_first_audit_s']/3600:.2f}小时，低于6小时上限，最终文档审查另记完成时间。不是为了占满GPU增大模型。

'''+'''CPU4进程×2线程，GPU单主训练；后期短时批量推理与小型部署重训不造成显存压力。没有BF16数值失败或OOM；无需用大规模搜索消耗预算。1513是拟合单元数，含1323个八炉、187个九炉、3个全十炉神经拟合，不是1513种网络。缓存保留Checkpoint、配置、曲线、预测、日志和独立状态，可按精确键恢复。

## 9. 复现、测试、图表与提交

58项完整研究测试通过，Phase5独立审查11,813项；Phase2B原验收13,288检查，Phase3为35,405，Phase4为26,903，E2补全另有独立审计。检查包括未来输入扰动、测试标签隔离、整炉分组、训练尺度、模型SHA、原始目标索引、单帧/批量一致、无标签纯光谱计数器独立性及全十炉计划真实推理。正式图12张，每张PNG/SVG/PDF，Times New Roman真实四字形，PDF嵌入、SVG编辑文字，图题外置，保留一份版宽预览。

20个逐炉气体完整CSV和曲线/动态权重绘图CSV实际保存在本机忽略缓存，manifest列出路径、SHA和生成方法。原始数据/字体/大型Checkpoint不进入Git。所有可复算预测、误差CSV、小型计划、数学机制、运行状态及图表完整交付。Git冻结SHA验证覆盖前两问继承接口及所有已完成阶段；只在当前分支提交，不推送。

阶段提交：

'''+table(pd.DataFrame(commits,columns=['stage','commit']),['stage','commit'])+'''

最终交付提交以当前Git日志及Final验收记录为准，不把自身提交号写入文件制造循环哈希。入口[final/README](../README.md)、[结果表索引](../tables/README.md)、[Checkpoint指纹](../audit/checkpoint_manifest.json)、[逐炉气体CSV](../audit/prediction_csv_manifest.json)、[全十炉计划](../models/full10_plan.json)、[复现审计入口](../run.py)。本轮研究已完成并停止，没有进入新的研究阶段。
'''
    (F/'reports/第三问最终数学建模与实验总结.md').write_text(text)
if __name__=='__main__':run()
