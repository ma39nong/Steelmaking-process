import json
import pandas as pd
from problem3.continuous.src.common import BASE
from problem3.phase2b.src.report import table
P=BASE/'phase3'
def run():
    m=pd.read_csv(P/'results/macro_metrics.csv');ch=pd.read_csv(P/'results/choices.csv');status=json.loads((P/'audit/gpu_run_status.json').read_text());neural=[]
    for name in status['complete_families']:
        jobs=json.loads((P/'audit'/f'{name}_jobs.json').read_text());neural.append(dict(model=name,parameters=jobs[0]['parameters'],fit_units=len(jobs),trained_epochs_mean=sum(r['trained_epochs'] for r in jobs)/len(jobs),peak_allocated_GiB=max(r['peak_allocated_bytes'] for r in jobs)/1024**3,fit_seconds=sum(r['seconds'] for r in jobs)))
    counts=ch.groupby(['group','chosen']).size().rename('selected_outputs').reset_index();counts.to_csv(P/'results/adoption_counts.csv',index=False)
    text='''# Phase 3：基础预测器与因果时序模型研究

## 研究范围与证据性质

本阶段完成有限传统、非线性、光谱编码与因果时序模型的真正训练，不以相关性替代预测。继续采用已探索过的同一十炉，所有主要结果来自外层完整留一炉；不称为新独立数据。三个固定任务0/15/30秒，源索引59至n−121，共11,799时刻。CO/CO₂每炉等权，时间点加权仅补充，未把密集帧数当独立炉次数。

Phase 2B的原始数值与模型均保留；E2独立时间融合遗漏按原任务补齐，详见其更正报告。该补全及Phase2全谱/PCA/PLS历史控制作为既有方法继承，不根据Phase3外层排名新增或改调神经网络。12组小型神经配置保持固定。随机种子复核明确区分纯光谱与过程/融合输入组，避免强过程变量模型排挤纯光谱任务；每外层各取本输入组内层最好的一个神经家族，至多两家族，再训练123/2026，原42保留。原登记和这两项范围说明均保存在audit，发生在对应补全或种子结果检查前。

## 数学与文献对应

|Family|Mechanism|Evidence / scope|
|---|---|---|
|Ridge / PCA / PLS|Heat-equal train-only scaling; regularized regression / latent projection|R06; Phase2 full-spectrum and supervised single/joint controls inherited|
|LightGBM / ExtraTrees / XGBoost / CatBoost|Finite nonlinear tree regressors on compact spectral/process inputs|R02; independent instantaneous-flow implementations, not cumulative-decarbonization reproduction|
|RBF-SVR|Kernel regression; C3, epsilon.1, gamma scale|Small-data nonlinear control; at most384 evenly spaced training points per heat, complete test supports|
|FFT-Ridge / FFT-LightGBM / FFT-MLP|First32 wavelength-rFFT magnitudes plus brightness|R01 inspiration; common physical grid, no full-heat temporal FFT; unavailable fulltext not fabricated|
|Polynomial-MLP|Degree12 Legendre wavelength coefficients plus brightness|R01-inspired independent choice; not a claimed exact paper configuration|
|Wavelet-Ridge|db4 four-level same-frame coefficient moments|R06; wavelet instead of a broad iPLS search|
|MLP / independent MLP|Two compact nonlinear layers; shared or separate gas trunks|Joint six-output scale-normalized regression versus gas-separated trunks|
|CNN|2047-channel relative spectra; stride4 wavelength convolutions, brightness side branch|R06; full spectral input, not a64-bin feature probe|
|TCN5 / TCN20|Two convolutions per left-padded dilation block|R07; receptive fields13/29 frames, effective history limited to5/20 frames|
|GRU20|Unidirectional recurrent history model|Mechanism control against TCN, no future state|
|CNN-TCN20|Shared per-frame wavelength encoder then causal temporal encoder|Independent finite end-to-end candidate, not presumed superior|
|Fusion-TCN20 / process MLP|Spectral history plus current causal process branch; process-only neural control|R03-inspired time-domain combination without copying large-data ABCA|
|Cross-fitted residual probes|Training-heat OOF baseline residuals, shrink0/.5/1|Phase2B inheritance; no base model self-fit residual labels|

没有可靠元素身份或足够新时间异质性证据，不冒充实现物理谱线归属、完整VTR、TDPCM或ABCA。R08/R09的专家机制进入Phase4，而非用它们的论文名称替代实际训练。

## 训练与选择

CPU新增15个固定配置，每个45个八炉集合与10个九炉集合，825个任务；复用Phase2B固定配置、必要时间融合对照以及冻结Phase2预测，不无意义重训完成任务。SVR固定稀疏训练采样不是测试删点；所有测试炉仍完整共同范围。PCA/PLS、均值/方差及回归均限于实际训练炉，六个目标为两气体×三提前量；Ridge各列独立，PLS联合监督仅看训练标签。

GPU单主任务，独立仓库外环境PyTorch2.10.0+cu128，RTX5090 sm120实测矩阵、卷积、GRU前后向通过。AdamW lr.001、weight decay.0001、batch512、梯度裁剪1、BF16混合精度、最多80epoch、patience10；不是以显存占满为目标。GPU预加载固定数组取代多进程DataLoader，按混合训练批的每炉权重校正损失。原始采样点相关性不改变评价单位。

内层模型只拟合八炉，使用内层第九炉早停；外层测试炉绝不参与早停或尺度拟合。每个外层最终九炉模型的固定训练轮数为其九个内层最佳epoch中位数，重新初始化后使用全部九炉。主损失为六个训练尺度标准化目标MSE平均，避免CO量纲幅度主导CO₂。TCN左填充，GRU单向，CNN只在波长维作对称邻域处理。模型和预处理未来扰动、标签隔离及Checkpoint回读测试均单列，不把网络因果性当作整个输入管线自动因果。

额外种子只由对应外层训练内层成绩决定，预先规定三种子均值，不看测试炉选种子。固定家族42结果和训练选择的种子均值策略分开保存；部分家族仅在其竞争外层折复核，不能把这些局部种子记录标成该家族三种子的完整十炉验证。十炉完整性由最终策略保证。

Table 1. Actual neural parameters, fit units and measured GPU allocation. Epoch statistics include early-stop fits and complete-training refits; time sums describe fit compute, not parallel CPU wall time.

'''
    text+=table(pd.DataFrame(neural))
    text+='\n## 固定提前量的训练选择策略\n\nTable 2. Nested training-selected policies. Errors are raw gas observations in m³/s; paired gains use the same target-matched time baseline.\n\n'
    text+=table(m[m.candidate.str.startswith('policy_')&(m.evaluation_label=='y')][['candidate','gas','horizon_s','macro_rmse','macro_nrmse','macro_gain_percent','gain_ci_low','gain_ci_high','positive_heats']])
    text+='\n## 固定家族比较与采用原因\n\nTable 3. All fixed-family zero-lead controls. These outer results are descriptive comparisons, not a post-hoc winner selection.\n\n'
    text+=table(m[(~m.candidate.str.startswith('policy_'))&(m.horizon_s==0)&(m.evaluation_label=='y')][['candidate','gas','macro_rmse','macro_nrmse','macro_rapid_rmse','worst_nrmse']])
    text+='\nTable 4. Adoption counts from training-inner decisions; opportunities are output-specific (two gases, three leads, ten folds), not additional independent heats. Zero-count families remain documented fixed controls.\n\n'+table(counts)
    text+='''
采用或拒绝以该折内层标准化误差为准：未胜出的家族保留真实预测与失败证据，不能用外层最好结果追溯修改选择。每个气体保留传统光谱、非线性/时序与过程/融合候选；最终策略允许两气体及不同提前量使用不同家族。不能由融合绝对RMSE较低自动归因光谱，条件贡献在Phase5对匹配过程基线及输入消融单独验证。

## 交付与局限

每个神经拟合任务保存最佳Checkpoint、预处理buffers、训练/验证曲线、配置、训练及验证炉、种子、实际epoch、参数数与峰值显存；CPU同样保存配置、模型与样本外预测。位置及状态见audit，Checkpoint留在忽略的research/cache/continuous，不发布原始数据或大型权重。完成单位可恢复；若单位内部中断，仅重做该未完成单位，而非重训全部模型。

results含全部固定家族、策略、内层、逐炉与种子指标；被策略实际采用的Phase2模型重建为无原始数据的小型线性/历史系数，并检查与冻结预测一致。源报告、输入指纹、169个早期冻结文件及完整Phase2B冻结清单均验收，实际测试与检查数见audit。

限制：只有十炉；相同已探索数据的后续方法比较；神经超参数仅有限单组；早停六输出平均可能牺牲个别气体/提前量；64波段形态与2047通道CNN分属不同输入表达；部分纯光谱与过程家族竞争条件不同，不能混为同输入优劣；多重比较区间不作严格显著性结论。无论深度结果如何，继续Phase4的整体、分组与自适应组合，不因单个模型失败停止。
'''
    (P/'reports/Phase3基础预测模型研究.md').write_text(text)
if __name__=='__main__':run()
