"""Read-only reconciliation of completed studies; no fitting or candidate search."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'problem3';P=BASE/'phase8'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
SOURCES=[
 ('Phase2','P2_feature_probe','phase2/results/macro_metrics.csv','phase2/results/outer_metrics.csv'),
 ('Phase2B','P2B_condition_probe','phase2b/results/macro_metrics.csv','phase2b/results/outer_metrics.csv'),
 ('Phase2B_E2','P2B_time_joint','phase2b/results/time_joint_macro_metrics.csv','phase2b/results/time_joint_outer_metrics.csv'),
 ('Phase3','P3_family_or_inner_policy','phase3/results/macro_metrics.csv','phase3/results/outer_metrics.csv'),
 ('Phase4','P4_compatible_experts','phase4/results/macro_metrics.csv','phase4/results/outer_metrics.csv'),
 ('Phase5','P5_primary_selection','final/tables/comparison_macro.csv','final/results/comparison_per_heat.csv'),
 ('Phase5_ablation','P5_fixed_ablation','final/tables/ablation_macro.csv','final/tables/ablation_per_heat.csv'),
 ('Phase7_A','P7_fixed_expression_Ridge','phase7/results/A_macro_metrics.csv','phase7/results/A_outer_metrics.csv'),
 ('Phase7_B','P7_gated_residual','phase7/results/B_macro_metrics.csv','phase7/results/B_outer_metrics.csv')]

def run():
    for name in ['audit','tables','notes','paper','figures']: (P/name).mkdir(parents=True,exist_ok=True)
    frozen=P/'audit/frozen_before_phase8.json'
    if not frozen.exists():
        files=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
        dump(frozen,dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),files=[dict(path=f,sha256=sha(ROOT/f)) for f in files if f and not f.startswith('problem3/phase8/')]))
    records=[];checks=[];sources=[]
    for stage,protocol,mp,pp in SOURCES:
        macro=pd.read_csv(BASE/mp);per=pd.read_csv(BASE/pp)
        if stage=='Phase2':
            # Frozen Phase2 summarizes selected families and selected lead/history as policies.
            per.loc[per.stage.isin(['C','Q2_prior']),'family']='training_selected_low'
            per['horizon_s']=per.horizon_s.astype(str);per['history']=per.history.astype(str)
            per.loc[per.stage.isin(['D','Q2_prior']),['horizon_s','history']]='policy'
        keys=[k for k in ['candidate','feature','stage','gas','family','horizon_s','history','evaluation_label','role'] if k in macro and k in per]
        metrics=[c for c in macro if c.startswith('macro_') and c[6:] in per]
        for k in keys:
            macro[k]=macro[k].astype(str);per[k]=per[k].astype(str)
        grouped=per.groupby(keys,dropna=False)
        for i,row in macro.iterrows():
            key=tuple(row[k] for k in keys);z=grouped.get_group(key if len(keys)>1 else key[0])
            heat='outer_test' if 'outer_test' in z else 'outer'
            assert z[heat].nunique()==10 and len(z)==10,(stage,i,'ten independent heats')
            for col in metrics:
                value=z[col[6:]].mean();expected=row[col]
                assert np.isclose(value,expected,atol=1e-8,rtol=1e-8,equal_nan=True),(stage,i,col,value,expected)
            checks.append(dict(stage=stage,source=mp,row=int(i),heats=10,checked_metrics=len(metrics)))
        r=macro.copy();r.insert(0,'protocol_id',protocol);r.insert(0,'research_stage',stage);r['source_table']=mp;r['source_row']=np.arange(len(r));r['unit_rmse']='m3/s';records.append(r)
        sources.extend([dict(path=str(Path('problem3')/f),sha256=sha(BASE/f),rows=len(t)) for f,t in [(mp,macro),(pp,per)]])
    registry=pd.concat(records,ignore_index=True);registry.to_csv(P/'tables/results_registry.csv',index=False)
    pd.DataFrame(checks).to_csv(P/'audit/macro_reconciliation.csv',index=False)
    main=pd.read_csv(BASE/'final/tables/comparison_macro.csv');main=main[main.evaluation_label.eq('y')&main.horizon_s.eq(0)]
    keys=['time','pure','process','global_best','global_fusion','fusion_ensemble_selected','final']
    main[main.candidate.isin(keys)].to_csv(P/'tables/01_primary_policy.csv',index=False)
    ab=pd.read_csv(BASE/'final/tables/ablation_macro.csv');ab[ab.horizon_s.eq(0)&ab.candidate.isin(['process_lgbm_full','process_lgbm_no_flow','pure_history_full42','pure_history_removed42'])].to_csv(P/'tables/02_fixed_ablations.csv',index=False)
    a=pd.read_csv(BASE/'phase7/results/A_macro_metrics.csv');a=a[a.feature.eq('hist5')&a.horizon_s.eq(0)&a.evaluation_label.eq('y')]
    a[a.candidate.isin(['policy_A0','policy_A1','policy_A2','policy_A3'])].to_csv(P/'tables/03_domain_mapping.csv',index=False)
    a[a.candidate.isin(['policy_A0','policy_C_process_TO','policy_C_optical_TO'])].to_csv(P/'tables/04_matched_process_addition.csv',index=False)
    b=pd.read_csv(BASE/'phase7/results/B_macro_metrics.csv');b[b.evaluation_label.eq('y')&b.candidate.isin(['process','policy_state','policy_B'])].to_csv(P/'tables/05_conditional_residual.csv',index=False)
    pair=pd.read_csv(BASE/'phase7/results/paired_comparisons.csv');pair[pair.feature.eq('hist5')&pair.horizon_s.eq(0)].to_csv(P/'tables/06_domain_and_addition_gains.csv',index=False)
    rows=[
      ('P5_FINAL','final','原Final主预测策略','多源预测与全局/专家训练内选择','九炉内部选家族、组合与参数，十炉外层评价','P5_primary_selection','保持正式主策略'),
      ('P5_GLOBAL_BRANCH','global_best','Final实际全局分支','工艺、光谱、融合及残差候选内选','Phase3 policy_best；与专家分支比较内层NRMSE','P5_primary_selection','与global_fusion及兼容全局分开'),
      ('P5_COMPATIBLE_GLOBAL','fusion_global_compatible','组合机制的兼容全局参照','Phase4同候选池内选全局模型','训练上下文内Ridge/ExtraTrees/LightGBM家族选择','P5_primary_selection','原专家+3.24%/+0.89%的参照'),
      ('P5_GROUP','fusion_group','训练内选择的分组策略','KMeans两/三组、硬/软路由','仅用训练炉选择分组及路由策略','P5_primary_selection','与固定group_soft_2显示对照区分'),
      ('P5_FUSION_EXPERT','fusion_ensemble_selected','融合组合内选策略','等权、分组、自适应、协同及异构组合候选','Phase4全部登记策略内选，可退回global','P5_primary_selection','不是Final，也不是强制等权单炉专家'),
      ('P5_GLOBAL_FUSION','global_fusion','重要全局融合对照策略','全局融合候选的训练内选择','CO:7折XGB_F/3折ET_F；CO2:9折XGB_F/1折ET_F','P5_primary_selection','不是单一固定算法'),
      ('P5_OPTICAL','pure','独立纯光谱预测策略','谱形历史及频域候选与专家选择','每个气体与提前量独立内选','P5_primary_selection','原题光谱预测路径'),
      ('P5_PROCESS','process','工艺内选对照策略','时间、累计氧耗与因果差分','原候选范围内独立内选','P5_primary_selection','与固定无差分LightGBM分开'),
      ('P5_LGBM_TO','process_lgbm_no_flow','固定强工艺基线与消融','两项观测量的五列展开，固定LightGBM','配置固定，外层九炉拟合、一炉测试','P5_fixed_ablation','未纳入原Final选择器，不升级为新Final'),
      ('P7_A0','policy_A0','固定表达机制基准','hist5 264维，Global Ridge','正则在训练内部选择','P7_fixed_expression_Ridge','域方法的直接参照'),
      ('P7_A1','policy_A1','既有分组机制对照','原KMeans两组软路由，相同hist5/Ridge','原训练上下文分组，内选正则','P7_fixed_expression_Ridge','仅继承分组路由，不称原完整家族策略'),
      ('P7_A2','policy_A2','气体条件下的域映射改进','原始波长元数据硬分域Ridge','内选正则，新域退回全局','P7_fixed_expression_Ridge','CO局部适用改进，CO2变差'),
      ('P7_A3','policy_A3','部分共享方法与机制比较','Global + gamma × OOF-domain-residual','内选正则与gamma，残差按整炉交叉拟合','P7_fixed_expression_Ridge','完整数学机制保留，不作为总体优胜模型'),
      ('P7_TO','policy_C_optical_TO','工艺条件化光谱映射','固定hist5加五列时间/累计氧耗','同Ridge与正则网格、相同样本','P7_fixed_expression_Ridge','对纯光谱与纯工艺分别报告增量'),
      ('P7_B','policy_B','条件增量消融','固定工艺LightGBM与光谱分量稀疏残差','信号稳定性和双重收益门槛；按气体触发','P7_gated_residual','仅两例CO2触发，保留为条件性修正试验'),
      ('FULL10','XGB_F / GRU20 / FFT_MLP','未来使用重训版本','全部十炉参与训练','既有训练OOF选择后重训','deployment_training_only','与外层验证成绩分开')]
    pd.DataFrame(rows,columns=['model_id','archive_key','paper_role','mechanism','selection','protocol_id','disposition']).to_csv(P/'tables/model_registry.csv',index=False)
    choices=pd.read_csv(BASE/'phase3/results/choices.csv');gf=choices[choices.group.eq('fusion')&choices.horizon_s.eq(0)]
    assert gf.groupby(['gas','chosen']).size().to_dict()=={('co','ET_F'):3,('co','XGB_F'):7,('co2','ET_F'):1,('co2','XGB_F'):9}
    gf.to_csv(P/'tables/global_fusion_identity.csv',index=False)
    def value(candidate,gas):return float(a[a.candidate.eq(candidate)&a.gas.eq(gas)].macro_rmse.iloc[0])
    ratio=100*(1-value('policy_A2','co')/value('policy_A0','co'))
    paired=float(pair[pair.feature.eq('hist5')&pair.horizon_s.eq(0)&pair.gas.eq('co')&pair.candidate.eq('policy_A2')&pair.baseline.eq('policy_A0')].mean_gain_percent.iloc[0])
    summary=json.loads((BASE/'results/analysis_summary.json').read_text())
    facts=dict(phase1=dict(frames=summary['frames'],heats=summary['heats'],spectral_channels=2047,q1_repairs=summary['repairs'],reliable_q2_windows=summary['q2_accepted'],all_q2_windows=summary['q2_windows']),phase6=dict(transfer_records=len(pd.read_csv(BASE/'phase6/results/transfer_diagnostics.csv')),domain_interpretation='joint acquisition and production conditions; not an isolated instrument effect'),phase7=dict(A2_co_ratio_of_macro_rmse_gain_percent=ratio,A2_co_mean_of_paired_gains_percent=paired,B_triggered_outputs=2,B_outer_correction_instances=4))
    dump(P/'tables/research_facts.json',facts)
    dump(P/'audit/source_manifest.json',sources+[dict(path='problem3/results/analysis_summary.json',sha256=sha(BASE/'results/analysis_summary.json'))])
    dump(P/'audit/numerical_reconciliation.json',dict(passed=True,macro_rows=len(checks),metric_equalities=sum(r['checked_metrics'] for r in checks),protocols=len(SOURCES),all_outer_groups_have_ten_heats=True,A2_macro_ratio_gain_percent=ratio,A2_mean_paired_gain_percent=paired,Global_Fusion_identity='inner-selected ET_F/XGB_F policy',new_model_fits=0,original_Final_retained=True))
    print('Reconciled',len(checks),'macro rows;',sum(r['checked_metrics'] for r in checks),'metric equalities; no model fitting')

if __name__=='__main__':run()
