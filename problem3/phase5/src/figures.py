"""Actual scientific figures, editable captions and exact plotted data manifests."""
import json,importlib.util,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,CACHE,dump
from problem3.continuous.src.data import Data
from problem3.src.io import frozen_path,sha256,load_heat
spec=importlib.util.spec_from_file_location('q2fonts',frozen_path('q2','problem2/src/figure_fonts.py'));fonts=importlib.util.module_from_spec(spec);spec.loader.exec_module(fonts);fontaudit=fonts.configure()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
F=BASE/'final';OUT=F/'figures';RAW=CACHE/'final_plot_data';OUT.mkdir(exist_ok=True);RAW.mkdir(exist_ok=True)
colors={'time':'#777777','process':'#c97b27','pure':'#526da3','final':'#008d83'}
index=[];plotted=[]
def save(fig,name,caption,data_paths):
    for suffix in ['png','svg','pdf']:fig.savefig(OUT/(name+'.'+suffix),dpi=220,bbox_inches='tight',metadata={'Creator':'APMCM-B actual nested experiments'} if suffix=='pdf' else None)
    plt.close(fig);info=subprocess.check_output(['pdffonts',str(OUT/(name+'.pdf'))],text=True);assert 'TimesNewRoman' in info and ' yes ' in info;assert '<text' in (OUT/(name+'.svg')).read_text();index.append(dict(name=name,caption=caption,data=[str(p) for p in data_paths],pdf_font_info=info))
def paired_table():
    z=pd.read_csv(F/'results/comparison_per_heat.csv');rows=[];rng=np.random.default_rng(42)
    for a,b in [('final','process'),('final','time'),('pure','time'),('fusion_ensemble_selected','fusion_global_compatible'),('spectral_ensemble_selected','spectral_global_compatible')]:
        for gas in ['co','co2']:
            for tau in [0,15,30]:
                s=z[(z.gas==gas)&(z.horizon_s==tau)&(z.evaluation_label=='y')];x=s[s.candidate==a].set_index('outer').rmse;y=s[s.candidate==b].set_index('outer').rmse;gain=100*(1-x/y);v=gain.to_numpy();boot=v[rng.integers(0,10,(2000,10))].mean(1);rows.append(dict(candidate=a,baseline=b,gas=gas,horizon_s=tau,mean_paired_gain_percent=v.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),positive_heats=int((v>0).sum())))
    df=pd.DataFrame(rows);df.to_csv(F/'tables/paired_comparisons.csv',index=False);return df

def run():
    d=Data();p3=pd.read_csv(BASE/'phase3/results/outer_metrics.csv');comp=pd.read_csv(F/'results/comparison_per_heat.csv');macro=pd.read_csv(F/'tables/comparison_macro.csv');pair=paired_table()
    # Per-heat distributions and an equal-heat mean; display choices are not model selection.
    names=['policy_time','policy_process','CNN','TCN20','GRU20','CNN_TCN20','policy_fusion','policy_best'];labels=['Time baseline','Process baseline','Spectral CNN','Spectral TCN','Spectral GRU','Spectral CNN-TCN','Fusion policy','Global policy']
    z=p3[(p3.horizon_s==0)&(p3.evaluation_label=='y')&p3.candidate.isin(names)].copy();z.to_csv(F/'tables/plot_predictors.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(7.2,4.2),layout='constrained')
    for ax,gas in zip(axs,['co','co2']):
        for i,n in enumerate(names):
            values=z[(z.gas==gas)&(z.candidate==n)].rmse;ax.scatter(values,np.full(len(values),i),s=10,alpha=.55,color='#799ab6');ax.scatter(values.mean(),i,s=35,color='#ad4d43',marker='D',zorder=4)
        ax.set(yticks=range(len(names)),yticklabels=labels,xlabel='RMSE (m3/s)',title=gas.upper());ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    save(fig,'01_predictor_comparison','Zero-lead, ten-heat errors. Blue: each held-out heat; red diamond: equal-heat mean. Policies select using inner heats. All candidate results remain in Phase3 tables.',[F/'tables/plot_predictors.csv'])
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.7),layout='constrained')
    for col,gas in enumerate(['co','co2']):
        for name in colors:
            a=macro[(macro.gas==gas)&(macro.candidate==name)&(macro.evaluation_label=='y')].sort_values('horizon_s');axs[0,col].plot(a.horizon_s,a.macro_rmse,'o-',color=colors[name],label=name.capitalize())
        q=pair[(pair.gas==gas)&(pair.candidate=='final')&(pair.baseline=='process')].sort_values('horizon_s');axs[1,col].errorbar(q.horizon_s,q.mean_paired_gain_percent,yerr=np.stack([q.mean_paired_gain_percent-q.ci_low,q.ci_high-q.mean_paired_gain_percent]),fmt='o-',color=colors['final'],capsize=3);axs[1,col].axhline(0,color='#777',lw=.7)
        axs[0,col].set(title=gas.upper(),ylabel='Equal-heat RMSE (m3/s)');axs[1,col].set(title='Final vs process: '+gas.upper(),xlabel='Prediction lead (s)',ylabel='Paired RMSE gain (%)')
        for ax in axs[:,col]:ax.set_xticks([0,15,30]);ax.grid(alpha=.2)
    axs[0,0].legend(ncol=2);save(fig,'02_lead_and_increment','Matched source times and target-time baselines at 0/15/30 s. Bottom: mean per-heat gain over process-only policy with descriptive 95% heat-bootstrap intervals. Lead is not a physical transport delay.',[F/'tables/comparison_macro.csv',F/'tables/paired_comparisons.csv'])
    transfer=pd.read_csv(BASE/'phase4/results/transfer.csv');z=transfer[transfer.horizon_s==0];z.to_csv(F/'tables/plot_transfer_zero.csv',index=False)
    for scenario in ['spectral','fusion']:
        fig,axs=plt.subplots(3,2,figsize=(7.2,9.0),layout='constrained')
        for col,gas in enumerate(['co','co2']):
            vmax=float(np.quantile(z[z.gas==gas].rmse,.98))
            for row,family in enumerate(['Ridge','ExtraTrees','LightGBM']):
                zz=z[(z.scenario==scenario)&(z.family==family)&(z.gas==gas)];a=np.full((10,10),np.nan)
                for r in zz.itertuples():a[d.heats.index(r.source),d.heats.index(r.target)]=r.rmse
                ax=axs[row,col];im=ax.imshow(a,vmin=0,vmax=vmax,cmap='Blues');ax.set(title=family+' / '+gas.upper(),xticks=range(10),yticks=range(10),xticklabels=range(1,11),yticklabels=range(1,11),xlabel='Test heat',ylabel='Source heat');fig.colorbar(im,ax=ax,shrink=.75,label='RMSE (m3/s)')
        save(fig,'03_transfer_'+scenario,'Fixed single-source '+scenario+' models, zero lead. Diagonal omitted because fitted values are not transfer validation. Heat index is mapped in heat_index.csv. Top 2% may saturate the common gas-specific color scale. Complete numeric matrices include every lead and failure.',[F/'tables/plot_transfer_zero.csv',F/'tables/heat_index.csv'])
    pd.DataFrame(dict(index=range(1,11),heat=d.heats)).to_csv(F/'tables/heat_index.csv',index=False)
    # Every heat, both gases, including end-domain degradation.
    curvepaths=[]
    for page in range(2):
        fig,axs=plt.subplots(5,2,figsize=(7.2,10.4),layout='constrained')
        for row,h in enumerate(d.heats[page*5:page*5+5]):
            a,b=load_heat(h);r=np.load(F/'predictions'/f'{h}_replay.npz');idx=r['source_idx'];time=r['source_time'];df=pd.DataFrame(dict(source_idx=idx,source_s=time))
            for g,gas in enumerate(['co','co2']):
                ax=axs[row,g];truth=b[gas+'_raw'][idx];ax.plot(time,truth,color='#222222',lw=.8,label='Observed');df[gas+'_observed']=truth
                for task in ['process','pure','final']:ax.plot(time,r[task][:,g],color=colors[task],lw=.8,alpha=.9,label=task.capitalize());df[gas+'_'+task]=r[task][:,g]
                end=d.z[h]['time_axis'][d.z[h]['idx'][-1]];ax.axvspan(end,time[-1],color='#dddddd',alpha=.6);ax.set(title=h+' / '+gas.upper(),ylabel='Flow (m3/s)');ax.grid(alpha=.15)
                if row==4:ax.set_xlabel('Source time (s)')
            cp=RAW/(h+'_curves.csv');df.to_csv(cp,index=False);curvepaths.append(cp)
        axs[0,0].legend(ncol=4,fontsize=6.6,loc='lower left');save(fig,'04_all_heat_curves_'+str(page+1),'Zero-lead packet replay for all ten heats (page '+str(page+1)+'). Gray region: final 60 s beyond the primary common-source support; it is retained in extended-domain evaluation. Initial 59-frame warmup has no prediction.',curvepaths[page*5:page*5+5])
    # Selected contributions and failures.
    for gas in ['co','co2']:
        z=comp[(comp.gas==gas)&(comp.horizon_s==0)&comp.candidate.isin(['time','process','pure','final'])].copy();z.to_csv(F/'tables'/('plot_perheat_'+gas+'.csv'),index=False)
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.8),layout='constrained')
    for ax,gas in zip(axs,['co','co2']):
        for task in colors:
            z=comp[(comp.gas==gas)&(comp.horizon_s==0)&(comp.candidate==task)].set_index('outer').loc[d.heats];ax.plot(range(1,11),z.rmse,'o-',lw=1,ms=3,color=colors[task],label=task.capitalize())
        ax.set(title=gas.upper(),xlabel='Held-out heat index',ylabel='RMSE (m3/s)',xticks=range(1,11));ax.grid(alpha=.2)
    axs[0].legend(ncol=2);save(fig,'05_heat_stability','Ten held-out heats receive equal weight. Pure optical failures remain visible. IDs map to heat_index.csv.',[F/'tables/plot_perheat_co.csv',F/'tables/plot_perheat_co2.csv'])
    ab=pd.read_csv(F/'tables/ablation_macro.csv');rob=pd.read_csv(F/'tables/robustness_macro.csv');fig,axs=plt.subplots(2,2,figsize=(7.2,6.2),layout='constrained')
    pairs=[('pure_history_full42','pure_history_removed42','Optical history'),('process_mlp_full42','process_mlp_no_flow42','Process MLP'),('process_lgbm_full','process_lgbm_no_flow','Process LGBM'),('process_ridge_full','process_ridge_no_flow','Process Ridge')]
    for col,gas in enumerate(['co','co2']):
        for i,(a,b,label) in enumerate(pairs):
            va=ab[(ab.gas==gas)&(ab.horizon_s==0)&(ab.candidate==a)].macro_rmse.iloc[0];vb=ab[(ab.gas==gas)&(ab.horizon_s==0)&(ab.candidate==b)].macro_rmse.iloc[0];axs[0,col].plot([i,i],[va,vb],color='#999');axs[0,col].scatter(i,va,color='#008d83',label='Full' if i==0 else None);axs[0,col].scatter(i,vb,color='#b6664b',marker='x',label='Removed' if i==0 else None)
        axs[0,col].set(xticks=range(4),xticklabels=['History','MLP flow','LGBM flow','Ridge flow'],title=gas.upper(),ylabel='RMSE (m3/s)');axs[0,col].tick_params(axis='x',rotation=20)
        cases=['control','channel_dropout_0.05pct','band_gap_10channels','noise_0.5pct','brightness_drift_5pct','frame_dropout_1pct']
        for task in ['pure','final','compatible_global','equal_experts']:
            a=rob[(rob.gas==gas)&(rob.horizon_s==0)&(rob.candidate==task)].set_index('stress').loc[cases];axs[1,col].plot(range(6),a.macro_rmse,'o-',ms=3,label=task.replace('_',' '))
        axs[1,col].set(xticks=range(6),xticklabels=['Control','Channel','Band gap','Noise','Drift','Frames'],xlabel='Synthetic stress',ylabel='RMSE (m3/s)');axs[1,col].tick_params(axis='x',rotation=25)
    axs[0,0].legend();axs[1,0].legend(fontsize=7);save(fig,'06_ablation_robustness','Matched seed42 input ablations and fixed-checkpoint synthetic stresses, zero lead. No final model re-selection. Stress amplitudes are registered diagnostics, not calibrated fault rates. Full per-heat values and all leads accompany the figure.',[F/'tables/ablation_macro.csv',F/'tables/robustness_macro.csv'])
    lat=pd.read_csv(F/'tables/replay_latency.csv');fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained');axs[0].hist(lat.seconds*1000,bins=45,color='#008d83');axs[0].set(xlabel='Packet processing (ms)',ylabel='Count',title='Batch-one, all ten heats');axs[1].boxplot([z.seconds*1000 for _,z in lat.groupby('heat',sort=False)],tick_labels=range(1,11),showfliers=False);axs[1].set(xlabel='Heat index',ylabel='Processing (ms)',title='Preprocessing + transfers + inference');save(fig,'07_replay_latency','Local accelerated replay. Each packet predicts pure/final/time/process tasks at all three leads; kernel warmup and checkpoint loading are reported separately. GPU synchronization is inside the timer. This measures software latency, not sensor or plant integration.',[F/'tables/replay_latency.csv',F/'tables/realtime_summary.csv'])
    # Actual full-ten future-use architecture, not illustrative CNN-TCN.
    fig,ax=plt.subplots(figsize=(7.2,3.9));ax.set_xlim(0,10);ax.set_ylim(0,6);ax.axis('off')
    def box(x,y,w,h,text,color):ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06',facecolor=color,edgecolor='#527086'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
    def arrow(x,y,xx,yy):ax.annotate('',(xx,yy),(x,y),arrowprops=dict(arrowstyle='->',color='#647782'))
    box(.1,4.7,4.2,.8,'Current 2047-channel spectrum\nSame-frame shape + brightness','#eaf0fa');box(5.3,4.7,4.5,.8,'Elapsed time + raw oxygen counter\nCausal 2 s / 10 s counter differences','#eaf0fa');box(2.3,3.1,5.3,.9,'Main future-use model: XGBoost fusion\nSix heads: CO / CO2 at 0, 15, 30 s','#dfefec');arrow(2.2,4.7,4.3,4.0);arrow(7.5,4.7,5.8,4.0);box(.1,1.3,4.3,1.,'Independent optical reference\nCO: 20-frame GRU\nCO2: wavelength FFT + MLP','#edf0fa');arrow(1.6,4.7,1.6,2.3);box(5.4,1.3,4.4,1.,'Ten-source expert collections\nRidge / ExtraTrees / LightGBM\nRouting + convex stacking saved','#edf4ee');box(2.5,.05,5,.6,'Fixed checkpoints; past-only packet inference','#f1f1f1');arrow(5,3.1,5,.65)
    save(fig,'08_actual_deployment_architecture','Actual full-ten future-use fit selected by training OOF scores: main XGBoost fusion, separate optical GRU/FFT-MLP references and saved ten-source expert collections. Expert collections are available controls; they are not claimed as the selected deployment winner. This full-ten fit is separate from strict nested generalization results.',[F/'tables/deployment_training_selection.csv',F/'models/full10_plan.json'])
    dump(F/'audit/figure_fonts.json',fontaudit);dump(F/'audit/figure_index.json',index)
    (F/'figures/captions.md').write_text('\n\n'.join('**'+r['name']+'**\n\n'+r['caption'] for r in index)+'\n')
    allpaths=sorted(set(p for r in index for p in r['data']));dump(F/'audit/plot_data_manifest.json',[dict(path=p,sha256=sha256(p),bytes=Path(p).stat().st_size,external_cache=str(RAW) in p) for p in allpaths]);print('Figures',len(index),'complete')
if __name__=='__main__':run()
