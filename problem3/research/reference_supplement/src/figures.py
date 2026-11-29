"""Scientific figures from inherited numerical outputs and actual temporal contracts."""
import importlib.util,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .common import ROOT,P,sha,dump

def configure():
    spec=importlib.util.spec_from_file_location('q2_shared_font',Path.home()/'.cache/apmcm-b/frozen/q2/problem2/src/figure_fonts.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);audit=module.configure()
    plt.rcParams.update({'font.cursive':['Times New Roman'],'mathtext.cal':'Times New Roman','mathtext.sf':'Times New Roman','mathtext.tt':'Times New Roman','svg.hashsalt':'q3-reference-supplement','axes.spines.top':False,'axes.spines.right':False})
    return audit

def save(fig,name,font_audit):
    folder=P/'figures';folder.mkdir(exist_ok=True)
    for ext in ['png','svg','pdf']:fig.savefig(folder/(name+'.'+ext),dpi=300,facecolor='white')
    svg=folder/(name+'.svg');svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    info=subprocess.check_output(['pdffonts',str(folder/(name+'.pdf'))],text=True)
    (folder/(name+'_fonts.txt')).write_text(info)
    for line in info.splitlines()[2:]:
        fields=line.split()
        assert 'TimesNewRoman' in fields[0],line
        assert fields[-5]=='yes',line
    # One actual-width preview per figure, never a duplicate style/archive.
    fig.savefig(folder/(name+'_preview.png'),dpi=140,facecolor='white')
    plt.close(fig)
    return dict(name=name,font_audit=font_audit,exports={ext:sha(folder/(name+'.'+ext)) for ext in ['png','svg','pdf']},pdf_fonts=info)

def vip_figure(font):
    df=pd.read_csv(P/'tables/vip_summary.csv');fig,axes=plt.subplots(2,2,figsize=(7.2,4.5),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    colors=['#245c92','#16867c']
    for k,(gas,label) in enumerate([('co','CO'),('co2','CO$_2$')]):
        z=df[df.gas==gas];x=z.wavelength_nm.to_numpy();a=axes[0,k];color=colors[k]
        a.fill_between(x,z.vip_q25,z.vip_q75,color=color,alpha=.2,label='Training-fold IQR')
        a.plot(x,z.vip_median,color=color,lw=.9,label='Training-fold median');a.axhline(1,color='#555555',ls='--',lw=.7,label='VIP = 1 reference')
        a.set_title(f'({chr(97+k)}) {label}: wavelength contribution',pad=8);a.set_ylabel('VIP');a.set_ylim(bottom=0)
        if k==0:a.legend(frameon=False,fontsize=7,loc='upper right')
        b=axes[1,k];b.fill_between(x,0,z.fold_count_gt1,step='mid',color=color,alpha=.7)
        b.axhline(8,color='#555555',ls='--',lw=.7);b.set_title(f'({chr(99+k)}) {label}: recurrence across folds',pad=8)
        b.set_ylim(0,10.5);b.set_yticks([0,5,8,10]);b.set_ylabel('Folds with VIP > 1');b.set_xlabel('Wavelength (nm)')
        for ax in [a,b]:ax.set_xlim(x.min(),x.max());ax.set_xticks([350,500,650,800,1000]);ax.grid(axis='y',alpha=.18)
    fig.subplots_adjust(left=.075,right=.985,top=.92,bottom=.11,hspace=.50,wspace=.25)
    return save(fig,'vip_wavelength_contribution',font)

def temporal_data():
    from problem3.continuous.src.common import HORIZONS
    from problem3.phase2.src.common import CFG
    from problem3.phase3.src.assemble import pool
    from problem3.phase4.src.ensembles import CONFIGS,STRATEGIES
    # pool() reads completion flags/configurations only; it performs no fitting.
    _,_,nn,pools=pool()
    meta=json.loads((ROOT/'problem3/research/cache/continuous/data_current.json').read_text())
    identities=pd.read_csv(ROOT/'problem3/phase8/tables/review_final_strategy_identity.csv')
    choices=pd.read_csv(ROOT/'problem3/phase5/results/choices.csv');final=choices[choices.task=='final']
    keys=['outer','gas','horizon_s','chosen']
    assert identities[keys].reset_index(drop=True).equals(final[keys].reset_index(drop=True))
    counts=final.groupby(['horizon_s','gas','chosen']).size().reset_index(name='folds')
    counts.to_csv(P/'tables/final_branch_counts.csv',index=False)
    support=[]
    for record in meta['heats']:
        h=record['heat'];a=np.load(Path(meta['folder'])/(h+'.npz'));idx=a['idx'];t=a['time_axis']
        assert np.array_equal(idx,np.arange(max(CFG['history_frames'])-1,len(t)-int(max(CFG['horizons_s'])/CFG['sampling_s'])))
        for j,lead in enumerate(HORIZONS):
            q2=np.load(ROOT/f'problem2/final/data/{h}_q2_processed.npz')
            assert np.array_equal(a['y'][:,2*j],q2['co_raw'][idx+int(lead/.5)])
            assert np.array_equal(a['y'][:,2*j+1],q2['co2_raw'][idx+int(lead/.5)])
        support.append(dict(heat=h,frames=len(t),valid_samples=len(idx),first_source_s=float(t[idx[0]]),last_source_s=float(t[idx[-1]]),first_source_index=int(idx[0]),last_source_index=int(idx[-1]),last_target_s=float(t[idx[-1]+int(max(HORIZONS)/.5)])))
    pd.DataFrame(support).to_csv(P/'tables/temporal_support.csv',index=False)
    sourcepaths=['problem3/continuous/src/data.py','problem3/phase2/src/features.py','problem3/phase2/configs/protocol.json','problem3/phase3/configs/neural_candidates.json','problem3/phase3/configs/policy_groups.json','problem3/phase4/src/ensembles.py','problem3/phase5/src/select.py','problem3/phase5/src/runtime.py','problem3/phase8/tables/review_target_time_mapping.csv','problem3/phase8/tables/review_final_strategy_identity.csv','problem3/phase8/tables/review_q2_prior_choices.csv','problem3/research/cache/continuous/data_current.json']
    result=dict(sampling_s=CFG['sampling_s'],horizons_s=HORIZONS,common_history_frames=max(CFG['history_frames']),common_reserved_future_s=max(CFG['horizons_s']),optical_hist5_span_s=(5-1)*CFG['sampling_s'],optical_hist20_span_s=(20-1)*CFG['sampling_s'],common_history_span_s=(max(CFG['history_frames'])-1)*CFG['sampling_s'],process_difference_frames=[4,20],process_difference_span_s=[2,10],selected_neural_history={k:v.get('history',1) for k,v in nn.items()},support=support,final_counts=counts.to_dict('records'),global_pool=pools['best'],expert_configs=CONFIGS,expert_strategies=STRATEGIES,sources={s:sha(ROOT/s) for s in sourcepaths},q2_shift_applied=False)
    dump(P/'audit/temporal_mapping_sources.json',result);return result

def temporal_figure(font):
    d=temporal_data();fig=plt.figure(figsize=(7.2,7.6));gs=fig.add_gridspec(3,1,height_ratios=[2.2,3.45,1.3],left=.045,right=.97,top=.95,bottom=.035,hspace=.37)
    blue='#245c92';green='#16867c';orange='#b66c26';gray='#555b66'
    a=fig.add_subplot(gs[0]);a.set_title('(a) Observations stop at t; targets use the original observation clock',pad=10)
    a.set_xlim(-39,34);a.set_ylim(.2,5.6);a.set_yticks([]);a.set_xticks([-30,-15,0,15,30]);a.set_xticklabels(['t - 30','t - 15','t','t + 15','t + 30']);a.set_xlabel('Time (s); sampling interval 0.5 s',labelpad=3)
    a.axvspan(0,34,color='#f6f6f6');a.axvline(0,color=gray,ls='--',lw=1)
    histories=[(d['common_history_frames'],d['common_history_span_s'],4.7,'60 frames: common warm-up / support',.25),(20,d['optical_hist20_span_s'],3.8,'20 frames: ET fusion / temporal input',.5),(5,d['optical_hist5_span_s'],2.9,'5 frames: hist5 optical statistics',.9)]
    for frames,span,y,label,alpha in histories:
        a.plot([-span,0],[y,y],color=blue,lw=5,alpha=alpha,solid_capstyle='butt');a.plot(0,y,'o',color=blue,ms=3);a.text(-37,y,label,fontsize=7.6,va='bottom',bbox=dict(facecolor='white',edgecolor='none',alpha=.87,pad=.5))
    a.annotate('Current optical frame S(t)',xy=(0,2.9),xytext=(6,3.05),fontsize=7.7,color=blue,arrowprops=dict(arrowstyle='-',color=blue,lw=.7))
    a.plot([-10,0],[1.9,1.9],color=orange,lw=2);a.plot([-2,0],[1.9,1.9],color=orange,lw=5);a.plot(0,1.9,'o',color=orange,ms=4)
    a.text(-37,2.05,'Process: time, raw oxygen counter; left 2 / 10 s differences',fontsize=7.6,color=orange)
    for lead in d['horizons_s']:
        a.plot(lead,.85,'s',ms=5,color=green)
    a.plot([0,max(d['horizons_s'])],[.85,.85],color=green,lw=.9)
    a.text(-37,.85,'CO / CO$_2$ targets',va='center',fontsize=8,color=green);a.text(15,1.12,'h = 0, 15, 30 s',ha='center',fontsize=8,color=green)
    for side in ['left','right','top']:a.spines[side].set_visible(False)
    b=fig.add_subplot(gs[1]);b.set_xlim(0,1);b.set_ylim(0,1);b.axis('off');b.set_title('(b) Input-specific predictors and training-only Final selection',pad=10)
    def box(x,y,w,h,text,color,fill='#ffffff',size=8):
        b.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.012',linewidth=.9,edgecolor=color,facecolor=fill));b.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color='#222222')
    def arrow(p,q,color=gray):b.annotate('',xy=q,xytext=p,arrowprops=dict(arrowstyle='->',lw=.9,color=color))
    box(.015,.64,.285,.30,'Optical comparison\n66-D shape / 33-D FFT\nCurrent / left history\nGRU / MLP / TCN',blue,'#f1f6fb')
    box(.35,.64,.285,.30,'Process candidates\n7-D p(t): time + oxygen\n+ causal differences\nProcess-MLP / LightGBM',orange,'#fcf6ef')
    box(.69,.64,.295,.30,'Fusion: 73-D current / 271-D hist20\nGlobal: XGBoost / ExtraTrees\nExperts: Ridge / ET / LightGBM\nEach input also includes p(t)',green,'#eff8f6',7.8)
    box(.35,.36,.285,.17,'Global branch G\nCandidates fitted on training heats',gray,size=7.6)
    box(.69,.36,.295,.17,'Expert branch E\nEqual / grouped / adaptive / blend',green,size=7.6)
    arrow((.49,.64),(.49,.53),orange);arrow((.83,.64),(.63,.50),green);arrow((.90,.64),(.90,.53),green)
    box(.35,.10,.635,.16,'Final: choose E only if J(E) < J(G), otherwise G\nIndependent CO / CO$_2$ and h decisions; inner whole-heat NRMSE',gray,'#f6f6f7',8)
    arrow((.49,.36),(.49,.26));arrow((.84,.36),(.84,.26),green)
    box(.015,.10,.285,.22,'Pure-optical strategy\nSeparately selected and reported\nNot forced into Final',blue,'#f1f6fb',7.8);arrow((.155,.64),(.155,.32),blue)
    b.text(.67,.015,'Output: predicted observed flow at t + h (m$^3$/s)',ha='center',fontsize=8,color=gray)
    c=fig.add_subplot(gs[2]);c.set_xlim(0,1);c.set_ylim(0,1);c.axis('off');c.set_title('(c) Question 2 supplies a statistical reference layer',pad=9)
    c.add_patch(FancyBboxPatch((.025,.16),.95,.69,boxstyle='round,pad=.01',edgecolor='#9c9c9c',facecolor='#fafafa',linestyle='--',linewidth=.8))
    c.text(.5,.64,'Accepted local oxygen-to-gas lags: CO 13 windows; CO$_2$ 11 windows',ha='center',fontsize=8.2)
    c.text(.5,.40,'Training-heat median → candidate lead reference (Phase 2 Q2_prior)',ha='center',fontsize=8.2)
    c.text(.5,.21,'Final targets: source index + 2h; no Q2 lag shift or physical-delay substitution',ha='center',fontsize=7.7,color=gray)
    return save(fig,'temporal_mapping_figure',font)

def run():
    font=configure();out=[vip_figure(font),temporal_figure(font)]
    if (P/'tables/history_paired_gains.csv').exists():out.append(history_figure(font))
    dump(P/'audit/figure_manifest.json',out)

def history_figure(font):
    z=pd.read_csv(P/'tables/history_paired_gains.csv');fig,axes=plt.subplots(1,2,figsize=(7.2,3.6),sharey=True)
    colors=['#245c92','#b66c26','#16867c','#8a5989'];contrasts=['H1/H0','H2/H0','H3/H2','H3/H1'];names=['H1 / H0: optical increment','H2 / H0: process increment','H3 / H2: conditional optical','H3 / H1: conditional process']
    for ax,(gas,label) in zip(axes,[('co','CO'),('co2','CO$_2$')]):
        for k,(contrast,name,color) in enumerate(zip(contrasts,names,colors)):
            q=z[(z.gas==gas)&(z.comparison==contrast)].sort_values('horizon_s');y=q.paired_mean_gain_percent.to_numpy();lo=q.ci_low.to_numpy();hi=q.ci_high.to_numpy()
            ax.errorbar(q.horizon_s.to_numpy()+(k-1.5)*.9,y,yerr=np.array([y-lo,hi-y]),fmt=['o','s','^','D'][k]+'-',color=color,lw=.85,ms=3,capsize=2,label=name)
        ax.axhline(0,color='#444444',lw=.8,ls='--');ax.set_xticks([0,15,30]);ax.set_xlabel('Prediction lead (s)');ax.set_xlim(-4,34);ax.set_title(f'({"a" if gas=="co" else "b"}) {label}: retrospective increments',pad=10);ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Mean paired RMSE improvement (%)');axes[0].set_ylim(-28,20)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=7.5,bbox_to_anchor=(.53,.005))
    fig.subplots_adjust(left=.085,right=.985,top=.87,bottom=.30,wspace=.18)
    return save(fig,'historical_increment',font)

if __name__=='__main__':run()
