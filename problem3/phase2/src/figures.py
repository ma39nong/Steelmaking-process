"""Phase 2 figures: macro summaries plus every held-out heat, with vector marks."""
import importlib.util,json,subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from problem3.src.io import frozen_path,sha256
from .common import P2,CFG,dump
from .data import Data
F=P2/'figures';R=P2/'results'
FAMS=['T','F0','F1_equal','F1_prior','F2','F3_single','F3_joint'];LABELS=['Time','F0','F1-E','F1-P','F2','F3-S','F3-J']
COLORS=['#777777','#516DA3','#6C9860','#3E807F','#A5743F','#A36072','#775E9C']
manifest=[]

def save(fig,name,source):
    for ax in fig.axes:
        for c in ax.collections:
            c.set_rasterized(False)
            if type(c).__name__=='QuadMesh':c.set_edgecolor('face');c.set_linewidth(.1)
    for ext in ['png','svg','pdf']:
        kw={'dpi':320} if ext=='png' else {'metadata':{'Date':None}} if ext=='svg' else {'metadata':{'CreationDate':None}}
        fig.savefig(F/f'{name}.{ext}',facecolor='white',**kw)
    svg=F/f'{name}.svg';svg.write_text('\n'.join(l.rstrip() for l in svg.read_text().splitlines())+'\n')
    ff=subprocess.check_output(['pdffonts',str(F/f'{name}.pdf')],text=True)
    for line in ff.splitlines()[2:]:
        if 'TimesNewRoman' not in line or line.split()[-5]!='yes':raise ValueError(ff)
    (F/f'{name}_fonts.txt').write_text(ff);manifest.append(dict(id=name,source=source,width_inches=fig.get_figwidth(),height_inches=fig.get_figheight(),fonts_embedded=True));plt.close(fig)

def clean(ax):ax.grid(alpha=.16,lw=.5);ax.spines[['top','right']].set_visible(False)
def ci(v,seed=3201):
    v=np.asarray(v);rng=np.random.default_rng(seed);b=v[rng.integers(0,len(v),(2000,len(v)))].mean(1);return np.quantile(b,[.025,.975])

def run():
    manifest.clear();F.mkdir(exist_ok=True);spec=importlib.util.spec_from_file_location('q2_fonts',frozen_path('q2','problem2/src/figure_fonts.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);font=mod.configure();font['source']='frozen Q2 figure_fonts.py';font['source_sha256']=sha256(frozen_path('q2','problem2/src/figure_fonts.py'));dump(F/'font_audit.json',font)
    plt.rcParams.update({'savefig.bbox':'tight','svg.hashsalt':'problem3-phase2','axes.titlepad':8,'axes.spines.top':False,'axes.spines.right':False})
    data=Data();df=pd.read_csv(R/'outer_metrics.csv');heats=list(df.outer_test.unique());plot=[]
    # Feature comparison: all ten heats visible, with macro mean and heat bootstrap.
    f,axs=plt.subplots(1,2,figsize=(7.2,3.5),layout='constrained')
    for g,(gas,ax) in enumerate(zip(['co','co2'],axs)):
        z=df[(df.stage=='B')&(df.horizon_s==0)&(df.gas==gas)]
        for j,fam in enumerate(FAMS):
            v=z[z.family==fam].set_index('outer_test').loc[heats].nrmse.to_numpy();offset=np.linspace(-.16,.16,len(v));ax.scatter(j+offset,v,s=12,color=COLORS[j],alpha=.65,linewidths=0)
            lo,hi=ci(v);ax.errorbar(j,v.mean(),yerr=[[v.mean()-lo],[hi-v.mean()]],marker='D',ms=4,color='black',capsize=2,lw=1)
            plot.extend(dict(figure='P201',gas=gas,family=fam,heat=h,value=float(a)) for h,a in zip(heats,v))
        ax.set_title(f'({chr(97+g)}) {gas.upper()}: current spectra, zero lead');ax.set_xticks(range(7),LABELS,rotation=35,ha='right');ax.set_ylabel('NRMSE (training-heat scale)');clean(ax)
    save(f,'P201_feature_comparison','outer_metrics.csv; B at zero lead; dots=ten heats, diamond=macro mean, whisker=heat bootstrap 95% interval')
    # Joint lead / feature evidence; no single outer winner is selected for these curves.
    f,axs=plt.subplots(2,2,figsize=(7.2,6.0),layout='constrained');gains=[]
    for gas in ['co','co2']:
        for fam in FAMS[1:]:
            for tau in CFG['horizons_s']:
                z=df[(df.stage=='B')&(df.gas==gas)&(df.family==fam)&(df.horizon_s==tau)];gains.append(z.gain_percent.mean())
    bound=max(10,max(abs(np.array(gains))));norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound)
    for col,gas in enumerate(['co','co2']):
        ax=axs[0,col];matrix=np.array([[df[(df.stage=='B')&(df.gas==gas)&(df.family==fam)&(df.horizon_s==tau)].gain_percent.mean() for tau in CFG['horizons_s']] for fam in FAMS[1:]])
        im=ax.pcolormesh(np.arange(10)-.5,np.arange(7)-.5,matrix,cmap='RdBu',norm=norm);ax.invert_yaxis();ax.set_xticks(range(9),CFG['horizons_s'],fontsize=7);ax.set_yticks(range(6),LABELS[1:]);ax.set_xlabel('Prediction lead (s)');ax.set_title(f'({chr(97+col)}) {gas.upper()}: gain vs. time')
        for i in range(6):
            for j in range(9):ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=6.5,color='white' if abs(matrix[i,j])>.65*bound else 'black')
        ax=axs[1,col]
        for i,fam in enumerate(FAMS):
            z=df[(df.stage=='B')&(df.gas==gas)&(df.family==fam)].groupby('horizon_s').rmse.mean().reindex(CFG['horizons_s']);ax.plot(z.index,z.values,color=COLORS[i],marker='o',ms=2.5,lw=1,label=LABELS[i]);plot.extend(dict(figure='P202',gas=gas,family=fam,heat='macro',value=float(v),horizon_s=int(t)) for t,v in z.items())
        ax.set(xlabel='Prediction lead (s)',ylabel='Macro RMSE (m3/s)');ax.set_title(f'({chr(99+col)}) {gas.upper()}: absolute error');clean(ax)
    f.colorbar(im,ax=axs[0,:].tolist(),label='Mean paired RMSE improvement (%)',fraction=.035,pad=.02)
    axs[1,0].legend(frameon=False,ncol=2,fontsize=7)
    save(f,'P202_feature_lead','outer_metrics.csv; all fixed single-frame families across nine leads; common source times; target-matched time baselines')
    f,axs=plt.subplots(2,2,figsize=(7.2,5.9),layout='constrained')
    hz=CFG['history_horizons_s'];windows=CFG['history_frames'];values=[]
    for gas in ['co','co2']:
        values.extend(df[(df.stage=='C')&(df.gas==gas)].groupby(['horizon_s','history']).gain_percent.mean().to_numpy())
    bound=max(10,max(abs(np.array(values))));norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound)
    for col,gas in enumerate(['co','co2']):
        matrix=np.array([[df[(df.stage=='C')&(df.gas==gas)&(df.horizon_s==t)&(df.history==L)].gain_percent.mean() for L in windows] for t in hz]);ax=axs[0,col]
        im=ax.pcolormesh(np.arange(7)-.5,np.arange(5)-.5,matrix,cmap='RdBu',norm=norm);ax.invert_yaxis();ax.set_xticks(range(6),windows);ax.set_yticks(range(4),hz);ax.set(xlabel='History (frames)',ylabel='Prediction lead (s)');ax.set_title(f'({chr(97+col)}) {gas.upper()}: gain vs. time')
        for i in range(4):
            for j in range(6):ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if abs(matrix[i,j])>.65*bound else 'black')
        ax=axs[1,col]
        for j,tau in enumerate(hz):
            z=df[(df.stage=='C')&(df.gas==gas)&(df.horizon_s==tau)].groupby('history').nrmse.mean().reindex(windows);ax.plot(z.index,z.values,marker='o',ms=3,lw=1,label=f'{tau} s')
            plot.extend(dict(figure='P203',gas=gas,family='training-selected low-dimensional',heat='macro',value=float(v),horizon_s=tau,history=int(L)) for L,v in z.items())
        ax.set_title(f'({chr(99+col)}) {gas.upper()}: history response');ax.set(xlabel='History (frames)',ylabel='Macro NRMSE');ax.set_xticks(windows);clean(ax)
    f.colorbar(im,ax=axs[0,:].tolist(),label='Mean paired RMSE improvement (%)',fraction=.035,pad=.02);axs[1,0].legend(frameon=False,ncol=2,fontsize=7)
    save(f,'P203_history','outer_metrics.csv C; low-dimensional family selected within each training fold; no outer winner search')
    f,axs=plt.subplots(1,2,figsize=(7.2,3.6),layout='constrained')
    for j,(gas,ax) in enumerate(zip(['co','co2'],axs)):
        z=df[(df.stage=='D')&(df.gas==gas)&(df.evaluation_label=='raw')];selected=z[z.family=='selected'].set_index('outer_test').loc[heats];plus=z[z.family=='time_plus'].set_index('outer_test').loc[heats]
        baseline=selected.baseline_rmse/selected.training_scale
        for h,k in zip(heats,range(10)):ax.plot([k,k,k],[baseline.loc[h],selected.loc[h,'nrmse'],plus.loc[h,'nrmse']],color='#C0C0C0',lw=.7,zorder=1)
        for vals,label,marker,color in [(baseline,'Time baseline','x','#777777'),(selected.nrmse,'Selected pure spectra','o','#176B87'),(plus.nrmse,'Time + spectra','s','#C56144')]:ax.scatter(range(10),vals,s=20,marker=marker,color=color,label=label,zorder=2)
        ax.set_title(f'({chr(97+j)}) {gas.upper()}: held-out heats');ax.set_xticks(range(10),[h[2:] for h in heats],rotation=60,fontsize=7);ax.set_ylabel('NRMSE at training-selected lead');clean(ax)
    axs[0].legend(frameon=False,fontsize=7,loc='upper left');save(f,'P204_heat_stability','outer_metrics.csv D raw targets; per-heat train-selected tasks, baseline always target-matched')
    f,axs=plt.subplots(2,2,figsize=(7.2,5.5),layout='constrained');reps=[]
    for col,gas in enumerate(['co','co2']):
        z=df[(df.stage=='D')&(df.gas==gas)&(df.family=='selected')&(df.evaluation_label=='raw')].set_index('outer_test');median=z.nrmse.median();mid=(z.nrmse-median).abs().idxmin();worst=z.nrmse.idxmax();g=['co','co2'].index(gas)
        for row,(h,role) in enumerate([(mid,'Median case'),(worst,'Worst case')]):
            a=np.load(R/f'{h}_predictions.npz');policy=json.loads(str(a['policy_json']))[gas];k=CFG['horizons_s'].index(policy['horizon_s']);t=a['source_time']+policy['horizon_s'];ax=axs[row,col];ax.plot(t,data.y(h,k)[:,g],color='#252525',lw=1,label='Observed');ax.plot(t,a['fixed_prediction'][0,k,:,g],color='#8A8A8A',ls='--',lw=.9,label='Time');ax.plot(t,a[gas+'_selected'],color='#176B87',lw=.9,label='Pure spectra');ax.plot(t,a[gas+'_time_plus'],color='#C56144',lw=.8,label='Time + spectra')
            ax.set_title(f'({chr(97+row*2+col)}) {gas.upper()} / {h} / {role}',fontsize=8.5);ax.set(xlabel='Measurement time (s)',ylabel='Gas flow (m3/s)');ax.text(.98,.05,f"Lead {policy['horizon_s']} s; history {policy['history']}",transform=ax.transAxes,ha='right',va='bottom',fontsize=7);clean(ax);reps.append(dict(gas=gas,heat=h,case=role,lead_s=policy['horizon_s'],history=policy['history']))
    axs[0,0].legend(frameon=False,ncol=2,fontsize=6.8,loc='upper left');save(f,'P205_prediction_curves','per-heat prediction NPZ + fingerprint-locked external gas observations at target indices; median and worst pure-spectrum NRMSE cases chosen only for display; no favorable-only selection');dump(F/'representative_cases.json',reps)
    a=np.load(R/'pls_contributions.npz');w=a['wavelength'];f,axs=plt.subplots(1,2,figsize=(7.2,3.1),layout='constrained')
    for j,(gas,ax) in enumerate(zip(['co','co2'],axs)):
        for fam,color,label in [('F3_single','#176B87','Single-gas PLS'),('F3_joint','#C56144','Joint PLS')]:
            vals=np.array([a[f'{h}_{gas}_{fam}_beta'] for h in heats]);q=np.quantile(vals,[.25,.5,.75],axis=0);ax.plot(w,q[1],lw=.8,color=color,label=label);ax.fill_between(w,q[0],q[2],color=color,alpha=.18,lw=0)
        ax.axhline(0,c='gray',lw=.5);ax.set_title(f'({chr(97+j)}) {gas.upper()}: PLS coefficient stability');ax.set(xlabel='Wavelength (nm)',ylabel='Standardized coefficient');clean(ax)
    axs[0].legend(frameon=False,fontsize=7);save(f,'P206_pls_contribution','pls_contributions.npz; zero-lead coefficients of ten independently fitted training folds; median/IQR; not causal elemental identification')
    dump(F/'index.json',manifest)
    # Common plot-source table, retaining raw heat-level inputs in outer_metrics.csv.
    pd.DataFrame(plot).to_csv(F/'plot_data.csv',index=False)
    from PIL import Image,ImageDraw,ImageFont
    contact=Image.new('RGB',(2820,2320),'#E8ECEE');label_font=ImageFont.truetype(font['fonts'][0]['file'],22)
    for i,r in enumerate(manifest):
        image=Image.open(F/f"{r['id']}.png").convert('RGB');image.thumbnail((900,1100));tile=Image.new('RGB',(940,1160),'#E8ECEE');tile.paste(image,((940-image.width)//2,35));ImageDraw.Draw(tile).text((20,7),r['id'],font=label_font,fill='black');contact.paste(tile,((i%3)*940,(i//3)*1160))
    contact.save(F/'layout_preview.png')

if __name__=='__main__':run()
