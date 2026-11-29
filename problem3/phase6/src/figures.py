"""Focused scientific diagnostics; all plotted values are retained in CSV."""
import importlib.util,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from .common import *
from problem3.src.io import frozen_path
spec=importlib.util.spec_from_file_location('phase6fonts',frozen_path('q2','problem2/src/figure_fonts.py'));font=importlib.util.module_from_spec(spec);spec.loader.exec_module(font);FONT=font.configure()
import matplotlib.pyplot as plt
F=P/'figures';index=[]
def save(fig,name,caption,paths):
    for suffix in ['png','svg','pdf']:
        path=F/(name+'.'+suffix);fig.savefig(path,dpi=220,bbox_inches='tight')
        if suffix=='svg':path.write_text('\n'.join(s.rstrip() for s in path.read_text().splitlines())+'\n')
    plt.close(fig);fonts=subprocess.check_output(['pdffonts',str(F/(name+'.pdf'))],text=True);assert 'TimesNewRoman' in fonts and ' yes ' in fonts;index.append(dict(name=name,caption=caption,data=[str(p) for p in paths],pdf_fonts=fonts))
def run():
    d=Data();transfer=pd.read_csv(P/'results/transfer_diagnostics.csv');z=transfer[transfer.horizon_s.eq(0)];heatlabels=range(1,11);fig,axs=plt.subplots(2,2,figsize=(7.2,6.5),layout='constrained')
    for row,scenario in enumerate(['spectral','fusion']):
        for col,gas in enumerate(GASES):
            s=z[(z.scenario==scenario)&(z.gas==gas)].groupby(['source','target']).target_nrmse.mean();a=np.full((10,10),np.nan)
            for (source,target),v in s.items():a[d.heats.index(source),d.heats.index(target)]=v
            ax=axs[row,col];im=ax.imshow(a,vmin=0,vmax=2 if gas=='co' else 3.5,cmap='Blues');ax.axvline(3.5,color='#b56e38',lw=1);ax.axhline(3.5,color='#b56e38',lw=1);ax.set(title=scenario.capitalize()+' / '+gas.upper(),xticks=range(10),yticks=range(10),xticklabels=heatlabels,yticklabels=heatlabels,xlabel='Target heat',ylabel='Source heat');fig.colorbar(im,ax=ax,label='RMSE / target SD',shrink=.8)
    save(fig,'01_target_scaled_migration','Zero-lead transfer, equal average of three fixed model families. Target SD is an evaluation scale only. Diagonal is omitted; lines separate the two original wavelength-grid groups. Family-specific and other-lead values remain in transfer_diagnostics.csv.',[P/'results/transfer_diagnostics.csv'])
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.7),layout='constrained')
    for ax,gas in zip(axs,GASES):
        s=z[z.gas==gas];incoming=s.groupby(['target','scenario'])[['target_nrmse','target_time_nrmse']].mean()
        for i,h in enumerate(d.heats):
            q=incoming.loc[h];x=q.loc['spectral','target_time_nrmse'];a=q.loc['spectral','target_nrmse'];b=q.loc['fusion','target_nrmse'];ax.plot([x,x],[a,b],color='#aaa',lw=.8);ax.scatter(x,a,color='#5878ab',marker='o',s=20,label='Spectral' if i==0 else None);ax.scatter(x,b,color='#00968b',marker='^',s=25,label='Fusion' if i==0 else None);ax.annotate(str(i+1),(x,b),xytext=([(4,4),(-9,-7),(4,2),(4,-8),(4,4),(4,5),(-10,4),(4,-7),(-8,-9),(5,6)][i]),textcoords='offset points',fontsize=7)
        ax.set(title=gas.upper(),xlabel='Target time-baseline RMSE / target SD',ylabel='Mean incoming RMSE / target SD');ax.grid(alpha=.2)
    axs[0].legend();save(fig,'02_target_difficulty','Target difficulty separates baseline predictability (x) from incoming-model mismatch (y). Each point aggregates nine sources and three families; labels follow sorted heat IDs1-10. Heat5 is 6C02057; it has a distinctive CO2 response to fusion. Baseline uses the other nine heats, source experts use one heat.',[P/'results/transfer_diagnostics.csv'])
    profile=pd.read_csv(P/'results/spectral_profiles.csv');component=pd.read_csv(P/'results/spectral_components.csv');fig,axs=plt.subplots(2,2,figsize=(7.2,5.8),layout='constrained')
    for h in d.heats:
        q=profile[profile.heat==h];color='#5377a8' if h.startswith('6B') else '#c48b47';axs[0,0].plot(q.wavelength_nm,q.raw_mean,color=color,lw=.7,alpha=.65);axs[0,1].plot(q.wavelength_nm,q.relative_shape_mean,color=color,lw=.7,alpha=.65)
    handles=[plt.Line2D([0],[0],color='#5377a8',label='6B grid'),plt.Line2D([0],[0],color='#c48b47',label='6C grid')];axs[0,0].legend(handles=handles,fontsize=7)
    axs[0,0].set(title='Absolute spectral profiles',xlabel='Wavelength (nm)',ylabel='Mean intensity (counts)');axs[0,1].set(title='Frame-normalized spectral profiles',xlabel='Wavelength (nm)',ylabel='Relative intensity')
    for size in [31,61,121]:
        s=component[component.opening_channels.eq(size)].set_index('heat').loc[d.heats];axs[1,0].plot(heatlabels,100*s.peak_energy_fraction_mean,'o-',ms=3,label=str(size)+' channels')
    axs[1,0].set(title='Positive local-structure fraction',xlabel='Heat index',ylabel='Fraction of spectral integral (%)',xticks=heatlabels);axs[1,0].legend(fontsize=7)
    v=pd.read_csv(P/'results/spectral_between_heat_fraction.csv');names=['raw64','brightness','shape64','background_shape64','peak_share64','peak_background_ratio64'];labels=['Raw','Brightness','Shape','Background','Peak share','Peak/background'];axs[1,1].boxplot([v[v.representation.eq(n)].between_fraction for n in names],tick_labels=labels,showfliers=False);axs[1,1].tick_params(axis='x',rotation=30);axs[1,1].set(title='Between-heat variance fraction',ylabel='Fold-specific fraction')
    save(fig,'03_spectral_structure','Blue:6B native grid; orange:6C native grid. Profiles use the same common physical grid. Local structure is the positive residual from a fixed same-frame spatial opening/smoothing envelope; it has no elemental attribution. Lower-right statistics use nine training heats in each fold.',[P/'results/spectral_profiles.csv',P/'results/spectral_components.csv',P/'results/spectral_between_heat_fraction.csv'])
    grid=pd.read_csv(P/'results/grid_additive_diagnosis.csv');grid=grid[grid.horizon_s.eq(0)];fig,axs=plt.subplots(1,2,figsize=(7.2,3.7),layout='constrained')
    for ax,scenario in zip(axs,['spectral','fusion']):
        q=grid[grid.scenario.eq(scenario)].sort_values(['family','gas']);x=np.arange(6);ax.bar(x,q.additive_r2,color='#7e9cba',label='Source + target');ax.bar(x,q.extra_r2_grid,bottom=q.additive_r2,color='#c38d4d',label='Grid-group interaction');ax.set(xticks=x,xticklabels=[r.family+'\n'+r.gas.upper() for r in q.itertuples()],ylim=(0,1),ylabel='Explained log-error variance',title=scenario.capitalize());ax.tick_params(axis='x',labelsize=7)
    axs[0].legend(fontsize=7);save(fig,'04_pair_effect_decomposition','Descriptive fixed-effect decomposition of90 directed edges per task. The extra term indicates whether source and target belong to different native-grid groups. It identifies a pair structure associated with error; acquisition and operating-condition causes remain bundled. This is not prediction-model training.',[P/'results/grid_additive_diagnosis.csv'])
    desc=pd.read_csv(P/'results/pair_distribution_descriptors.csv');ss=pd.read_csv(P/'results/spectral_stability_summary.csv');names=['raw64','brightness','shape64','background_shape64','peak_share64','peak_background_ratio64'];labels=['Raw','Brightness','Shape','Background','Peak share','Peak/background'];fig,axs=plt.subplots(1,2,figsize=(7.2,4.0),layout='constrained');axs[0].boxplot([desc[n+'_state_matching_mse_ratio'] for n in names],tick_labels=labels,showfliers=False);axs[0].axhline(1,color='#777',ls='--',lw=.8);axs[0].set(title='Source-state matched spectra',ylabel='Matched / unmatched spectral MSE');axs[0].tick_params(axis='x',rotation=35)
    for i,gas in enumerate(GASES):
        q=ss[ss.gas.eq(gas)].groupby('representation')[['selected_features','heldout_sign_consistent']].sum().loc[names];ratio=q.heldout_sign_consistent/np.maximum(q.selected_features,1);axs[1].bar(np.arange(6)+(i-.5)*.35,ratio,width=.35,label=gas.upper())
        for j,r in enumerate(q.itertuples()):axs[1].text(j+(i-.5)*.35,ratio.iloc[j]+.02,str(int(r.heldout_sign_consistent))+'/'+str(int(r.selected_features)),ha='center',fontsize=6.5)
    axs[1].set(title='Train-selected association transfer',ylabel='Held-out sign agreement',xticks=range(6),xticklabels=labels,ylim=(0,1.1));axs[1].tick_params(axis='x',rotation=35);axs[1].legend();save(fig,'05_state_matching_and_feature_stability','Left:90 directed pairs, source-only scaling and nearest current time/oxygen state. Values below1 show smaller spectral mismatch after matching. Right:at most5 train-stable features per representation/gas/fold, tested against held-out process residuals; labels show feature-fold counts, not independent samples.0/0 means no eligible selection.',[P/'results/pair_distribution_descriptors.csv',P/'results/spectral_stability_summary.csv'])
    from PIL import Image,ImageDraw,ImageFont
    preview=Image.new('RGB',(1800,1500),'white');draw=ImageDraw.Draw(preview);label_font=ImageFont.truetype(FONT['fonts'][0]['file'],20)
    for i,item in enumerate(index):
        pic=Image.open(F/(item['name']+'.png')).convert('RGB');pic.thumbnail((590,700));xx=(i%3)*600+(600-pic.width)//2;yy=(i//3)*750+35;preview.paste(pic,(xx,yy));draw.text(((i%3)*600+5,(i//3)*750+5),item['name'],font=label_font,fill='black')
    preview.save(F/'layout_preview.png')
    dump(P/'audit/figure_fonts.json',FONT);dump(P/'audit/figure_index.json',index);(F/'captions.md').write_text('\n\n'.join('**'+r['name']+'**\n\n'+r['caption'] for r in index)+'\n');dump(P/'audit/plot_data_manifest.json',[dict(path=str(p),sha256=sha256(p)) for p in sorted({Path(p) for r in index for p in r['data']})]);print('Phase6 figures',len(index))
if __name__=='__main__':run()
