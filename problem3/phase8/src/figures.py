"""Paper figures from frozen evidence: six main figures and readable appendices."""
import importlib.util
import json
import os
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from .collect import BASE, P, dump, sha
from .plot_data import PlotData, HEATS, LOCAL
from problem3.src.io import frozen_path

spec = importlib.util.spec_from_file_location('paper_fonts', frozen_path('q2', 'problem2/src/figure_fonts.py'))
fonts = importlib.util.module_from_spec(spec); spec.loader.exec_module(fonts)
FONT_INFO = fonts.configure()
FONT_INFO['special_math_fallback'] = 'STIX reserved for special symbols; every exported PDF font face is checked as embedded Times New Roman'
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

mpl.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'axes.linewidth': .65, 'lines.linewidth': 1.1, 'savefig.dpi': 300,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.compression': 9,
    'svg.hashsalt': 'problem3-paper', 'axes.spines.top': False, 'axes.spines.right': False,
    'font.cursive': ['Times New Roman'], 'mathtext.cal': 'Times New Roman',
    'mathtext.sf': 'Times New Roman', 'mathtext.tt': 'Times New Roman'})
C = dict(observed='#222222', time='#858585', process='#C17D32', pure='#4D75A1',
         final='#168677', domain='#82699B', worse='#B4604B', grid='#DEDEDE')
GAS = {'co': 'CO', 'co2': r'CO$_2$'}
FLOW = r'Flow (m$^3$/s)'; ERROR = r'RMSE (m$^3$/s)'
OUT = P/'figures'


class Figures:
    def __init__(self):
        self.d = PlotData(); self.entries = []; self.font_checks = []

    def save(self, fig, number, name, caption, placement='正文', sources=None):
        fig.canvas.draw()
        # All normal text, including digits, must resolve to the actual TNR face.
        for artist in fig.findobj(mpl.text.Text):
            if artist.get_text():
                prop = artist.get_fontproperties()
                path = mpl.font_manager.findfont(prop, fallback_to_default=False)
                assert mpl.font_manager.FontProperties(fname=path).get_name() == 'Times New Roman'
        for ext in ['png', 'svg', 'pdf']:
            path = OUT/f'{name}.{ext}'
            fig.savefig(path, dpi=300, facecolor='white', metadata={'Creator': 'APMCM-B frozen-result paper figures'} if ext=='pdf' else None)
            if ext=='svg': path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
        plt.close(fig)
        info = subprocess.check_output(['pdffonts', str(OUT/f'{name}.pdf')], text=True)
        lines = info.splitlines()[2:]
        assert lines and all('TimesNewRoman' in line and ' yes ' in line for line in lines), info
        self.font_checks.append(dict(name=name, pdf_fonts=info, width_inches=fig.get_figwidth(), height_inches=fig.get_figheight(), dpi=300))
        self.entries.append(dict(figure=number, placement=placement, png=f'figures/{name}.png', source_figure='phase8/figures/'+name,
            caption=caption, data_source='phase8/audit/figure_data_manifest.json', image_sha256=sha(OUT/f'{name}.png'), sources=sources or []))

    @staticmethod
    def clean(ax, grid=True):
        if grid: ax.grid(axis='y', color=C['grid'], lw=.5, alpha=.65)
        ax.set_axisbelow(True)

    @staticmethod
    def legend(fig, items, y=.99, ncol=None):
        handles = [Line2D([], [], color=color, lw=1.35, ls=ls, label=label) for label, color, ls in items]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, y), ncol=ncol or len(items), frameon=False, handlelength=2)

    def framework(self):
        fig = plt.figure(figsize=(7.2, 5.9)); gs=fig.add_gridspec(3, 1, height_ratios=[1.15, 1, 1.5], hspace=.35)
        axes=[fig.add_subplot(gs[i]) for i in range(3)]
        for ax in axes: ax.set(xlim=(0, 12), ylim=(0, 3)); ax.axis('off')
        def box(ax,x,y,w,h,t,edge='#6C777D',fill='white',size=8.5):
            ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge,lw=.7));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=size)
        def arrow(ax,a,b): ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#69767C',lw=.8))
        ax=axes[0];ax.set_title('(a) Observable inputs and causal representation',pad=12)
        box(ax,.1,1.85,2.9,.75,'2047-channel spectrum\nRaw wavelength metadata')
        box(ax,4.1,1.85,3.6,.75,'Common wavelength grid\nShape + brightness + history')
        box(ax,8.8,1.85,3.1,.75,'Optical input\nCurrent / past frames',edge=C['pure'])
        arrow(ax,(3,2.23),(4.1,2.23));arrow(ax,(7.7,2.23),(8.8,2.23))
        box(ax,.1,.35,2.9,.75,'Elapsed time\nCumulative oxygen')
        box(ax,4.1,.35,3.6,.75,'Time / counter powers\nPast-only counter differences')
        box(ax,8.8,.35,3.1,.75,'Process input\nAvailable at prediction time',edge=C['process'])
        arrow(ax,(3,.73),(4.1,.73));arrow(ax,(7.7,.73),(8.8,.73))
        ax=axes[1];ax.set_title('(b) Prediction tasks and separately evaluated extensions',pad=12)
        for x,t,col in [(.1,'Optical only\nRidge / PLS / neural models',C['pure']), (4.1,'Process only\nRegression / tree models',C['process']), (8.1,'Optical + process\nGlobal / grouped / heat experts',C['final'])]:
            box(ax,x,1.75,3.8,1,t,edge=col)
        ax.plot([.2,11.8],[1.2,1.2],ls='--',lw=.65,color='#A4ADB1')
        ax.text(6,.68,'Separate matched-input controls: grid-domain mapping and spectral residual shrinkage',ha='center',fontsize=8.5)
        ax=axes[2];ax.set_title('(c) Nested leave-one-heat-out prediction',pad=12)
        # The ten cells explicitly show the independent unit and the held-out boundary.
        for i in range(10):
            x=.1+i*1.19;box(ax,x,2.25,1.04,.52,f'H{i+1}',fill='#E6E8EB' if i==9 else 'white',edge='#535E65')
        ax.plot([.1,10.66],[2.05,2.05],color='#77848A',lw=.7)
        ax.text(5.38,1.83,'Nine training heats: inner 8-fit / 1-validation',ha='center',fontsize=8.5)
        ax.text(11.33,1.83,'Test heat',ha='center',fontsize=8.5)
        box(ax,.1,.7,4.3,.7,'Inner selection\nFeatures, model family, expert weights')
        box(ax,5.2,.7,3.1,.7,'Refit on nine heats\nPredict the held-out heat')
        box(ax,9.1,.7,2.8,.7,'Repeat ten outer folds\nEqual-heat evaluation')
        arrow(ax,(4.4,1.05),(5.2,1.05));arrow(ax,(8.3,1.05),(9.1,1.05))
        fig.subplots_adjust(left=.035,right=.985,top=.95,bottom=.025)
        self.save(fig,'1','01_prediction_framework','Observable inputs, three prediction tasks and nested leave-one-heat-out validation. Grid-domain mapping and conditional residual correction are matched-input studies evaluated separately from the primary prediction strategy.')

    def spectra(self):
        examples=self.d.spectral_examples();fig=plt.figure(figsize=(7.2,5.35))
        gs=fig.add_gridspec(2,2,height_ratios=[.8,2],hspace=.7,wspace=.27)
        ax=fig.add_subplot(gs[0,:]);lo,hi=340.535,1023.303
        ax.axvspan(lo,hi,color='#EEF1F2',zorder=0)
        for j,e in enumerate(examples):
            m=e['meta'];col=C['pure'] if j==0 else C['domain'];y=1-j
            ax.plot([m['first_nm'],m['last_nm']],[y,y],color=col,lw=3,solid_capstyle='butt')
            ax.text(m['first_nm'],y+.15,f"{m['first_nm']:.3f}",ha='left',fontsize=8)
            ax.text(m['last_nm'],y+.15,f"{m['last_nm']:.3f} nm",ha='right',fontsize=8)
        ax.set(yticks=[1,0],yticklabels=['6B grid','6C grid'],ylim=(-.45,1.55),xlim=(325,1040),xlabel='Wavelength (nm)')
        ax.set_title('(a) Original coverage and common physical wavelength range',pad=8)
        for k in ['top','right','left']: ax.spines[k].set_visible(False)
        ax.tick_params(axis='y',length=0)
        for j,(field,title,ylabel) in enumerate([('raw','(b) Same-frame absolute spectra','Intensity (counts)'),('shape','(c) Aligned relative shape and 64 bands','Relative intensity')]):
            ax=fig.add_subplot(gs[1,j])
            for k,e in enumerate(examples):
                m=e['meta'];wave=e['wavelength'] if field=='raw' else e['grid']
                ax.plot(wave,e[field],color=C['pure'] if k==0 else C['domain'],lw=.8,label=m['heat'])
            if field=='shape':
                for edge in np.linspace(lo,hi,65): ax.axvline(edge,color='#AEB7BC',alpha=.22,lw=.45,zorder=0)
            ax.set(xlabel='Wavelength (nm)',ylabel=ylabel,xlim=(lo,hi));ax.set_title(title,pad=9);self.clean(ax)
            ax.legend(frameon=False,loc='upper right',fontsize=8)
        fig.subplots_adjust(left=.1,right=.98,top=.93,bottom=.1)
        self.save(fig,'2','02_spectral_structure','Original wavelength coverage and two same-frame spectra selected by observable time/oxygen proximity to the heat-equal pooled state center. Absolute intensity is separated from aligned relative spectral shape; vertical guides mark 64 fixed bands. This descriptive comparison uses no gas labels.')

    def transfer(self):
        fig=plt.figure(figsize=(7.2,8.0));gs=fig.add_gridspec(4,2,height_ratios=[1,1,1,.045],hspace=.34,wspace=.38)
        for col,gas in enumerate(['co','co2']):
            vmax=np.ceil(self.d.transfer[self.d.transfer.gas.eq(gas)].rmse.max()/5)*5
            for row,family in enumerate(['Ridge','ExtraTrees','LightGBM']):
                z=self.d.transfer.query('gas == @gas and family == @family');a=z.pivot(index='source',columns='target',values='rmse').reindex(index=HEATS,columns=HEATS).to_numpy()
                ax=fig.add_subplot(gs[row,col]);im=ax.imshow(a,vmin=0,vmax=vmax,cmap='Blues',interpolation='none')
                ax.set_title(f'({chr(97+row*2+col)}) {family} / '+GAS[gas],pad=8)
                ax.axhline(3.5,color='#333333',ls='--',lw=.8);ax.axvline(3.5,color='#333333',ls='--',lw=.8)
                ax.set(xticks=range(10),yticks=range(10),yticklabels=HEATS)
                if row==2: ax.set_xticklabels(HEATS,rotation=55,ha='right',fontsize=7)
                else: ax.set_xticklabels([])
                ax.tick_params(length=0,labelsize=7)
                for spine in ax.spines.values():spine.set_visible(True);spine.set_linewidth(.5)
            cax=fig.add_subplot(gs[3,col]);fig.colorbar(im,cax=cax,orientation='horizontal',label=ERROR)
        fig.subplots_adjust(left=.13,right=.985,bottom=.09,top=.955)
        fig.text(.018,.55,'Training source heat',rotation=90,va='center',fontsize=9)
        fig.text(.55,.012,'Prediction target heat',ha='center',fontsize=9)
        self.save(fig,'3','03_cross_heat_transfer','Zero-lead single-source optical transfer. Rows show Ridge, ExtraTrees and LightGBM; each gas uses one full-range color scale shared across model families. Heat IDs identify source and target; dashed lines separate the four 6B heats from the six 6C heats. White diagonal cells are excluded from transfer evaluation.')

    def controlled(self):
        fig,axs=plt.subplots(2,2,figsize=(7.2,6.15));fig.subplots_adjust(left=.1,right=.98,bottom=.14,top=.93,hspace=.5,wspace=.3)
        arms=[(['policy_A0','policy_A2'],['Global','Grid domain'],[C['pure'],C['domain']]),
              (['policy_A0','policy_C_process_TO','policy_C_optical_TO'],['Optical','Process','Optical +\nprocess'],[C['pure'],C['process'],C['final']])]
        for r,(keys,labels,cols) in enumerate(arms):
            for j,gas in enumerate(['co','co2']):
                ax=axs[r,j];z=self.d.domain[self.d.domain.gas.eq(gas)].pivot(index='outer',columns='candidate',values='rmse').loc[HEATS,keys]
                for heat,values in z.iterrows():
                    color=C['final'] if values.iloc[-1]<values.iloc[0] else C['worse']
                    ax.plot(range(len(keys)),values.to_numpy(),color=color,lw=.8,alpha=.45,marker='o',ms=2.5)
                means=z.mean().to_numpy();ax.plot(range(len(keys)),means,color='#242424',lw=1.5,zorder=5)
                for k,(v,color) in enumerate(zip(means,cols)):
                    ax.scatter(k,v,s=33,color=color,marker='D',edgecolor='white',lw=.6,zorder=6)
                    ax.annotate(f'{v:.2f}',(k,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8,color='#222222')
                improved=int((z.iloc[:,-1]<z.iloc[:,0]).sum())
                ax.set(xticks=range(len(keys)),xticklabels=labels,ylabel=ERROR,xlim=(-.25,len(keys)-.75))
                ax.set_title(f'({chr(97+r*2+j)}) '+GAS[gas]+(' / grid-domain mapping' if r==0 else ' / matched process addition'),pad=10)
                low,high=ax.get_ylim();ax.set_ylim(low,high+.16*(high-low))
                ax.text(.98,.96,f'{improved}/10 heats improved',transform=ax.transAxes,ha='right',va='top',fontsize=8)
                self.clean(ax)
        fig.legend(handles=[Line2D([],[],color=C['final'],label='Lower error',lw=1),Line2D([],[],color=C['worse'],label='Higher error',lw=1),Line2D([],[],color='#242424',marker='D',ms=4,label='Equal-heat mean',lw=1.5)],ncol=3,loc='lower center',bbox_to_anchor=(.5,.015),frameon=False)
        self.save(fig,'4','04_domain_process_pairs','Paired errors of all ten held-out heats with hist5, Ridge and matched support. Upper panels compare global and hard grid-domain mappings; lower panels keep all optical columns fixed while adding time and cumulative oxygen. Each thin line is one heat; diamonds mark equal-heat mean RMSE. Improvement counts compare the last arm with the first.')

    def representative(self):
        cases=self.d.representative_cases();fig=plt.figure(figsize=(7.2,7.25));gs=fig.add_gridspec(2,2,hspace=.48,wspace=.3)
        for r,role in enumerate(['median','maximum']):
            for c,gas in enumerate(['co','co2']):
                m=next(s for s in cases if s['role']==role and s['gas']==gas);z=self.d.curve(m['heat'],gas)
                sub=gs[r,c].subgridspec(2,1,height_ratios=[2.4,1],hspace=.09)
                ax=fig.add_subplot(sub[0]);err=fig.add_subplot(sub[1],sharex=ax)
                ax.plot(z.time_s,z.observed,color=C['observed'],lw=1.2,zorder=4)
                ax.plot(z.time_s,z.process_fixed,color=C['process'],ls='--',lw=1,zorder=3)
                ax.plot(z.time_s,z.final,color=C['final'],lw=1,zorder=3)
                err.plot(z.time_s,z.process_residual,color=C['process'],ls='--',lw=.8)
                err.plot(z.time_s,z.final_residual,color=C['final'],lw=.8);err.axhline(0,color='#777777',lw=.6)
                ax.set_title(f'({chr(97+r*2+c)}) '+GAS[gas]+f" / {m['heat']}\n"+('Median-error case' if role=='median' else 'Maximum-error case'),pad=8)
                ax.text(.97,.05,f"Final RMSE {m['rmse']:.2f}",transform=ax.transAxes,ha='right',fontsize=8,bbox=dict(fc='white',ec='none',alpha=.85,pad=1))
                ax.set_ylabel(FLOW);err.set_ylabel('Residual');err.set_xlabel('Time (s)');ax.tick_params(labelbottom=False)
                ax.set_xlim(z.time_s.min(),z.time_s.max());self.clean(ax);self.clean(err)
        fig.subplots_adjust(left=.09,right=.985,bottom=.075,top=.89)
        self.legend(fig,[('Observed',C['observed'],'-'),('Final policy',C['final'],'-'),('Fixed process LightGBM',C['process'],'--')],y=.99)
        self.save(fig,'5','05_representative_predictions','Zero-lead dynamic predictions and signed residuals on common primary support. For each gas, cases are rank 5 (lower median) and rank 10 (maximum) of the final-policy held-out RMSE, with heat ID breaking ties. The fixed no-difference process LightGBM is a separately registered baseline, not a replacement final strategy. No temporal smoothing is applied.')

    def lead_and_experts(self):
        fig,axs=plt.subplots(3,2,figsize=(7.2,7.8),gridspec_kw={'height_ratios':[1,1,1.3]})
        fig.subplots_adjust(left=.13,right=.98,bottom=.075,top=.9,hspace=.72,wspace=.36)
        methods=[('time','Time trend',C['time']),('process','Process policy',C['process']),('pure','Optical policy',C['pure']),('final','Final policy',C['final'])]
        forest=[]
        for c,gas in enumerate(['co','co2']):
            ax=axs[0,c]
            for m,(key,label,col) in enumerate(methods):
                z=self.d.macro.query('gas == @gas and candidate == @key and evaluation_label == "y"').sort_values('horizon_s')
                ax.scatter(np.arange(3)+(m-1.5)*.11,z.macro_rmse,s=24,color=col,zorder=4)
            ax.set(xticks=range(3),xticklabels=['0','15','30'],xlabel='Prediction lead (s)',ylabel=ERROR)
            ax.set_title(f'({chr(97+c)}) '+GAS[gas]+' / prediction tasks',pad=8);self.clean(ax)
            ax=axs[1,c];z=self.d.paired.query('gas == @gas and candidate == "final" and baseline == "process"').sort_values('horizon_s')
            ax.errorbar(range(3),z.mean_paired_gain_percent,yerr=[z.mean_paired_gain_percent-z.ci_low,z.ci_high-z.mean_paired_gain_percent],fmt='o',ms=4,color=C['final'],capsize=3,lw=1)
            ax.axhline(0,color='#555555',lw=.7);ax.set(xticks=range(3),xticklabels=['0','15','30'],xlim=(-.5,2.5),xlabel='Prediction lead (s)',ylabel='Paired gain (%)')
            ax.set_title(f'({chr(99+c)}) '+GAS[gas]+' / final vs process policy',pad=8);self.clean(ax)
            ax=axs[2,c];rows=['global','equal','group_soft_2','hybrid_1.0','selected'];labels=['Global reference','Equal experts','Grouped experts','Adaptive experts','Inner-selected']
            colors=[C['time'],C['pure'],C['domain'],C['process'],C['final']]
            for k,(key,col) in enumerate(zip(rows,colors)):
                z=self.d.ensemble.query('scenario == "fusion" and gas == @gas and candidate == @key').set_index('heat').loc[HEATS]
                vals=z.gain_percent.to_numpy();rng=np.random.default_rng(42);boot=vals[rng.integers(0,10,(2000,10))].mean(1);low,high=np.quantile(boot,[.025,.975]);mean=vals.mean()
                if key=='selected':
                    p=self.d.paired.query('gas == @gas and candidate == "fusion_ensemble_selected" and horizon_s == 0').iloc[0]
                    low,high=p.ci_low,p.ci_high
                    assert np.isclose(mean,p.mean_paired_gain_percent)
                ax.scatter(vals,np.full(10,k)+np.linspace(-.10,.10,10),s=8,color=col,alpha=.28,zorder=2)
                ax.errorbar(mean,k,xerr=[[mean-low],[high-mean]],fmt='D',ms=3.6,color=col,capsize=2,lw=1,zorder=5)
                forest.append(dict(scenario='fusion',gas=gas,method=key,mean_gain=mean,ci_low=low,ci_high=high,positive_heats=int((vals>0).sum()),bootstrap_seed=42))
            ax.axvline(0,color='#555555',lw=.7);ax.set(yticks=range(5),yticklabels=labels,xlabel='Gain over compatible global (%)');ax.invert_yaxis();ax.grid(axis='x',color=C['grid'],lw=.5);ax.set_title(f'({chr(101+c)}) '+GAS[gas]+' / expert combinations at 0 s',pad=8)
        fig.legend(handles=[Line2D([],[],color=col,marker='o',ls='None',ms=4,label=label) for _,label,col in methods],
                   ncol=4,loc='upper center',bbox_to_anchor=(.5,.995),frameon=False)
        pd.DataFrame(forest).to_csv(P/'tables/plot_main_expert_forest.csv',index=False)
        self.save(fig,'6','06_leads_and_experts','Discrete prediction-lead tasks (upper panels), paired final-policy gains over the process policy (middle panels), and zero-lead fusion-expert gains over compatible global models (lower panels). Dots represent individual heats in the forest panels; diamonds and error bars show equal-heat means and descriptive 95% heat-bootstrap intervals. The three rows use the baselines stated in their panel titles.')

    def all_heat_curves(self):
        for g,gas in enumerate(['co','co2']):
            for page in range(2):
                fig,axs=plt.subplots(2,3,figsize=(7.2,5.2));fig.subplots_adjust(left=.075,right=.985,bottom=.11,top=.9,wspace=.36,hspace=.55)
                for k,heat in enumerate(HEATS[page*5:page*5+5]):
                    ax=axs.flat[k];z=self.d.curve(heat,gas,full=True);end=z.loc[z.primary_support,'time_s'].max()
                    ax.axvspan(end,z.time_s.max(),color='#E7E7E7',zorder=0)
                    for key,col,ls in [('observed',C['observed'],'-'),('optical',C['pure'],'-'),('process_fixed',C['process'],'--'),('final',C['final'],'-')]:ax.plot(z.time_s,z[key],color=col,ls=ls,lw=.75)
                    ax.set_title(f'({chr(97+k)}) {heat}',pad=7);ax.set(xlabel='Time (s)',ylabel=FLOW,xlim=(z.time_s.min(),z.time_s.max()));self.clean(ax)
                ax=axs.flat[-1];ax.axis('off')
                handles=[Line2D([],[],color=C[key],ls=ls,lw=1.2,label=label) for key,label,ls in [('observed','Observed','-'),('pure','Optical policy','-'),('final','Final policy','-'),('process','Fixed process LightGBM','--')]]
                ax.legend(handles=handles,loc='upper left',frameon=False,fontsize=8.5,handlelength=2)
                ax.text(.05,.25,'Gray tail: outside primary support.\nFixed baseline shown only within\nits registered primary support.\nAll curves are unsmoothed.',transform=ax.transAxes,fontsize=8.5,va='center',linespacing=1.6)
                n=g*2+page+1
                self.save(fig,'A'+str(n),f'A{n}_all_heat_{gas}_{page+1}',f'All held-out {"CO" if gas=="co" else "CO₂"} predictions for heats {page*5+1} to {page*5+5}. Gray tails extend beyond the primary evaluation support; final and optical predictions use recorded packet replay. The fixed process LightGBM is shown on its registered primary support.',placement='附录')

    def expert_appendix(self):
        fig,axs=plt.subplots(2,2,figsize=(7.2,6.6));fig.subplots_adjust(left=.16,right=.985,bottom=.09,top=.94,hspace=.37,wspace=.68)
        names=['equal','reliability_1.0','group_soft_2','hybrid_1.0','blend_0.25','algorithm_stack','selected'];labels=['Equal experts','Reliability weighting','Grouped experts','Adaptive weighting','Global-local blend','Algorithm stacking','Inner-selected']
        records=[]
        for r,scenario in enumerate(['spectral','fusion']):
            for c,gas in enumerate(['co','co2']):
                ax=axs[r,c]
                for k,key in enumerate(names):
                    z=self.d.ensemble.query('scenario == @scenario and gas == @gas and candidate == @key').set_index('heat').loc[HEATS]
                    vals=z.gain_percent.to_numpy();rng=np.random.default_rng(42);boot=vals[rng.integers(0,10,(2000,10))].mean(1);lo,hi=np.quantile(boot,[.025,.975]);mean=vals.mean()
                    if key=='selected':
                        p=self.d.paired[self.d.paired.gas.eq(gas)&self.d.paired.candidate.eq(scenario+'_ensemble_selected')&self.d.paired.horizon_s.eq(0)]
                        lo,hi=p.iloc[0].ci_low,p.iloc[0].ci_high
                    col={'equal':C['pure'],'reliability_1.0':'#607D8B','group_soft_2':C['domain'],
                         'hybrid_1.0':C['process'],'blend_0.25':'#5A8E9F','algorithm_stack':'#AD8C4A','selected':C['final']}[key]
                    ax.scatter(vals,np.full(10,k)+np.linspace(-.09,.09,10),s=8,color=col,alpha=.25)
                    ax.errorbar(mean,k,xerr=[[mean-lo],[hi-mean]],fmt='D',color=col,ms=3.8,capsize=2,lw=1)
                    records.append(dict(scenario=scenario,gas=gas,candidate=key,mean=mean,ci_low=lo,ci_high=hi))
                ax.axvline(0,color='#555555',lw=.7);ax.set(yticks=range(len(names)),yticklabels=labels,xlabel='Gain over compatible global (%)');ax.invert_yaxis();ax.grid(axis='x',color=C['grid'],lw=.5)
                ax.tick_params(axis='y',labelsize=7.7)
                ax.set_title(f'({chr(97+r*2+c)}) '+('Optical' if r==0 else 'Fusion')+' / '+GAS[gas],pad=8)
        pd.DataFrame(records).to_csv(P/'tables/plot_all_expert_forest.csv',index=False)
        self.save(fig,'A5','A5_expert_combinations','All previously displayed expert-combination strategies, retaining both optical and fusion scenarios. Ten heat-wise gains, equal-heat means and descriptive heat-bootstrap intervals are shown against each scenario\'s compatible global model. These are display comparisons, not new model selection.',placement='附录')

    def residual_appendix(self):
        fig,axs=plt.subplots(2,2,figsize=(7.2,6.4));fig.subplots_adjust(left=.1,right=.985,bottom=.1,top=.95,hspace=.5,wspace=.3)
        summary=[]
        for c,gas in enumerate(['co','co2']):
            boxes=[];rapid_stats=[]
            for heat in HEATS:
                z=self.d.curve(heat,gas);r=self.d.primary.query('outer == @heat and gas == @gas and candidate == "final" and horizon_s == 0 and evaluation_label == "y"').iloc[0]
                with np.load(self.d.data_folder/f'{heat}.npz') as d:
                    rate=d['rapid'][:,c]
                rapid=(rate>=r.rapid_threshold)&(rate>0);e=z.final_residual.to_numpy();boxes.append(e)
                values=[np.sqrt(np.mean(e[~rapid]**2)),np.sqrt(np.mean(e[rapid]**2))];rapid_stats.append(values)
                summary.append(dict(heat=heat,gas=gas,ordinary_rmse=values[0],rapid_rmse=values[1],rapid_n=int(rapid.sum()),threshold=r.rapid_threshold))
                assert np.isclose(values[1],r.rapid_rmse)
            ax=axs[0,c];bp=ax.boxplot(boxes,positions=range(10),widths=.55,showfliers=False,patch_artist=True,medianprops=dict(color='#222222',lw=.8),boxprops=dict(lw=.6),whiskerprops=dict(lw=.6),capprops=dict(lw=.6))
            for patch in bp['boxes']:patch.set_facecolor('#D9E8E3')
            ax.axhline(0,color='#666666',lw=.65);ax.set(xticks=range(10),xticklabels=HEATS,ylabel=r'Residual (m$^3$/s)');ax.tick_params(axis='x',rotation=65,labelsize=7);ax.set_title(f'({chr(97+c)}) '+GAS[gas]+' / heat-wise residuals',pad=8);self.clean(ax)
            ax=axs[1,c]
            for values in rapid_stats:ax.plot([0,1],values,color='#A8B8B5',lw=.8,marker='o',ms=3,alpha=.8)
            mean=np.mean(rapid_stats,axis=0);ax.plot([0,1],mean,color=C['final'],lw=1.6,marker='D',ms=4)
            ax.set(xticks=[0,1],xticklabels=['Ordinary','Rapid change'],ylabel=ERROR,xlim=(-.2,1.2));ax.set_title(f'({chr(99+c)}) '+GAS[gas]+' / dynamic intervals',pad=8);self.clean(ax)
        pd.DataFrame(summary).to_csv(P/'tables/plot_rapid_intervals.csv',index=False)
        self.save(fig,'A6','A6_residual_diagnostics','Final-policy residual distributions and ordinary versus rapid-change errors on common support. Boxes show within-heat median and interquartile range with 1.5-IQR whiskers; outliers are omitted from the drawing, not from error calculations. Rapid intervals use the frozen training-derived thresholds. Thin lines are heats; the thick line joins equal-heat RMSE means.',placement='附录')

    def finish(self):
        self.d.finish();manifest=P/'audit/figure_data_manifest.json'
        for row in self.entries:row['data_sha256']=sha(manifest);row.pop('sources',None)
        pd.DataFrame(self.entries).to_csv(P/'tables/figure_registry.csv',index=False)
        dump(P/'audit/figure_fonts.json',dict(shared_config=FONT_INFO,new_figures=self.font_checks))
        # One current preview per figure, rasterized from its exported PDF at paper width.
        previews=OUT/'previews';previews.mkdir(exist_ok=True)
        for row in self.entries:
            name=Path(row['png']).stem
            subprocess.run(['pdftoppm','-singlefile','-scale-to-x','1000','-scale-to-y','-1','-png',str(OUT/f'{name}.pdf'),str(previews/name)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        valid={Path(r['png']).stem for r in self.entries}
        for path in OUT.iterdir():
            if path.is_file() and (path.name=='layout_preview.png' or (path.suffix in ['.png','.svg','.pdf'] and path.stem not in valid)):path.unlink()
        for path in previews.glob('*.png'):
            if path.stem not in valid:path.unlink()
        review_status = ('**状态：当前十二图目录。** 题目、模型与图表的重组决定见[对应审查](题目模型与图表证据对应审查.md)；四张核心图为待实施方案，下列为现存草稿图集。\n\n'
                         if (P/'notes/题目模型与图表证据对应审查.md').exists() else '')
        (P/'notes/论文图表清单.md').write_text('# 第三问论文图表清单\n\n'+review_status+'正文六图，附录六图。正文采用科研方法图、实测光谱、迁移热图、逐炉配对、预测与残差、提前量与专家区间六种表达。所有图在本阶段维护唯一正式输出；历史研究图保持原样。\n\n'+
            '\n\n'.join(f"## Figure {r['figure']}\n\n{r['caption']}\n\n位置：{r['placement']}；[PNG](../{r['png']})；[SVG](../{r['png'][:-4]}.svg)；[PDF](../{r['png'][:-4]}.pdf)。" for r in self.entries)+
            '\n\n数据来源及本机绘图数据见[绘图数据清单](../audit/figure_data_manifest.json)。包含原始观测的绘图数据仅保留在本地缓存，模型指标不变。\n')
        print('Six main figures and six appendix figures exported with embedded Times New Roman')


def run():
    f=Figures();f.framework();f.spectra();f.transfer();f.controlled();f.representative();f.lead_and_experts();f.all_heat_curves();f.expert_appendix();f.residual_appendix();f.finish()


if __name__=='__main__':run()
