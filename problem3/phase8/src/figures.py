"""Paper figures from frozen evidence: five main figures and evidence appendices."""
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
C = dict(observed='#222222', time='#8A8A8A', process='#D55E00', pure='#0072B2',
         fusion='#009E73', domain='#7B61A8', final='#222222', heat='#686D73', grid='#E3E3E3')
ROLE_COLORS = {'P': C['process'], 'F': C['fusion'], 'E': C['domain']}
INPUT_TAGS = {'process only':'P','optical plus process':'F','global-local/algorithm expert strategy':'E'}
GAS = {'co': 'CO', 'co2': r'CO$_2$'}
FLOW = r'Flow (m$^3$/s)'; ERROR = r'RMSE (m$^3$/s)'
OUT = P/'figures'


class Figures:
    def __init__(self):
        self.d = PlotData(); self.entries = []; self.font_checks = []
        self.identity=self.d.csv('phase8/tables/review_final_strategy_identity.csv')
        self.role_rows=[]

    def save(self, fig, number, name, caption, placement='正文', sources=None):
        if number.startswith('A'): placement='附录'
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

    @staticmethod
    def box(ax, x, y, w, h, text, color='#617078', fill='white', size=8.5):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=color,lw=.8))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.35)

    @staticmethod
    def arrow(ax, points, color='#65747B', dashed=False):
        for a,b in zip(points[:-2],points[1:-1]):
            ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=.85,ls='--' if dashed else '-')
        ax.annotate('',xy=points[-1],xytext=points[-2],arrowprops=dict(arrowstyle='->',color=color,lw=.85,ls='--' if dashed else '-'))

    def temporal(self):
        fig,ax=plt.subplots(figsize=(7.2,2.8));ax.set(xlim=(0,101),ylim=(-6,65));ax.axis('off')
        fig.subplots_adjust(left=.02,right=.99,bottom=.06,top=.98)
        cut=62
        ax.plot([cut,cut],[8,59],color=C['observed'],lw=1.15,ls='--')
        ax.text(cut,61,'Input cutoff t',ha='center',fontsize=9.5)
        ax.text(1,48,'Spectral history',fontsize=10,va='center',color=C['pure'])
        ax.text(1,40,'Past frames + current spectrum',fontsize=8.8)
        for k,x in enumerate([37,42,47,52,57]):
            ax.add_patch(Rectangle((x,44),4,7,fc=C['pure'],ec='white',lw=.5,alpha=.65+.07*k))
        ax.scatter(cut,47.5,s=35,color=C['pure'],zorder=4)
        ax.text(48.5,54,r'$[t-(L-1)\Delta t,\ t]$',ha='center',fontsize=8.8)
        ax.text(1,28,'Process state',fontsize=10,color=C['process'])
        ax.text(1,17,'Time, oxygen counter\nPast-only changes',fontsize=8.8,linespacing=1.3)
        ax.plot([37,cut],[26,26],lw=2,color=C['process'])
        ax.scatter([37,49,cut],[26]*3,s=24,color=C['process'])
        ax.text(49,32,'Available by t',ha='center',fontsize=8.8)
        ax.text(82,45,'CO and CO'+r'$_2$'+' flow',ha='center',fontsize=10)
        ax.text(82,37,'Predicted observation time',ha='center',fontsize=8.8)
        self.arrow(ax,[(67,26),(97,26)],color=C['observed'])
        ax.text(82,29.5,r'$F_{g,h}(X(t))$',ha='center',fontsize=8.8)
        ax.text(1,3,'Gas-flow targets',fontsize=9.5)
        ax.plot([37,98],[8,8],color=C['time'],lw=.8)
        for x,t,h in [(cut,'t',0),(80,'t + 15 s',15),(98,'t + 30 s',30)]:
            ax.scatter(x,8,s=28,color=C['observed'],zorder=4)
            ax.text(x,3,t+'\n'+f'h = {h} s',ha='center',va='top',fontsize=8.5,linespacing=1.3)
        self.save(fig,'1','01_temporal_mapping','Available optical history and process state up to t, and raw CO/CO2 flow targets at t, t + 15 s and t + 30 s. L is candidate-specific. History dimensions and common evaluation support are defined in Section 3.1, separately from this input-output definition.')

    def solver(self):
        from matplotlib.patches import ConnectionPatch
        fig,(train,predict)=plt.subplots(1,2,figsize=(7.2,3.0),
            gridspec_kw={'width_ratios':[1.55,1]})
        fig.subplots_adjust(left=.025,right=.975,bottom=.06,top=.86,wspace=.30)
        for ax in (train,predict):
            ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off')
        train.set_title('(a) Learn from nine training heats',pad=10,loc='center')
        predict.set_title('(b) Predict an unseen heat',pad=10,loc='center')
        # Heat tiles encode the independent source batches, rather than workflow steps.
        for i in range(9):
            x=2+i*10.8
            self.box(train,x,80,9.6,14,'H'+str(i+1),color=C['heat'],size=9)
            train.plot([x+4.8,x+4.8],[80,73],color=C['observed'],lw=.65)
        train.plot([6.8,93.2],[73,73],color=C['observed'],lw=.65)
        self.arrow(train,[(24,73),(24,65)],color=C['observed'])
        self.arrow(train,[(76,73),(76,65)],color=C['observed'])
        self.box(train,1,39,46,26,'G: global selection\nOptical / process / fusion\nand residual candidates',color=C['observed'],size=9)
        self.box(train,53,39,46,26,'E: fusion-context selection\nGlobal / experts / groups\nBlend / algorithm ensembles',color=C['domain'],size=9)
        self.arrow(train,[(24,39),(24,31),(41,31),(41,25)],color=C['observed'])
        self.arrow(train,[(76,39),(76,31),(59,31),(59,25)],color=C['observed'])
        self.box(train,19,3,62,22,'Inner validation: compare J(G), J(E)\nSelect G or E; refit on nine heats',color=C['observed'],size=9)
        self.box(predict,5,73,90,21,'Current and past observations\nInputs required by selected model',color=C['observed'],size=9)
        self.box(predict,5,38,90,23,'Selected predictor\nG or E',color=C['observed'],size=9.5)
        self.box(predict,5,3,90,21,'CO and CO'+r'$_2$'+' flow at t + h\nh = 0, 15 or 30 s',color=C['observed'],size=9.5)
        self.arrow(predict,[(50,73),(50,61)],color=C['observed'])
        self.arrow(predict,[(50,38),(50,24)],color=C['observed'])
        # Dashed edge transfers a fitted configuration, not target-heat observations.
        fig.add_artist(ConnectionPatch(xyA=(81,14),coordsA=train.transData,
            xyB=(5,49.5),coordsB=predict.transData,
            arrowstyle='->',lw=1,color=C['observed'],linestyle='--',
            connectionstyle='arc3,rad=0',clip_on=False))
        self.save(fig,'2','02_combination_solver','Training and prediction of the Final policy. (a) Inner validation selects G or E, followed by refitting on all nine training heats, locally indexed H1-H9. (b) Current/past observations enter the selected predictor. The dashed arrow transfers its fitted configuration. Decisions are gas- and lead-specific; ties retain G. E may be a global or combined candidate.')

    def spectra(self):
        examples=self.d.spectral_examples();fig,axs=plt.subplots(1,2,figsize=(7.2,3.35))
        lo,hi=340.535,1023.303
        fig.text(.5,.965,'Original coverage: 6B 340.535-1027.963 nm; 6C 339.390-1023.303 nm',ha='center',fontsize=8.8)
        for j,(field,title,ylabel) in enumerate([('raw','(a) Absolute spectra','Intensity (counts)'),('shape','(b) Relative shape / 64 bands','Relative intensity')]):
            ax=axs[j]
            for k,e in enumerate(examples):
                m=e['meta'];wave=e['wavelength'] if field=='raw' else e['grid']
                ax.plot(wave,e[field],color=C['pure'] if k==0 else C['domain'],lw=1.15,label=m['heat'])
            if field=='shape':
                for edge in np.linspace(lo,hi,65):ax.axvline(edge,color=C['time'],alpha=.15,lw=.45,zorder=0)
            ax.set(xlabel='Wavelength (nm)',ylabel=ylabel,xlim=(lo,hi));ax.set_title(title,pad=8);self.clean(ax)
            ax.legend(frameon=False,loc='upper left',fontsize=8.2)
        fig.subplots_adjust(left=.085,right=.985,top=.81,bottom=.17,wspace=.25)
        self.save(fig,'A1','A1_spectral_structure','Two same-frame spectra selected by observable time/oxygen proximity, without gas labels. The compact note gives original grid coverage; panels emphasize absolute intensity and common-grid relative shape. Vertical guides mark 64 fixed bands, on the common 340.535-1023.303 nm grid.')

    def transfer(self):
        fig=plt.figure(figsize=(7.2,8.0));gs=fig.add_gridspec(4,2,height_ratios=[1,1,1,.045],hspace=.34,wspace=.38)
        for col,gas in enumerate(['co','co2']):
            vmax=np.ceil(self.d.transfer[self.d.transfer.gas.eq(gas)].rmse.max()/5)*5
            for row,family in enumerate(['Ridge','ExtraTrees','LightGBM']):
                z=self.d.transfer.query('gas == @gas and family == @family');a=z.pivot(index='source',columns='target',values='rmse').reindex(index=HEATS,columns=HEATS).to_numpy()
                ax=fig.add_subplot(gs[row,col]);im=ax.imshow(a,vmin=0,vmax=vmax,cmap=mpl.colors.LinearSegmentedColormap.from_list('domain_errors',plt.get_cmap('Purples')(np.linspace(.22,1,256))),interpolation='none')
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
        self.save(fig,'A2','A2_cross_heat_transfer','Zero-lead single-source optical transfer. Rows show Ridge, ExtraTrees and LightGBM; each gas uses one full-range color scale shared across model families. Heat IDs identify source and target; dashed lines separate the four 6B heats from the six 6C heats. White diagonal cells are excluded from transfer evaluation.')

    def controlled(self):
        fig,axs=plt.subplots(2,2,figsize=(7.2,5.25));fig.subplots_adjust(left=.1,right=.98,bottom=.14,top=.93,hspace=.43,wspace=.25)
        arms=[(['policy_A0','policy_A2'],['Global','Grid domain'],[C['pure'],C['domain']]),
              (['policy_A0','policy_C_process_TO','policy_C_optical_TO'],['Optical','Process','Optical +\nprocess'],[C['pure'],C['process'],C['fusion']])]
        for r,(keys,labels,cols) in enumerate(arms):
            for j,gas in enumerate(['co','co2']):
                ax=axs[r,j];z=self.d.domain[self.d.domain.gas.eq(gas)].pivot(index='outer',columns='candidate',values='rmse').loc[HEATS,keys]
                for heat,values in z.iterrows():
                    improved=values.iloc[-1]<values.iloc[0]
                    ax.plot(range(len(keys)),values.to_numpy(),color=C['heat'],ls='-' if improved else '--',lw=1.0,alpha=.78,marker='o',ms=3.2)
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
        fig.legend(handles=[Line2D([],[],color=C['heat'],label='Heat: lower error',lw=1),Line2D([],[],color=C['heat'],ls='--',label='Heat: higher error',lw=1),Line2D([],[],color='#242424',marker='D',ms=4,label='Equal-heat mean',lw=1.5)],ncol=3,loc='lower center',bbox_to_anchor=(.5,.015),frameon=False)
        self.save(fig,'A3','A3_domain_process_pairs','Paired errors of all ten held-out heats with hist5, Ridge and matched support. Upper panels compare global and hard grid-domain mappings; lower panels keep all optical columns fixed while adding time and cumulative oxygen. Each thin line is one heat; diamonds mark equal-heat mean RMSE. Improvement counts compare the last arm with the first.')

    def representative(self):
        cases=self.d.representative_cases();fig=plt.figure(figsize=(7.2,6.8));gs=fig.add_gridspec(2,2,hspace=.48,wspace=.3)
        for r,role in enumerate(['median','maximum']):
            for c,gas in enumerate(['co','co2']):
                m=next(s for s in cases if s['role']==role and s['gas']==gas);z=self.d.curve(m['heat'],gas)
                input_role=self.identity[(self.identity.outer==m['heat'])&(self.identity.gas==gas)&(self.identity.horizon_s==0)].iloc[0].input_role
                tag=INPUT_TAGS[input_role];pred_color=ROLE_COLORS[tag]
                sub=gs[r,c].subgridspec(2,1,height_ratios=[2.4,1],hspace=.09)
                ax=fig.add_subplot(sub[0]);err=fig.add_subplot(sub[1],sharex=ax)
                ax.plot(z.time_s,z.observed,color=C['observed'],lw=1.2,zorder=4)
                ax.plot(z.time_s,z.process_fixed,color=C['process'],ls='--',lw=1.2,zorder=3)
                ax.plot(z.time_s,z.final,color=pred_color,ls='-.',lw=1.3,zorder=3)
                err.plot(z.time_s,z.process_residual,color=C['process'],ls='--',lw=1.05)
                err.plot(z.time_s,z.final_residual,color=pred_color,ls='-.',lw=1.15);err.axhline(0,color='#777777',lw=.6)
                ax.set_title(f'({chr(97+r*2+c)}) '+GAS[gas]+f" / {m['heat']}  [{tag}]\n"+('Median-error case' if role=='median' else 'Maximum-error case'),pad=8)
                ax.text(.97,.05,f"Final RMSE {m['rmse']:.2f}",transform=ax.transAxes,ha='right',fontsize=8,bbox=dict(fc='white',ec='none',alpha=.85,pad=1))
                ax.set_ylabel(FLOW);err.set_ylabel('Residual');err.set_xlabel('Time (s)');ax.tick_params(labelbottom=False)
                ax.set_xlim(z.time_s.min(),z.time_s.max());self.clean(ax);self.clean(err)
        fig.subplots_adjust(left=.09,right=.985,bottom=.075,top=.89)
        self.legend(fig,[('Observed',C['observed'],'-'),('Final policy',C['final'],'-.'),('Fixed process LightGBM',C['process'],'--')],y=.99)
        self.save(fig,'A4','A4_representative_predictions','Zero-lead dynamic predictions and signed residuals on common primary support. For each gas, cases are rank 5 (lower median) and rank 10 (maximum) of the final-policy held-out RMSE, with heat ID breaking ties. The fixed no-difference process LightGBM is a separately registered baseline, not a replacement final strategy. Final colors follow the P/F/E roles in Figures 3-4; dash-dot denotes Final and dashed denotes the fixed process baseline. No temporal smoothing is applied.')

    def all_heat_curves(self):
        for k,gas in enumerate(['co','co2']):
            fig,axs=plt.subplots(5,2,figsize=(7.2,7.55),sharex=True,sharey=True)
            curves=[self.d.curve(h,gas) for h in HEATS]
            ymax=max(max(z.observed.max(),z.final.max()) for z in curves)*1.16
            xmax=max(z.time_s.max() for z in curves)
            for n,(heat,z) in enumerate(zip(HEATS,curves)):
                identity=self.identity.query('outer == @heat and gas == @gas and horizon_s == 0').iloc[0]
                tag=INPUT_TAGS[identity.input_role];color=ROLE_COLORS[tag]
                self.role_rows.append(dict(heat=heat,gas=gas,tag=tag,chosen=identity.chosen,input_role=identity.input_role,color=color))
                ax=axs.flat[n];ax.plot(z.time_s,z.observed,color=C['observed'],lw=1.25)
                ax.plot(z.time_s,z.final,color=color,lw=1.3)
                rmse=np.sqrt(np.mean(z.final_residual**2))
                ax.set_title(f'({chr(97+n)}) {heat}  [{tag}]',pad=6)
                ax.text(.97,.94,f'RMSE {rmse:.2f}',transform=ax.transAxes,ha='right',va='top',fontsize=8)
                ax.set(xlim=(0,xmax),ylim=(0,ymax));self.clean(ax)
                if n%2==0:ax.set_ylabel(FLOW)
                if n>=8:ax.set_xlabel('Time (s)')
                self.d.curve(heat,gas,full=True)
            fig.subplots_adjust(left=.085,right=.985,bottom=.075,top=.92,hspace=.4,wspace=.16)
            self.legend(fig,[('Observed',C['observed'],'-'),('P: process',ROLE_COLORS['P'],'-'),('F: optical + process',ROLE_COLORS['F'],'-'),('E: context strategy',ROLE_COLORS['E'],'-')],y=.995)
            self.save(fig,str(3+k),f'0{3+k}_all_heat_{gas}',f'All ten held-out {"CO" if gas=="co" else "CO2"} trajectories at zero lead, without smoothing. P denotes process-only, F optical/process fusion, and E the selected fusion-context strategy, read directly from saved Final decisions. Each gas shares one flow scale; RMSE and time support match Table 1.')
        pd.DataFrame(self.role_rows).to_csv(P/'tables/plot_final_input_roles.csv',index=False)

    def information_sources(self):
        fig,axs=plt.subplots(1,2,figsize=(7.2,2.95),sharey=True);records=[]
        keys=['time','pure','process','global_fusion','final']
        labels=['Time','Optical','Process','Global Fusion','Final']
        colors=[C['time'],C['pure'],C['process'],C['fusion'],C['final']]
        for c,gas in enumerate(['co','co2']):
            ax=axs[c]
            for n,(key,col) in enumerate(zip(keys,colors)):
                z=self.d.primary.query('candidate == @key and gas == @gas and horizon_s == 0 and evaluation_label == "y"').set_index('outer').loc[HEATS]
                vals=z.rmse.to_numpy();mean=vals.mean()
                ax.scatter(vals,np.full(10,n)+np.linspace(-.17,.17,10),s=20,color=col,alpha=.8,edgecolor='white',lw=.3)
                ax.scatter(mean,n,s=45,marker='D',color=col,edgecolor='white',lw=.7,zorder=5)
                ax.text(.98,n,f'{mean:.4f}',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=8.5,color=col,bbox=dict(fc='white',ec='none',pad=.5))
                records.extend(dict(gas=gas,candidate=key,heat=h,rmse=float(v),macro_rmse=float(mean)) for h,v in zip(HEATS,vals))
            ax.set(yticks=range(len(keys)),yticklabels=labels,xlabel=ERROR)
            ax.set_xlim(0,self.d.primary.query('gas == @gas and horizon_s == 0 and evaluation_label == "y" and candidate in @keys').rmse.max()*1.23)
            ax.set_title(f'({chr(97+c)}) '+GAS[gas]+' / information-source policies',pad=9)
            ax.grid(axis='x',color=C['grid'],lw=.5);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0,labelsize=9)
        axs[0].invert_yaxis()
        fig.subplots_adjust(left=.14,right=.985,top=.84,bottom=.19,wspace=.18)
        pd.DataFrame(records).to_csv(P/'tables/plot_information_sources.csv',index=False)
        self.save(fig,'5','05_information_sources','Ten heat-wise RMSEs and equal-heat means for time, optical, process, Global Fusion and Final policies on matched zero-lead support. Circles are individual heats; diamonds and the right-hand numbers are equal-heat means. These policy comparisons include differences in model families and representations; matched-input incremental tests are reported separately in Section 3.4.')
        # Preserve the former main comparison as appendix plotting data, without retraining.
        context_keys=['global_best','fusion_global_compatible','fusion_group','fusion_adaptive','fusion_ensemble_selected','final']
        context=self.d.primary.query('candidate in @context_keys and horizon_s == 0 and evaluation_label == "y"')[['outer','gas','candidate','rmse']]
        context.to_csv(P/'tables/plot_context_comparison.csv',index=False)
        old=P/'tables/plot_main_combinations.csv'
        if old.exists():old.unlink()

    def expert_appendix(self):
        fig,axs=plt.subplots(2,2,figsize=(7.2,6.2));fig.subplots_adjust(left=.16,right=.985,bottom=.09,top=.94,hspace=.37,wspace=.68)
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
                    col=C['observed'] if key=='selected' else C['domain']
                    ax.scatter(vals,np.full(10,k)+np.linspace(-.09,.09,10),s=12,color=C['heat'],alpha=.72)
                    ax.errorbar(mean,k,xerr=[[mean-lo],[hi-mean]],fmt='D',color=col,ms=4.8 if key=='selected' else 3.8,capsize=2,lw=1.6 if key=='selected' else 1.0)
                    records.append(dict(scenario=scenario,gas=gas,candidate=key,mean=mean,ci_low=lo,ci_high=hi))
                ax.axvline(0,color='#555555',lw=.7);ax.set(yticks=range(len(names)),yticklabels=labels,xlabel='Gain over compatible global (%)');ax.invert_yaxis();ax.grid(axis='x',color=C['grid'],lw=.5)
                ax.tick_params(axis='y',labelsize=7.7)
                ax.set_title(f'({chr(97+r*2+c)}) '+('Optical' if r==0 else 'Fusion')+' / '+GAS[gas],pad=8)
        pd.DataFrame(records).to_csv(P/'tables/plot_all_expert_forest.csv',index=False)
        self.save(fig,'A5','A5_expert_combinations','All previously displayed expert-combination strategies, retaining both optical and fusion scenarios. Ten heat-wise gains, equal-heat means and descriptive heat-bootstrap intervals are shown against each scenario\'s compatible global model. These are display comparisons, not new model selection.',placement='附录')

    def residual_appendix(self):
        fig,axs=plt.subplots(2,2,figsize=(7.2,5.7));fig.subplots_adjust(left=.1,right=.985,bottom=.1,top=.95,hspace=.43,wspace=.25)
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
            ax=axs[0,c];bp=ax.boxplot(boxes,positions=range(10),widths=.55,showfliers=False,patch_artist=True,medianprops=dict(color=C['observed'],lw=1.8),boxprops=dict(color=C['heat'],lw=.9),whiskerprops=dict(color=C['heat'],lw=.8),capprops=dict(color=C['heat'],lw=.8))
            for patch in bp['boxes']:patch.set_facecolor('#E9E9E9')
            ax.axhline(0,color='#666666',lw=.65);ax.set(xticks=range(10),xticklabels=HEATS,ylabel=r'Residual (m$^3$/s)');ax.tick_params(axis='x',rotation=65,labelsize=7);ax.set_title(f'({chr(97+c)}) '+GAS[gas]+' / heat-wise residuals',pad=8);self.clean(ax)
            ax=axs[1,c]
            for values in rapid_stats:ax.plot([0,1],values,color=C['heat'],lw=.9,marker='o',ms=3.5,alpha=.8)
            mean=np.mean(rapid_stats,axis=0);ax.plot([0,1],mean,color=C['observed'],lw=2.1,marker='D',ms=5)
            ax.set(xticks=[0,1],xticklabels=['Ordinary','Rapid change'],ylabel=ERROR,xlim=(-.2,1.2));ax.set_title(f'({chr(99+c)}) '+GAS[gas]+' / dynamic intervals',pad=8);self.clean(ax)
        pd.DataFrame(summary).to_csv(P/'tables/plot_rapid_intervals.csv',index=False)
        self.save(fig,'A6','A6_residual_diagnostics','Final-policy residual distributions and ordinary versus rapid-change errors on common support. Boxes show within-heat median and interquartile range with 1.5-IQR whiskers; outliers are omitted from the drawing, not from error calculations. Rapid intervals use the frozen training-derived thresholds. Thin gray lines are heats; the thick black diamond line joins equal-heat RMSE means.',placement='附录')

    def finish(self, selected_only=False):
        manifest=P/'audit/figure_data_manifest.json'
        rendered=list(self.entries)
        if selected_only:
            previous=pd.read_csv(P/'tables/figure_registry.csv').to_dict('records')
            replacements={r['figure']:r for r in rendered}
            self.entries=[replacements.get(str(r['figure']),r) for r in previous]
            previous_fonts=json.loads((P/'audit/figure_fonts.json').read_text())['new_figures']
            font_replacements={r['name']:r for r in self.font_checks}
            self.font_checks=[font_replacements.get(r['name'],r) for r in previous_fonts]
        else:
            self.d.finish()
        for row in self.entries:row['data_sha256']=sha(manifest);row.pop('sources',None)
        pd.DataFrame(self.entries).to_csv(P/'tables/figure_registry.csv',index=False)
        dump(P/'audit/figure_fonts.json',dict(shared_config=FONT_INFO,semantic_palette=C,input_role_colors=ROLE_COLORS,new_figures=self.font_checks))
        # One current preview per figure, rasterized from its exported PDF at paper width.
        previews=OUT/'previews';previews.mkdir(exist_ok=True)
        for row in rendered:
            name=Path(row['png']).stem
            subprocess.run(['pdftoppm','-singlefile','-scale-to-x','1000','-scale-to-y','-1','-png',str(OUT/f'{name}.pdf'),str(previews/name)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        valid={Path(r['png']).stem for r in self.entries}
        for path in OUT.iterdir():
            if path.is_file() and (path.name=='layout_preview.png' or (path.suffix in ['.png','.svg','.pdf'] and path.stem not in valid)):path.unlink()
        for path in previews.glob('*.png'):
            if path.stem not in valid:path.unlink()
        (P/'notes/论文图表清单.md').write_text('# 第三问论文图表清单\n\n当前正文四小节、五图，附录六图。图1定义输入时钟，图2区分训练中的模型关系与未见炉次预测，图3—4呈现全部十炉及P/F/E输入身份，图5比较不同信息源对应策略。图内英文及数字统一真实Times New Roman，整图图题保留在可编辑正文。\n\n'+
            '\n\n'.join(f"## Figure {r['figure']}\n\n{r['caption']}\n\n位置：{r['placement']}；[PNG](../{r['png']})；[SVG](../{r['png'][:-4]}.svg)；[PDF](../{r['png'][:-4]}.pdf)。" for r in self.entries)+
            '\n\nVIP与H图复用[补充研究图集](../../research/reference_supplement/figures/)，不复制数值或图片。数据来源与本机绘图CSV见[绘图数据清单](../audit/figure_data_manifest.json)。全部十炉原始观测与逐帧绘图值仅存本地缓存，未上传Git。\n')
        print(f'{len(rendered)} figures exported; {len(self.entries)} retained in the current registry')


def run():
    f=Figures();f.temporal();f.solver();f.all_heat_curves();f.information_sources();f.spectra();f.transfer();f.controlled();f.representative();f.expert_appendix();f.residual_appendix();f.finish()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--figure',choices=['2'],help='Regenerate Figure 2 without changing other exports or source data')
    args=parser.parse_args()
    if args.figure=='2':
        f=Figures();f.solver();f.finish(selected_only=True)
    else:
        run()
