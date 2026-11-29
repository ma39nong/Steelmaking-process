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
C = dict(observed='#222222', time='#858585', process='#C17D32', pure='#4D75A1',
         final='#168677', domain='#82699B', worse='#B4604B', grid='#DEDEDE')
GAS = {'co': 'CO', 'co2': r'CO$_2$'}
FLOW = r'Flow (m$^3$/s)'; ERROR = r'RMSE (m$^3$/s)'
OUT = P/'figures'


class Figures:
    def __init__(self):
        self.d = PlotData(); self.entries = []; self.font_checks = []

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
        fig,ax=plt.subplots(figsize=(7.2,5.5));ax.set(xlim=(0,102),ylim=(0,100));ax.axis('off')
        fig.subplots_adjust(left=.025,right=.99,bottom=.025,top=.98)
        cut=70; xx=lambda sec:cut+sec*.86
        ax.axvspan(0,cut,ymin=.27,ymax=.97,color='#F3F7F8',zorder=-3)
        ax.axvspan(cut,101,ymin=.27,ymax=.97,color='#FCF7EF',zorder=-3)
        ax.text(34,96,'Available optical observations',ha='center',fontsize=10)
        ax.text(85.5,96,'Target observations',ha='center',fontsize=10)
        ax.plot([cut,cut],[29,91],ls='--',color='#414E56',lw=1)
        ax.text(cut,91,'Input cutoff t',ha='center',va='bottom',fontsize=9)
        rows=[(81,60,'Phase2_H60: 60 frames / 29.5 s',C['domain']),
              (70,20,'hist20: 20 frames / 9.5 s / 264-D',C['pure']),
              (59,5,'hist5: 5 frames / 2 s / 264-D',C['pure'])]
        for y,L,label,col in rows:
            ax.text(2,y+2,label,va='center',fontsize=8.5)
            ax.plot([xx(-(L-1)*.5),cut],[y-3,y-3],lw=4,color=col,solid_capstyle='butt')
            ax.plot([xx(-(L-1)*.5)]*2,[y-5,y-1],color=col,lw=.8)
        ax.text(2,85.5,'History control; 32 / 64 / 112-D; not selected by best',fontsize=7.7,color=C['domain'])
        ax.text(2,47,'Current spectrum: 2047 channels; shape + brightness: 66-D',fontsize=8.5)
        ax.scatter(cut,46,s=27,color=C['pure'],zorder=3)
        # Actual time scale; label h=0 separately so it is never mistaken for an input.
        ax.plot([xx(-30),xx(30)],[34,34],color='#7C8589',lw=.7)
        for h in [0,15,30]:
            x=xx(h);ax.scatter(x,34,s=32,color=C['process'],zorder=4)
            ax.text(x,40,f't + {h} s',ha='center',fontsize=8.5,bbox=dict(facecolor='#FCF7EF',edgecolor='none',pad=1))
            ax.text(x,29,'h = '+str(h)+' s',ha='center',va='top',fontsize=8)
        ax.text(2,35,'Sampling interval: 0.5 s',fontsize=8.5)
        ax.text(86,52,'CO and CO'+r'$_2$'+' flow\nLabels only',ha='center',fontsize=9,linespacing=1.4)
        self.box(ax,1,10,48,13,'Process at t: elapsed time + raw oxygen counter\npTO: 5-D; pP: + past-only differences, 7-D',color=C['process'],size=8.5)
        self.box(ax,53,10,48,13,'Candidate inputs: optical / process / fusion\nCurrent fusion: 73-D; historical fusion: 271-D',color=C['final'],size=8.5)
        ax.text(51,3,'Common support starts at frame 60 (29.5 s); input length is candidate-specific.',ha='center',fontsize=8.5)
        self.save(fig,'1','01_temporal_mapping','Causal observations and prediction targets on the measurement clock. Bars show actual past-only window spans. Phase2_H60 is an inherited history candidate with fold-dependent 32, 64 or 112 features; it won 27 traditional-subset decisions but no overall best decisions. The 60-frame common evaluation start is a separate support condition. Targets are raw CO and CO2 observations at h = 0, 15 and 30 s; Q2 statistical lags do not shift these labels.')

    def solver(self):
        fig,ax=plt.subplots(figsize=(7.2,7.4));ax.set(xlim=(0,102),ylim=(0,103));ax.axis('off')
        fig.subplots_adjust(left=.02,right=.99,bottom=.02,top=.985)
        ax.add_patch(Rectangle((1,64),99,38,fc='#F3F7F8',ec='#9AA9AF',lw=.8))
        ax.text(50.5,99,'Training only: 9 heats; inner LOHO = 8 fit + 1 validation',ha='center',fontsize=10)
        self.box(ax,3,80,36,14,'G: global_best\nOptical / process / fusion candidates\nPooled training; score J(G)',color=C['pure'])
        self.box(ax,43,80,55,14,'E: Phase 4 Fusion-Context Selected Candidate\nglobal / equal / reliability / distance / hybrid\ngroup / blend / algorithm stacking; score J(E)',color=C['final'],size=8.3)
        self.box(ax,18,66,65,10,r'$\eta=1\{J(E)<J(G)\}$'+'; ties retain G\nSelect independently for each gas and lead',color='#5F6C73',size=9)
        self.arrow(ax,[(21,80),(21,76)]);self.arrow(ax,[(71,80),(71,76)])
        self.box(ax,18,57,65,6,'Refit chosen models and training-state summaries on 9 heats',size=8.3)
        self.arrow(ax,[(50,66),(50,63)])
        ax.text(50,54.2,'Held-out heat: current observations enter frozen prediction rules',ha='center',fontsize=9)
        self.box(ax,1,35,19,11,'Current input\n'+r'$x_i(t),\ s_i(t)$',color=C['process'])
        self.box(ax,28,45,18,7,'Global prediction G',color=C['pure'],size=8)
        self.box(ax,28,31,18,9,'Expert predictions\n'+r'$f_m(x_i(t))$',color=C['pure'],size=8.5)
        self.box(ax,28,13,18,11,'State distances\n'+r'$D_m(t)=\min_r$'+'\n'+r'$|\!|s_i(t)-b_{mr}|\!|^2/d$',size=8)
        self.box(ax,51,13,19,11,'Training reliability\n'+r'$E_{m,g,h}$',color=C['domain'],size=8.5)
        self.box(ax,51,31,19,9,'Current weights: softmax(u)\n'+r'$u_m=-(D_m+E_m)/\theta$',color=C['domain'],size=7.9)
        self.box(ax,76,31,24,9,'Selected E output\nWeighted experts or other\nlocked context candidate',color=C['final'],size=8)
        self.box(ax,76,45,24,7,r'Final: $(1-\eta)G+\eta E$',color=C['final'],size=8.5)
        # Current observations feed both prediction and state routing.
        self.arrow(ax,[(20,40),(24,40),(24,48.5),(28,48.5)],color=C['process'])
        self.arrow(ax,[(20,38),(24,38),(24,35.5),(28,35.5)],color=C['process'])
        self.arrow(ax,[(20,36),(23,36),(23,18.5),(28,18.5)],color=C['process'])
        self.arrow(ax,[(46,18.5),(48.5,18.5),(48.5,35.5),(51,35.5)])
        self.arrow(ax,[(60.5,24),(60.5,31)])
        self.arrow(ax,[(70,35.5),(76,35.5)])
        self.arrow(ax,[(37,40),(37,42),(81,42),(81,40)])
        self.arrow(ax,[(46,48.5),(76,48.5)])
        self.arrow(ax,[(94,40),(94,45)])
        # Training summaries supply expert reliability, anchors and fixed predictors.
        self.arrow(ax,[(36,57),(36,52)],dashed=True)
        self.arrow(ax,[(47,57),(47,26),(37,26),(37,24)],dashed=True)
        self.arrow(ax,[(47,35.5),(46,35.5)],dashed=True)
        self.arrow(ax,[(72,57),(72,18.5),(70,18.5)],dashed=True)
        ax.text(5,9,'Live inputs: no gas labels; no test-heat fitting',fontsize=8.5,color=C['process'])
        self.box(ax,76,2,24,7,'Held-out labels\n'+r'$y_i(t+h)$',color='#7D8589',size=8.5)
        self.box(ax,76,14,24,7,'Test evaluation only',color='#7D8589',size=8.5)
        self.arrow(ax,[(88,9),(88,14)])
        self.arrow(ax,[(100,48.5),(101,48.5),(101,17.5),(100,17.5)])
        ax.text(2,1.5,'Dashed arrows: fitted models / training-state summaries',fontsize=8,color='#62737A')
        self.save(fig,'2','02_combination_solver','Training-only optimization and held-out inference. G denotes global_best; E is the Phase 4 Fusion-Context Selected Candidate and may itself be global. Current observations feed both expert predictions and state distances; training summaries supply anchors and reliability. The displayed dynamic weighting is one candidate mechanism, not a mandatory operation of every E. Held-out gas labels connect only to final evaluation.')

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
        self.save(fig,'A1','A1_spectral_structure','Original wavelength coverage and two same-frame spectra selected by observable time/oxygen proximity to the heat-equal pooled state center. Absolute intensity is separated from aligned relative spectral shape; vertical guides mark 64 fixed bands. This descriptive comparison uses no gas labels.')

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
        self.save(fig,'A2','A2_cross_heat_transfer','Zero-lead single-source optical transfer. Rows show Ridge, ExtraTrees and LightGBM; each gas uses one full-range color scale shared across model families. Heat IDs identify source and target; dashed lines separate the four 6B heats from the six 6C heats. White diagonal cells are excluded from transfer evaluation.')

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
        self.save(fig,'A3','A3_domain_process_pairs','Paired errors of all ten held-out heats with hist5, Ridge and matched support. Upper panels compare global and hard grid-domain mappings; lower panels keep all optical columns fixed while adding time and cumulative oxygen. Each thin line is one heat; diamonds mark equal-heat mean RMSE. Improvement counts compare the last arm with the first.')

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
        self.save(fig,'A4','A4_representative_predictions','Zero-lead dynamic predictions and signed residuals on common primary support. For each gas, cases are rank 5 (lower median) and rank 10 (maximum) of the final-policy held-out RMSE, with heat ID breaking ties. The fixed no-difference process LightGBM is a separately registered baseline, not a replacement final strategy. No temporal smoothing is applied.')

    def all_heat_curves(self):
        for k,gas in enumerate(['co','co2']):
            fig,axs=plt.subplots(5,2,figsize=(7.2,8.7),sharex=True,sharey=True)
            curves=[self.d.curve(h,gas) for h in HEATS]
            ymax=max(max(z.observed.max(),z.final.max()) for z in curves)*1.16
            xmax=max(z.time_s.max() for z in curves)
            for n,(heat,z) in enumerate(zip(HEATS,curves)):
                ax=axs.flat[n];ax.plot(z.time_s,z.observed,color=C['observed'],lw=.85)
                ax.plot(z.time_s,z.final,color=C['final'],lw=.9)
                rmse=np.sqrt(np.mean(z.final_residual**2))
                ax.set_title(f'({chr(97+n)}) {heat}',pad=7)
                ax.text(.97,.92,f'RMSE {rmse:.2f}',transform=ax.transAxes,ha='right',va='top',fontsize=7.8)
                ax.set(xlim=(0,xmax),ylim=(0,ymax));self.clean(ax)
                if n%2==0:ax.set_ylabel(FLOW)
                if n>=8:ax.set_xlabel('Time (s)')
                # Full-replay values remain cached for appendix support checks.
                self.d.curve(heat,gas,full=True)
            fig.subplots_adjust(left=.085,right=.985,bottom=.065,top=.93,hspace=.55,wspace=.16)
            self.legend(fig,[('Observed',C['observed'],'-'),('Final policy',C['final'],'-')],y=.99)
            self.save(fig,str(3+k),f'0{3+k}_all_heat_{gas}',f'All ten held-out {"CO" if gas=="co" else "CO2"} trajectories at zero lead, in fixed heat order. Only observed and Final-policy outputs are drawn, without smoothing. Panels share the same gas-specific flow scale. Each RMSE uses the same primary source support as the main comparison table.')

    def combination_comparison(self):
        fig,axs=plt.subplots(1,2,figsize=(7.2,3.6));records=[]
        keys=['global_best','fusion_global_compatible','fusion_group','fusion_adaptive','fusion_ensemble_selected','final']
        labels=['G: global best','Compatible global','Grouped context','Adaptive context','E: context-selected','Final rule']
        colors=[C['pure'],C['time'],C['domain'],C['process'],C['final'],'#244B49']
        for c,gas in enumerate(['co','co2']):
            ax=axs[c]
            for n,(key,col) in enumerate(zip(keys,colors)):
                z=self.d.primary.query('candidate == @key and gas == @gas and horizon_s == 0 and evaluation_label == "y"').set_index('outer').loc[HEATS]
                vals=z.rmse.to_numpy();mean=vals.mean()
                ax.scatter(vals,np.full(10,n)+np.linspace(-.13,.13,10),s=13,color=col,alpha=.38)
                ax.scatter(mean,n,s=30,marker='D',color=col,edgecolor='white',lw=.5,zorder=5)
                ax.annotate(f'{mean:.3f}',(mean,n),xytext=(5,-3),textcoords='offset points',fontsize=8)
                records.extend(dict(gas=gas,candidate=key,heat=h,rmse=float(v),macro_rmse=float(mean)) for h,v in zip(HEATS,vals))
            ax.set(yticks=range(len(keys)),yticklabels=labels,xlabel=ERROR);ax.invert_yaxis()
            ax.set_xlim(0,max(self.d.primary.query('gas == @gas and horizon_s == 0 and evaluation_label == "y" and candidate in @keys').rmse)*1.12)
            ax.set_title(f'({chr(97+c)}) '+GAS[gas]+' / global and context strategies',pad=10)
            ax.grid(axis='x',color=C['grid'],lw=.5);ax.set_axisbelow(True)
            ax.tick_params(axis='y',length=0,labelsize=8)
        fig.subplots_adjust(left=.19,right=.97,top=.87,bottom=.16,wspace=.85)
        pd.DataFrame(records).to_csv(P/'tables/plot_main_combinations.csv',index=False)
        self.save(fig,'5','05_combination_comparison','Global, grouped, adaptive, context-selected and Final policies under identical zero-lead support. Faint dots retain all ten heat errors; diamonds and labels show equal-heat means. G and the compatible global are different model pools. E may select a global candidate; Final applies the registered training-only branch decision.')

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
        (P/'notes/论文图表清单.md').write_text('# 第三问论文图表清单\n\n当前正文四小节、五图，附录六图。图1定义输入时钟，图2解释训练内选择与实时路由，图3—4呈现全部十炉，图5比较全局与组合策略。图内英文及数字统一真实Times New Roman，整图图题保留在可编辑正文。\n\n'+
            '\n\n'.join(f"## Figure {r['figure']}\n\n{r['caption']}\n\n位置：{r['placement']}；[PNG](../{r['png']})；[SVG](../{r['png'][:-4]}.svg)；[PDF](../{r['png'][:-4]}.pdf)。" for r in self.entries)+
            '\n\nVIP与H图复用[补充研究图集](../../research/reference_supplement/figures/)，不复制数值或图片。数据来源与本机绘图CSV见[绘图数据清单](../audit/figure_data_manifest.json)。全部十炉原始观测与逐帧绘图值仅存本地缓存，未上传Git。\n')
        print('Five main figures and six appendix figures exported with embedded Times New Roman')


def run():
    f=Figures();f.temporal();f.solver();f.all_heat_curves();f.combination_comparison();f.spectra();f.transfer();f.controlled();f.representative();f.expert_appendix();f.residual_appendix();f.finish()


if __name__=='__main__':run()
