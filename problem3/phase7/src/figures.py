"""Focused mechanism figures, with every plotted heat and original table retained."""
import importlib.util,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from .data import P
from problem3.continuous.src.common import dump
from problem3.src.io import frozen_path,sha256
spec=importlib.util.spec_from_file_location('phase7fonts',frozen_path('q2','problem2/src/figure_fonts.py'));fonts=importlib.util.module_from_spec(spec);spec.loader.exec_module(fonts);font_info=fonts.configure()
import matplotlib.pyplot as plt
INDEX=[];F=P/'figures'
def save(fig,name,caption,paths):
    for suffix in ['png','svg','pdf']:
        p=F/(name+'.'+suffix);fig.savefig(p,dpi=220,bbox_inches='tight')
        if suffix=='svg':p.write_text('\n'.join(s.rstrip() for s in p.read_text().splitlines())+'\n')
    plt.close(fig);font=subprocess.check_output(['pdffonts',str(F/(name+'.pdf'))],text=True);assert 'TimesNewRoman' in font and ' yes ' in font;INDEX.append(dict(name=name,caption=caption,data=[str(p) for p in paths],pdf_fonts=font))
def run():
    a=pd.read_csv(P/'results/A_outer_metrics.csv');a=a[a.evaluation_label.eq('y')&a.horizon_s.eq(0)];macro=pd.read_csv(P/'results/A_macro_metrics.csv');pair=pd.read_csv(P/'results/paired_comparisons.csv');b=pd.read_csv(P/'results/B_outer_metrics.csv');b=b[b.evaluation_label.eq('y')];names=['policy_A0','policy_A1','policy_A2','policy_A3','policy_A_selected'];labels=['Global','KMeans soft','Hard grid domain','Partial sharing','Inner-selected method'];fig,axs=plt.subplots(2,2,figsize=(7.2,6.1),layout='constrained')
    for row,feature in enumerate(['hist5','shape_bright']):
        for col,gas in enumerate(['co','co2']):
            ax=axs[row,col]
            for i,n in enumerate(names):
                v=a[a.feature.eq(feature)&a.gas.eq(gas)&a.candidate.eq(n)].rmse;ax.scatter(v,np.full(10,i),color='#7598b6',s=10,alpha=.65);ax.scatter(v.mean(),i,marker='D',color='#b05f4d',s=28)
            ax.set(title=feature+' / '+gas.upper(),yticks=range(5),yticklabels=labels,xlabel='RMSE (m3/s)');ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    save(fig,'01_A_method_comparison','Zero lead, ten outer heats. Blue points: individual heat; red diamond: equal-heat mean. Every policy uses only inner whole-heat validation. hist5 is the primary expression; shape_bright is a prespecified sensitivity control. Both use identical expressions across A0-A3.',[P/'results/A_outer_metrics.csv'])
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.6),layout='constrained')
    for ax,gas in zip(axs,['co','co2']):
        q=pair[pair.feature.eq('hist5')&pair.gas.eq(gas)&pair.horizon_s.eq(0)&pair.baseline.eq('policy_A0')&pair.candidate.isin(names[1:])].set_index('candidate').loc[names[1:]];x=q.mean_gain_percent.to_numpy();ax.errorbar(x,np.arange(4),xerr=np.array([x-q.ci_low,q.ci_high-x]),fmt='o',color='#008e82',capsize=3);ax.axvline(0,color='#777',lw=.7);ax.set(title=gas.upper(),yticks=range(4),yticklabels=labels[1:],xlabel='Paired RMSE gain over global (%)');ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    save(fig,'02_A_paired_gains','Primary hist5, zero lead. Mean of ten per-heat percentage gains with 2000-resample descriptive heat-bootstrap intervals. All ten heat-deletion results are retained; no special handling of any single heat.',[P/'results/paired_comparisons.csv',P/'results/leave_one_heat_sensitivity.csv'])
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.8),layout='constrained');control_names=['policy_A0','policy_C_process_TO','policy_C_optical_TO','policy_C_process_flow','policy_C_optical_flow'];control_labels=['Spectrum','Time + oxygen','Spectrum + T/O','T/O + flow','Spectrum + T/O/flow']
    for ax,gas in zip(axs,['co','co2']):
        for i,n in enumerate(control_names):
            v=a[a.feature.eq('hist5')&a.gas.eq(gas)&a.candidate.eq(n)].rmse;ax.scatter(v,np.full(len(v),i),s=10,alpha=.65,color='#87a4bc');ax.scatter(v.mean(),i,marker='D',s=30,color='#c38343')
        ax.set(title=gas.upper(),yticks=range(5),yticklabels=control_labels,xlabel='RMSE (m3/s)');ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    save(fig,'03_matched_input_addition','Whole-heat nested Ridge comparison, zero lead. Optical columns and hist5 history are identical before and after process addition; all arms tune lambda on the same grid. Flow denotes causal2s/10s oxygen differences. The separate single-source controlled matrix is in matched_single_source_transfer.csv.',[P/'results/A_outer_metrics.csv',P/'results/matched_transfer_summary.csv'])
    geometry=pd.read_csv(P/'results/A3_correction_geometry.csv');geometry=geometry[geometry.feature.eq('hist5')&geometry.horizon_s.eq(0)];fig,axs=plt.subplots(2,2,figsize=(7.2,5.6),layout='constrained');heats=sorted(geometry.outer.unique())
    for col,gas in enumerate(['co','co2']):
        q=geometry[geometry.gas.eq(gas)].set_index('outer').loc[heats];scale=q.base_mse;axs[0,col].bar(np.arange(10)-.18,100*q.linear_mse_change/scale,width=.36,color='#008f85',label='Alignment term');axs[0,col].bar(np.arange(10)+.18,100*q.squared_mse_change/scale,width=.36,color='#c4874b',label='Correction energy');axs[0,col].axhline(0,color='#777',lw=.7);axs[0,col].set(title=gas.upper(),ylabel='Change / base MSE (%)',xticks=range(10),xticklabels=range(1,11))
        axs[1,col].plot(range(1,11),q.inner_gain_same_alpha_percent,'o-',color='#587ea7',label='Inner mean gain');axs[1,col].plot(range(1,11),q.outer_gain_same_alpha_percent,'s-',color='#ad6553',label='Outer gain');axs[1,col].axhline(0,color='#777',lw=.7);axs[1,col].set(xlabel='Held-out heat index',ylabel='RMSE gain (%)',xticks=range(1,11));axs[1,col].grid(alpha=.2)
    axs[0,0].legend(fontsize=7);axs[1,0].legend(fontsize=7);save(fig,'04_correction_error_geometry','For the selected A3 correction, compare against global at the same lambda. Before clipping, MSE change equals -2 gamma E[e delta] + gamma^2 E[delta^2]. The first term rewards alignment; the second penalizes correction amplitude. Clipping changes are saved separately. Heat indices use sorted official heat IDs.',[P/'results/A3_correction_geometry.csv'])
    gates=pd.read_csv(P/'results/B_gate_decisions.csv');choices=pd.read_csv(P/'results/B_choices.csv');fig,axs=plt.subplots(1,2,figsize=(7.2,3.9),layout='constrained')
    for ax,gas in zip(axs,['co','co2']):
        for i,n in enumerate(['process','policy_state','policy_B']):
            v=b[b.gas.eq(gas)&b.candidate.eq(n)].sort_values('outer');ax.plot(range(1,11),v.rmse,'o-',lw=1,ms=3,label=['Process baseline','State residual control','Gated optical residual'][i])
        q=choices[choices.gas.eq(gas)].set_index('outer').loc[heats];positions=np.where(q.triggered)[0]+1
        for x in positions:ax.axvspan(x-.15,x+.15,color='#cba56e',alpha=.25)
        ax.set(title=gas.upper(),xlabel='Held-out heat index',ylabel='RMSE (m3/s)',xticks=range(1,11));ax.grid(alpha=.2)
    axs[0].legend(fontsize=7);save(fig,'05_B_trigger_and_predictions','All ten outer heats at zero lead. Shading marks outputs for which training-only signal and gain gates triggered an optical correction. Otherwise the method is exactly the process baseline. Two CO2 outputs trigger; no CO output triggers. Inner gain gates also compare against a state-only residual calibration control.',[P/'results/B_outer_metrics.csv',P/'results/B_gate_decisions.csv',P/'results/B_choices.csv'])
    from PIL import Image,ImageDraw,ImageFont
    preview=Image.new('RGB',(1800,1500),'white');draw=ImageDraw.Draw(preview);font=ImageFont.truetype(font_info['fonts'][0]['file'],20)
    for i,r in enumerate(INDEX):
        im=Image.open(F/(r['name']+'.png')).convert('RGB');im.thumbnail((590,700));preview.paste(im,((i%3)*600+(600-im.width)//2,(i//3)*750+35));draw.text(((i%3)*600+5,(i//3)*750+5),r['name'],fill='black',font=font)
    preview.save(F/'layout_preview.png');dump(P/'audit/figure_fonts.json',font_info);dump(P/'audit/figure_index.json',INDEX);(F/'captions.md').write_text('\n\n'.join('**'+r['name']+'**\n\n'+r['caption'] for r in INDEX)+'\n');dump(P/'audit/plot_data_manifest.json',[dict(path=p,sha256=sha256(p)) for p in sorted({p for r in INDEX for p in r['data']})]);print('Phase7 figures',len(INDEX))
if __name__=='__main__':run()
