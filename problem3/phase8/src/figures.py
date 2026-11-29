"""Two manuscript-specific figures and an index referencing existing formal figures."""
import importlib.util,json,subprocess,os
from pathlib import Path
import numpy as np
import pandas as pd
from .collect import BASE,P,dump,sha
from problem3.src.io import frozen_path
spec=importlib.util.spec_from_file_location('phase8_fonts',frozen_path('q2','problem2/src/figure_fonts.py'));fonts=importlib.util.module_from_spec(spec);spec.loader.exec_module(fonts);font_info=fonts.configure()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def save(fig,name):
    for ext in ['png','svg','pdf']:
        path=P/'figures'/f'{name}.{ext}';fig.savefig(path,dpi=220,bbox_inches='tight')
        if ext=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)
    info=subprocess.check_output(['pdffonts',str(P/'figures'/f'{name}.pdf')],text=True)
    assert 'TimesNewRoman' in info and ' yes ' in info
    return info

def run():
    audit=[]
    fig,ax=plt.subplots(figsize=(7.2,4.5));ax.set(xlim=(0,12),ylim=(0,8));ax.axis('off')
    def box(x,y,w,h,text,color='#eaf0f7'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05',fc=color,ec='#5e7588',lw=.9));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8.8)
    def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=.9,color='#617782'))
    box(.2,6.9,5.3,.8,'Current and past spectra\n2047 physical wavelength channels');box(6.5,6.9,5.3,.8,'Observable process state\nElapsed time and oxygen counter')
    box(.2,5.55,5.3,.75,'Causal spectral features\nShape, brightness, history and wavelength FFT');box(6.5,5.55,5.3,.75,'Causal process features\nTime / counter powers and left differences')
    arrow((2.85,6.9),(2.85,6.3));arrow((9.15,6.9),(9.15,6.3))
    for x,title in [(0.2,'Optical predictor'),(4.35,'Process predictor'),(8.5,'Fusion predictor')]:box(x,4.1,3.3,.75,title,'#dfeeea')
    arrow((2.0,5.55),(1.85,4.85));arrow((8.0,5.55),(6,4.85));arrow((4.6,5.55),(9.4,4.85));arrow((10.6,5.55),(10.4,4.85))
    box(.6,2.65,4.8,.8,'Global pooled models',' #eef1f7'.strip());box(6.6,2.65,4.8,.8,'Whole-heat and grouped experts','#eef1f7')
    for x in [1.85,6,10.15]:ax.plot([x,x],[4.1,3.8],color='#617782',lw=.9)
    ax.plot([1.85,10.15],[3.8,3.8],color='#617782',lw=.9)
    arrow((3,3.8),(3,3.45));arrow((9,3.8),(9,3.45))
    box(2.2,1.25,7.6,.8,'Training-only model and combination selection\nIndependent choices for each gas and prediction lead','#e0eeea')
    arrow((3,2.65),(4.2,2.05));arrow((9,2.65),(7.8,2.05));arrow((6,1.25),(6,.55));ax.text(6,.25,'CO / CO2 prediction and held-out-heat evaluation',ha='center',fontsize=9)
    audit.append(dict(name='01_prediction_framework',pdf_fonts=save(fig,'01_prediction_framework')))
    z=pd.read_csv(BASE/'phase7/results/A_outer_metrics.csv');z=z[z.feature.eq('hist5')&z.horizon_s.eq(0)&z.evaluation_label.eq('y')]
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.1),layout='constrained')
    for r,(keys,labels) in enumerate([(['policy_A0','policy_A1','policy_A2','policy_A3'],['Global','KMeans groups','Grid domain','Partial sharing']),(['policy_A0','policy_C_process_TO','policy_C_optical_TO'],['Spectrum','Time + oxygen','Spectrum + process'])]):
        for c,gas in enumerate(['co','co2']):
            ax=axs[r,c]
            for i,key in enumerate(keys):
                v=z[z.candidate.eq(key)&z.gas.eq(gas)].rmse
                ax.scatter(v,np.full(len(v),i),s=11,alpha=.65,color='#789ab3');ax.scatter(v.mean(),i,s=30,marker='D',color='#ad6250')
            ax.set(yticks=range(len(keys)),yticklabels=labels,xlabel='RMSE (m3/s)',title=('Domain mapping / ' if r==0 else 'Matched input / ')+gas.upper());ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    audit.append(dict(name='02_controlled_domain_and_process',pdf_fonts=save(fig,'02_controlled_domain_and_process')))
    figures=[
      ('1','正文','phase8/figures/01_prediction_framework','Causal prediction and training-only strategy selection. Controlled domain and residual studies are evaluated separately.','phase8/tables/model_registry.csv'),
      ('2','正文','final/figures/03_transfer_spectral','Single-source optical transfer matrices at zero lead. Diagonal cells are excluded. All ten target heats are retained.','phase4/results/transfer.csv'),
      ('3','正文','phase8/figures/02_controlled_domain_and_process','Fixed hist5 and Ridge, zero lead. Upper panels compare domain mappings; lower panels isolate process addition. Blue points denote heats and red diamonds denote equal-heat means.','phase7/results/A_outer_metrics.csv'),
      ('4','正文','final/figures/09_ensemble_comparison','Heat-wise ensemble gains against compatible global models. Each scenario uses its own registered input conditions.','final/tables/plot_ensemble_gains.csv'),
      ('5','正文','final/figures/02_lead_and_increment','Prediction errors at matched source times (upper panels); paired final-policy gains over the process policy (lower panels). Each lead uses corresponding target-time labels.','final/tables/comparison_macro.csv'),
      ('A1','附录','final/figures/04_all_heat_curves_1','All-ten-heat packet replay, heats 1 to 5. Gray regions denote the final 60 seconds outside primary support.','final/audit/prediction_csv_manifest.json'),
      ('A2','附录','final/figures/04_all_heat_curves_2','All-ten-heat packet replay, heats 6 to 10. Gray regions denote the final 60 seconds outside primary support.','final/audit/prediction_csv_manifest.json')]
    rows=[]
    for number,where,name,caption,data in figures:
        path=BASE/(name+'.png');assert path.exists()
        rows.append(dict(figure=number,placement=where,png=os.path.relpath(path,P),source_figure=name,caption=caption,data_source=data,image_sha256=sha(path),data_sha256=sha(BASE/data)))
    pd.DataFrame(rows).to_csv(P/'tables/figure_registry.csv',index=False)
    # A single inspection preview for the two newly generated figures.
    from PIL import Image,ImageDraw,ImageFont
    preview=Image.new('RGB',(1600,720),'white');draw=ImageDraw.Draw(preview);font=ImageFont.truetype(font_info['fonts'][0]['file'],20)
    for i,name in enumerate(['01_prediction_framework','02_controlled_domain_and_process']):
        im=Image.open(P/'figures'/(name+'.png')).convert('RGB');im.thumbnail((780,670));preview.paste(im,(i*800+(800-im.width)//2,40));draw.text((i*800+15,8),name,font=font,fill='black')
    preview.save(P/'figures/layout_preview.png');dump(P/'audit/figure_fonts.json',dict(shared_config=font_info,new_figures=audit))
    (P/'notes/论文图表清单.md').write_text('# 第三问论文图表清单\n\n主文使用五张图，附录保留覆盖全部十炉的两张预测曲线图。已有正式图直接引用原路径，新绘图只调整论文组织，不改变数据。\n\n'+'\n\n'.join(f"## Figure {r['figure']}\n\n{r['caption']}\n\n位置：{r['placement']}；[图像](../../{r['source_figure']}.png)；[数据](../../{r['data_source']})。" for r in rows)+'\n')
    print('Two new figures exported; seven manuscript figures indexed')

if __name__=='__main__':run()
