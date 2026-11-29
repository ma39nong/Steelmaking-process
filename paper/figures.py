"""Draw manuscript schematics and plots from frozen result tables; never fit models."""
from pathlib import Path
import sys,json,hashlib,subprocess,textwrap
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path.insert(0,str(ROOT))
from problem2.src.figure_fonts import configure
font_info=configure()
import matplotlib as mpl
mpl.rcParams.update({'font.cursive':['Times New Roman'],'mathtext.cal':'Times New Roman','mathtext.sf':'Times New Roman','mathtext.tt':'Times New Roman'})
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
OUT=P/'figures';OUT.mkdir(exist_ok=True)
blue='#276386';orange='#B55D28';green='#37795C';grey='#5C6267'
entries=[]
def save(fig,name,sources=()):
 fig.canvas.draw()
 for ext in ['png','svg','pdf']:fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
 plt.close(fig)
 fonts=subprocess.check_output(['pdffonts',str(OUT/(name+'.pdf'))],text=True)
 assert all('TimesNewRoman' in line and ' yes ' in line for line in fonts.splitlines()[2:]),fonts
 entries.append({'name':name,'sources':[{'path':s,'sha256':hashlib.sha256((ROOT/s).read_bytes()).hexdigest()} for s in sources],'fonts':fonts})
def canvas(h):
 fig,ax=plt.subplots(figsize=(7.2,h));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');return fig,ax
def box(ax,x,y,w,h,label,color=blue,fs=9):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.012',lw=.8,ec=color,fc='#F6F8FA'))
 label='\n'.join('\n'.join(textwrap.wrap(line,width=max(15,int(w*ax.figure.get_figwidth()*72*.75/(fs*.50))))) for line in label.split('\n'))
 ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fs,color='#20272C')
def arrow(ax,a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color=grey,lw=.8))
# Three parallel tasks share data coordinates, without a reconstructed-input pipeline.
fig=plt.figure(figsize=(7.2,3.5));ax=fig.add_axes([.01,.01,.98,.98])
ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
ink='#263D57';fill='#F1F5F9';band='#DCE7F1'
def frame(x,y,w,h,fc=fill,lw=.9,dashed=False):
 patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.004,rounding_size=0.014',
                     lw=lw,ec=ink,fc=fc,linestyle=(0,(5,3)) if dashed else '-')
 ax.add_patch(patch)
def text(x,y,label,size=10,bold=False,italic=False):
 ax.text(x,y,label,ha='center',va='center',fontsize=size,color='#17222E',
         fontweight='bold' if bold else 'normal',fontstyle='italic' if italic else 'normal')
def link(points,head=False):
 xs,ys=zip(*points);ax.plot(xs,ys,color=ink,lw=1.05,solid_capstyle='round')
 if head:
  ax.annotate('',xy=points[-1],xytext=points[-2],arrowprops=dict(arrowstyle='-|>',mutation_scale=8,lw=1.05,color=ink,shrinkA=0,shrinkB=0))
frame(.06,.868,.88,.115)
text(.5,.943,'Ten heats  ·  13,589 frames  ·  0.5 s sampling',11.5,True)
text(.5,.900,'Flame spectra and process records',10.5)
centers=[.166,.5,.834];width=.312
link([(.5,.860),(.5,.826)])
link([(centers[0],.826),(centers[-1],.826)])
tasks=[('Q1: Spectral reconstruction',[
 'Multi-evidence\nanomaly detection','Robust low-rank\ncompletion',
 r'Continuous spectral'+ '\n'+r'function $I(t,\lambda)$']),
 ('Q2: Process analysis',[
 'Signal reconstruction\n(oxygen, CO, CO$_2$)','Differentiation\nand integration',
 'Process dynamics\n(trend, increment, delay)']),
 ('Q3: Causal prediction',[
 'Current and past inputs\n(spectra and process)','Training-only selection\n(global / ensemble)',
 'Cross-heat prediction\n(CO / CO$_2$, 0 / 15 / 30 s)'])]
for center,(title,labels) in zip(centers,tasks):
 x=center-width/2
 link([(center,.826),(center,.785)],True)
 frame(x,.257,width,.520,'white',.9,True)
 frame(x+.008,.707,width-.016,.056,band,0)
 text(center,.735,title,9.7,True,True)
 for j,label in enumerate(labels):
  y=.585-j*.147
  frame(x+.015,y,width-.030,.099)
  text(center,y+.0495,label,9.5)
  if j<2:link([(center,y-.011),(center,y-.037)],True)
 link([(center,.248),(center,.208)])
link([(centers[0],.208),(centers[-1],.208)])
link([(.5,.208),(.5,.165)],True)
frame(.05,.030,.90,.123)
text(.5,.105,'Continuous characterization, process understanding and',11,True)
text(.5,.063,'cross-heat flue-gas prediction',11,True)
save(fig,'framework')
# Matplotlib path lines carry insignificant trailing spaces; keep the source clean.
framework_svg=OUT/'framework.svg'
framework_svg.write_text('\n'.join(line.rstrip() for line in framework_svg.read_text().splitlines())+'\n')
# Preserve the three user-supplied English flowcharts byte-for-byte.
from PIL import Image
import base64
import pymupdf as fitz
for entry in [{'name': 'q1_workflow', 'sources': [], 'origin': 'User-supplied 三问流程图_英文版(1)/Question_1_flowchart.png', 'image_sha256': '22d17d0d4802258ea6182b9189365d3a0212810bf64d1bb439e3de076e21b0a4', 'rendering': 'Original PNG preserved byte-for-byte. PDF/SVG embed original image losslessly; no redraw, resampling or invented detail.'}, {'name': 'q2_workflow', 'sources': [], 'origin': 'User-supplied 三问流程图_英文版(1)/Question_2_flowchart.png', 'image_sha256': '7eb613bb3648b1730543bd462baa7233dadf493f9b556f402900bfa132135380', 'rendering': 'Original PNG preserved byte-for-byte. PDF/SVG embed original image losslessly; no redraw, resampling or invented detail.'}, {'name': 'q3_workflow', 'sources': [], 'origin': 'User-supplied 三问流程图_英文版(1)/Question_3_flowchart.png', 'image_sha256': 'f79cced209168502f577f59b53d382f3e3979fb95320929da477f0180708b36f', 'rendering': 'Original PNG preserved byte-for-byte. PDF/SVG embed original image losslessly; no redraw, resampling or invented detail.'}]:
 name=entry['name'];original=OUT/(name+'.png');data=original.read_bytes();im=Image.open(original);w,h=im.size
 assert hashlib.sha256(data).hexdigest()==entry['image_sha256']
 document=fitz.open(stream=data,filetype='png');(OUT/(name+'.pdf')).write_bytes(document.convert_to_pdf())
 (OUT/(name+'.svg')).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" xlink:href="data:image/png;base64,{base64.b64encode(data).decode()}"/></svg>\n')
 entries.append(entry)
src='problem2/final/relationships/pooled_trends.csv';d=pd.read_csv(ROOT/src);p=np.linspace(0,1,250)
fig,axs=plt.subplots(2,2,figsize=(7.2,4.7),constrained_layout=True)
for ax,(key,title,unit) in zip(axs.flat,[('co_instantaneous','(a) CO flow','Flow (m$^3$/s)'),('co2_instantaneous','(b) CO$_2$ flow','Flow (m$^3$/s)'),('co_cumulative','(c) CO emission','Volume (m$^3$)'),('co2_cumulative','(d) CO$_2$ emission','Volume (m$^3$)')]):
 for deg,c,ls in [(1,orange,'--'),(2,blue,'-')]:
  r=d[(d.relation==key)&(d.degree==deg)].iloc[0];ax.plot(p,r.c0+r.c1*p+r.c2*p*p,c=c,ls=ls,label='Linear' if deg==1 else 'Quadratic')
 ax.set(title=title,xlabel='Oxygen progress',ylabel=unit);ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=8)
save(fig,'q2_progress_fits',[src])
src='problem2/final/delay_audit/accepted_windows.csv';d=pd.read_csv(ROOT/src)
fig,axs=plt.subplots(1,2,figsize=(7.2,2.8),constrained_layout=True)
for ax,g,title in zip(axs,['co','co2'],['(a) CO','(b) CO$_2$']):
 for a,b,c in [(1.988,4.652,'#EDF4F8'),(4.652,5.199,'#FBF3E9'),(5.199,15.090,'#EDF5EE')]:ax.axvspan(a,b,color=c,zorder=0)
 z=d[d.gas==g];ax.scatter(z.flow_m3_s,z.best_delay_s,c=blue,s=22,edgecolors='white',lw=.4)
 ax.axvline(4.652,color=grey,lw=.5);ax.axvline(5.199,color=grey,lw=.5)
 for a,b in [(1.988,4.652),(4.652,5.199),(5.199,15.091)]:
  q=z[(z.flow_m3_s>=a)&(z.flow_m3_s<b)]
  if len(q):ax.scatter(q.flow_m3_s.median(),q.best_delay_s.median(),marker='D',s=36,color=orange,zorder=4)
 ax.set(title=title,xlabel='Oxygen flow (m$^3$/s)',ylabel='Candidate delay (s)',ylim=(0,60));ax.grid(axis='y',alpha=.15)
 ax.text(.98,.95,f'n = {len(z)} windows\nH = {z.heat_id.nunique()} heats',ha='right',va='top',transform=ax.transAxes,fontsize=8)
save(fig,'q2_delay_strata',[src])
src='problem3/results/band_zero_lag_summary.csv';d=pd.read_csv(ROOT/src);bands=d[d.feature.str.endswith('nm')].feature.drop_duplicates().tolist()
fig,axs=plt.subplots(1,2,figsize=(7.2,3.0),constrained_layout=True)
for ax,g,title in zip(axs,['co','co2'],['(a) CO','(b) CO$_2$']):
 for i,b in enumerate(bands):
  z=d[(d.gas==g)&(d.feature==b)].set_index('mode');a=z.loc['raw','median_r'];v=z.loc['detrended','median_r'];ax.plot([i,i],[a,v],color='#B6BBC1',lw=1)
 for mode,c,m,l in [('raw',orange,'o','Raw'),('detrended',blue,'s','Detrended')]:
  z=d[(d.gas==g)&(d['mode']==mode)].set_index('feature');ax.scatter(range(len(bands)),[z.loc[b,'median_r'] for b in bands],color=c,marker=m,s=24,label=l,zorder=3)
 ax.set(title=title,ylabel='Heat-median Pearson r',ylim=(-.3,.55));ax.set_xticks(range(len(bands)),[b.replace('nm','') for b in bands],rotation=45,ha='right');ax.set_xlabel('Wavelength band (nm)');ax.axhline(0,color=grey,lw=.5);ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.15)
save(fig,'q3_band_association',[src])
# Preserve the colleague's original Word figure; do not redraw.
original=OUT/'q3_history_features.png';data=original.read_bytes();im=Image.open(original);w,h=im.size
im.convert('RGB').save(OUT/'q3_history_features.pdf',resolution=180)
(OUT/'q3_history_features.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" xlink:href="data:image/png;base64,{base64.b64encode(data).decode()}"/></svg>\n')
entries.append({'name': 'q3_history_features', 'sources': [], 'origin': 'User-provided colleague DOCX: word/media/image12.png', 'image_sha256': '4e9d3ab4e634685b7acb2274e30889179b9299094a7c08bb21b696a5fc08b82a', 'rendering': 'Original Word PNG preserved byte-for-byte at user request; PDF/SVG are image containers.'})
assert hashlib.sha256(data).hexdigest()==entries[-1]['image_sha256']
# Preserve the colleague's original Word figure; do not redraw.
original=OUT/'q3_fusion_features.png';data=original.read_bytes();im=Image.open(original);w,h=im.size
im.convert('RGB').save(OUT/'q3_fusion_features.pdf',resolution=180)
(OUT/'q3_fusion_features.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" xlink:href="data:image/png;base64,{base64.b64encode(data).decode()}"/></svg>\n')
entries.append({'name': 'q3_fusion_features', 'sources': [], 'origin': 'User-provided colleague DOCX: word/media/image13.png', 'image_sha256': 'fa8058eb33e4c5a02b26b37ede69af382f67bf48e8c70694b3aa4a50b7e36c5f', 'rendering': 'Original Word PNG preserved byte-for-byte at user request; PDF/SVG are image containers.'})
assert hashlib.sha256(data).hexdigest()==entries[-1]['image_sha256']
(P/'figure_manifest.json').write_text(json.dumps({'font_configuration':font_info,'figures':entries},indent=2)+'\n')
print(f'{len(entries)} figures exported with embedded Times New Roman')
