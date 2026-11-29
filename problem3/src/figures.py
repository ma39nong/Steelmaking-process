"""Publication-width exploratory figures; actual Times New Roman, embedded PDFs."""
import importlib.util,json,subprocess,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .io import ROOT,CACHE,frozen_path,sha256
FIG=ROOT/'problem3/figures';RES=ROOT/'problem3/results';PC=ROOT/'problem3/research/cache'
COL=['#176B87','#C56144','#7D8541'];manifest=[]

def records(name):
    return list(csv.DictReader((RES/(name+'.csv')).open()))

def save(fig,name,source):
    for axes in fig.axes:
        for collection in axes.collections:
            collection.set_rasterized(False)
            if type(collection).__name__=='QuadMesh':collection.set_edgecolor('face');collection.set_linewidth(.1)
    fig.savefig(FIG/(name+'.png'),dpi=320,facecolor='white')
    fig.savefig(FIG/(name+'.svg'),facecolor='white',metadata={'Date':None})
    svg_path=FIG/(name+'.svg');svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines())+'\n')
    fig.savefig(FIG/(name+'.pdf'),facecolor='white',metadata={'CreationDate':None})
    fonts=subprocess.check_output(['pdffonts',str(FIG/(name+'.pdf'))],text=True)
    rows=fonts.splitlines()[2:]
    if not rows or any(r.split()[-5]!='yes' for r in rows) or any('TimesNewRoman' not in r.replace('-','') for r in rows):raise RuntimeError('unexpected PDF font: '+fonts)
    (FIG/(name+'_fonts.txt')).write_text(fonts)
    manifest.append(dict(id=name,source=source,width_inches=fig.get_figwidth(),height_inches=fig.get_figheight(),pdf_fonts_embedded=True))
    plt.close(fig)

def tidy(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.16,lw=.5)

def run():
    spec=importlib.util.spec_from_file_location('frozen_q2_fonts',frozen_path('q2','problem2/src/figure_fonts.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    font=m.configure();font['inherited_source']='80649ff:problem2/src/figure_fonts.py';font['source_sha256']=sha256(frozen_path('q2','problem2/src/figure_fonts.py'));font['math_fallback_used']=False
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.titlepad':8,'savefig.bbox':'tight','svg.hashsalt':'problem3-phase1'})
    FIG.mkdir(exist_ok=True)
    (FIG/'font_audit.json').write_text(json.dumps(font,indent=2)+'\n')
    # F01 scope, visibly separates accepted inputs from candidates.
    f,ax=plt.subplots(figsize=(7.2,3.5));ax.set(xlim=(0,10),ylim=(0,6));ax.axis('off')
    boxes=[(.2,4.2,2.8,1.2,'Q1: flame spectra\nRaw counts + actual wavelength\nOffline reconstruction: comparison'),(3.5,4.2,2.8,1.2,'Q2: process signals\nCO / CO2 flow (m3/s)\nOxygen + sparse delay evidence'),(6.9,4.2,2.8,1.2,'Shared measurement axis\nSequence -> relative time\nTen complete heats'),(.2,2.1,4.4,1.1,'Phase 1: descriptive evidence\nQuality / distribution / wavelength-lag correlation'),(5.2,2.1,4.5,1.1,'Real-time information contract\nSpectra at or before t -> gas measured at t + tau\nPrediction lead is not a transport-delay label'),(.2,.2,9.5,1.1,'Future phases (candidates; no training in Phase 1)\nSpectral representation -> time mapping -> regression -> heat-model combination\nOuter leave-one-heat-out; all selection inside training heats')]
    for x,y,w,h,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',lw=.8,edgecolor='#457787',facecolor='#F3F7F8'));ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=8)
    for start,end in [((1.6,4.1),(2.4,3.3)),((4.9,4.1),(3.2,3.3)),((8.3,4.1),(7.5,3.3)),((2.4,2),(4.1,1.4)),((7.5,2),(6.1,1.4))]:ax.annotate('',end,start,arrowprops={'arrowstyle':'->','lw':.9,'color':'#457787'})
    save(f,'F01_framework','Frozen Q1/Q2 handoff definitions; protocol.md')
    heats=[r['heat_id'] for r in records('heat_statistics')]
    f,axs=plt.subplots(5,2,figsize=(7.2,10.1),sharex=True,sharey=True,layout='constrained')
    for i,(h,ax) in enumerate(zip(heats,axs.flat)):
        z=np.load(PC/f'{h}_plot.npz');t=z['time'];ax.plot(t,z['co_raw'],c=COL[0],lw=.9,label='CO');ax.plot(t,z['co2_raw'],c=COL[1],lw=.9,label='CO2')
        twin=ax.twinx();twin.plot(t,z['total']/1e4,c=COL[2],lw=.65,alpha=.7,label='Spectral mean');twin.set_ylim(0,6);twin.spines[['top']].set_visible(False);twin.tick_params(axis='y',labelsize=7,colors=COL[2])
        ax.set_title(f'({chr(97+i)}) {h}',fontsize=9);ax.set(xlim=(0,800),ylim=(0,68));tidy(ax)
        if i%2==0:ax.set_ylabel('Gas flow (m3/s)')
        else:twin.set_ylabel('Spectral mean (10^4 counts)',color=COL[2],fontsize=8)
        if i==0:ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=7);twin.legend(loc='upper right',frameon=False,fontsize=7)
        if i>=8:ax.set_xlabel('Time (s)')
    save(f,'F02_ten_heat_overview','Per-heat _plot.npz from raw spectra and Q2 raw gas; physical time axes')
    z=np.load(RES/'distribution_summary.npz');grid=z['wavelength'];spectra=z['mean_spectra'];angle=z['angle_deg']
    f,axs=plt.subplots(2,2,figsize=(7.2,6.1),layout='constrained')
    for k,inds in enumerate([range(4),range(4,10)]):
        ax=axs[0,k]
        for i in inds:ax.plot(grid,spectra[i]/1e4,lw=.8,label=heats[i])
        ax.set_title(f'({chr(97+k)}) '+['6B heats','6C heats'][k]);ax.set(xlabel='Wavelength (nm)',ylabel='Mean intensity (10^4 counts)');ax.legend(frameon=False,fontsize=7,ncol=2);tidy(ax)
    ax=axs[1,0];im=ax.pcolormesh(np.arange(11)-.5,np.arange(11)-.5,angle,cmap='cividis',vmin=0,shading='flat');ax.invert_yaxis();ax.set_aspect('equal');ax.set_xticks(range(10),[h[2:] for h in heats],rotation=90,fontsize=7);ax.set_yticks(range(10),[h[2:] for h in heats],fontsize=7);ax.set_title('(c) Mean-spectrum angle');f.colorbar(im,ax=ax,label='Angle (deg)',fraction=.045)
    ax=axs[1,1]
    for i,h in enumerate(heats):
        v=np.sort(np.load(PC/f'{h}_plot.npz')['total']);ax.plot(v/1e4,np.arange(1,len(v)+1)/len(v),lw=.8,label=h)
    ax.set(xlabel='Spectral mean (10^4 counts)',ylabel='Empirical cumulative fraction');ax.set_title('(d) Brightness distributions');tidy(ax)
    save(f,'F03_cross_heat_distribution','distribution_summary.npz; means interpolated only within common physical wavelength range; per-heat raw brightness')
    curves=records('association_curves')
    f,axs=plt.subplots(2,2,figsize=(7.2,5.7),layout='constrained')
    # Fixed first heat and strongest detrended brightness-CO2 case (selection is descriptive and disclosed).
    for row,h in enumerate(['6B03205','6C02059']):
        z=np.load(PC/f'{h}_plot.npz');ax=axs[row,0]
        for key,label,color in [('total','Spectral mean',COL[2]),('co_raw','CO',COL[0]),('co2_raw','CO2',COL[1])]:
            v=z[key];ax.plot(z['time'],(v-v.mean())/v.std(),color=color,lw=.8,label=label)
        ax.set_title(f'({chr(97+row*2)}) {h}: unshifted');ax.set(xlabel='Time (s)',ylabel='Within-heat z score');tidy(ax)
        if row==0:ax.legend(frameon=False,ncol=3,fontsize=7,loc='lower right')
        ax=axs[row,1]
        for gas,color in [('co',COL[0]),('co2',COL[1])]:
            for mode,ls in [('raw',':'),('detrended','-')]:
                rr=[r for r in curves if r['heat_id']==h and r['gas']==gas and r['feature']=='brightness' and r['mode']==mode]
                ax.plot([float(r['lag_s']) for r in rr],[float(r['r']) for r in rr],c=color,ls=ls,lw=1,label=gas.upper()+' '+mode)
        ax.axvline(0,c='gray',lw=.6);ax.axhline(0,c='gray',lw=.6);ax.set_title(f'({chr(98+row*2)}) Current spectrum vs. shifted gas',fontsize=9);ax.set(xlabel='Lag (s); positive = future gas',ylabel='Pearson r',ylim=(-.75,.75));tidy(ax)
        if row==0:ax.legend(frameon=False,fontsize=6.8,ncol=2,loc='upper left')
    save(f,'F04_time_relationship','association_curves.csv; unshifted raw trajectories; per-heat z scores are offline display only')
    z=np.load(RES/'wavelength_lag_summary.npz');med=z['median_r'];lags=z['lag_s'];w=z['wavelength']
    f,axs=plt.subplots(3,2,figsize=(7.2,7.4),sharex=True,sharey=True,layout='constrained')
    for mode in range(3):
        for gas in range(2):
            ax=axs[mode,gas];im=ax.pcolormesh(lags[::3],w[::3],med[gas,mode,::3,::3].T,shading='auto',cmap='RdBu_r',vmin=-.7,vmax=.7);ax.axvline(0,c='k',lw=.5,alpha=.5)
            ax.set_title(f'({chr(97+2*mode+gas)}) '+['CO','CO2'][gas]+' / '+['Raw','Linear detrending','0.5 s increments'][mode],fontsize=9)
            if gas==0:ax.set_ylabel('Wavelength (nm)')
            if mode==2:ax.set_xlabel('Lag (s); positive = future gas')
    f.colorbar(im,ax=axs.ravel().tolist(),label='Median Pearson r across ten heats',shrink=.7,fraction=.025,pad=.02)
    save(f,'F05_wavelength_lag','wavelength_lag_summary.npz; median of signed per-heat correlations on common 2 nm grid; all native channels analyzed; vector mesh displays every third common-grid wavelength/lag (6 nm / 3 s)')
    pk=records('association_peaks');f,axs=plt.subplots(2,2,figsize=(7.2,6),sharex=True,sharey=True,layout='constrained')
    for row,gas in enumerate(['co','co2']):
        for col,feature in enumerate(['brightness','full_mean_channel_corr']):
            ax=axs[row,col]
            for mode,offset,color in [('raw',-.14,'#8A9297'),('detrended',.14,COL[row])]:
                rr=[next(r for r in pk if r['heat_id']==h and r['gas']==gas and r['feature']==feature and r['mode']==mode) for h in heats]
                for i,r in enumerate(rr):
                    v=float(r['lag_s']);candidate=r['status']=='candidate'
                    ax.scatter(i+offset,v,s=12+35*abs(float(r['r'])),facecolors=color if candidate else 'none',edgecolors=color,marker='o' if mode=='raw' else 's',linewidths=.9)
                ax.plot([],[],c=color,marker='o' if mode=='raw' else 's',lw=0,label=mode)
            ax.axhline(0,c='gray',lw=.6);ax.axhline(120,c='gray',lw=.5,ls=':');ax.axhline(-120,c='gray',lw=.5,ls=':');ax.set_ylim(-130,130)
            ax.set_title(f'({chr(97+2*row+col)}) {gas.upper()} / '+['Brightness','Mean channel correlation'][col],fontsize=9);ax.set_xticks(range(10),[h[2:] for h in heats],rotation=60,fontsize=7);tidy(ax)
            if col==0:ax.set_ylabel('Absolute-correlation peak lag (s)')
            if row==0 and col==0:ax.legend(frameon=False,ncol=2,fontsize=7)
    save(f,'F06_peak_stability','association_peaks.csv; hollow = weak, broad, competing or boundary; filled = descriptive candidate only; marker area encodes |r|')
    (FIG/'index.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # One width-check contact sheet, not an additional formal figure.
    from PIL import Image,ImageOps,ImageDraw,ImageFont
    thumbs=[]
    for r in manifest:
        img=Image.open(FIG/(r['id']+'.png')).convert('RGB');img.thumbnail((900,1100));canvas=Image.new('RGB',(940,1160),'#E8ECEE');canvas.paste(img,((940-img.width)//2,35));ImageDraw.Draw(canvas).text((20,7),r['id'],fill='black',font=ImageFont.truetype(font['fonts'][0]['file'],22));thumbs.append(canvas)
    contact=Image.new('RGB',(940*3,1160*2),'white')
    for i,img in enumerate(thumbs):contact.paste(img,((i%3)*940,(i//3)*1160))
    contact.save(FIG/'layout_preview.png')

if __name__=='__main__':run()
