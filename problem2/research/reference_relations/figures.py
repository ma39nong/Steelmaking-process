"""Fixed scientific comparison figures, with strict shared font checks."""
import subprocess
import numpy as np
from ...src.figure_fonts import configure


def render(out,cfg,stats,heats,support):
    from .run import write_csv,write_json
    fonts=configure()
    import matplotlib.pyplot as plt
    from PIL import Image
    folder=out/'figures';folder.mkdir(exist_ok=True);captions=[];checks=[];pngs=[]
    colors=['#245a81','#b34c32'];primary=[r for r in stats if r['block_seconds_requested']==60]
    ids=[d['heat_id'] for d in heats]
    def save(fig,name,caption):
        for ax in fig.axes:ax.title.set_ha('center')
        for ext in ['png','svg','pdf']:
            meta={'CreationDate':None,'ModDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else {}
            fig.savefig(folder/(name+'.'+ext),dpi=200,metadata=meta)
        text=subprocess.check_output(['pdffonts',str(folder/(name+'.pdf'))],text=True)
        col=text.splitlines()[0].index('emb');lines=text.splitlines()[2:]
        assert lines and all('TimesNewRoman' in l.replace('-','') and l[col:col+3]=='yes' for l in lines),text
        checks.append(dict(figure=name,pdffonts=text));captions.append(dict(figure=name,caption=caption,width_inches=7.2));pngs.append(folder/(name+'.png'));plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(7.2,6),layout='constrained',sharex=True,sharey=True)
    for ax,relation in zip(axes.flat,['co_instantaneous','co2_instantaneous','co_cumulative','co2_cumulative']):
        for transform,color in zip(['level','detrended'],colors):
            rr=[next(r for r in primary if r['heat_id']==h and r['relation']==relation and r['expression']=='levels' and r['transform']==transform) for h in ids]
            ax.plot(range(10),[r['pearson'] for r in rr],marker='o',markersize=3,lw=.9,label=transform,color=color)
        ax.set(title=relation.replace('_',' ').upper(),ylabel='Pearson correlation',ylim=(-1.05,1.05));ax.axhline(0,color='.7',lw=.7);ax.set_xticks(range(10),ids,rotation=65,ha='right');ax.grid(alpha=.15)
    axes[0,0].legend()
    save(fig,'level_detrended','Per-heat oxygen versus four gas variables, before and after separate linear-time detrending. Each point is a within-heat descriptive coefficient, not an independent time sample.')
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.7),layout='constrained',sharey=True)
    for ax,gas in zip(axes,['co','co2']):
        for h in ids:
            rr=[r for r in primary if r['heat_id']==h and r['relation']==gas+'_cumulative' and r['expression']=='increments' and r['transform']=='level']
            rr.sort(key=lambda r:r['interval_s']);ax.plot([r['interval_s'] for r in rr],[r['pearson'] for r in rr],alpha=.5,lw=.8,marker='.',label=h)
        ax.set(title=gas.upper()+' local increments',xlabel='Nonoverlapping interval (s)',ylabel='Pearson correlation',ylim=(-1.05,1.05));ax.axhline(0,color='.6',lw=.7);ax.grid(alpha=.15)
    axes[1].legend(fontsize=6,ncol=2)
    save(fig,'increment_scales','Nonoverlapping oxygen and cumulative gas increments at all five predeclared scales. Individual curves represent heats; 10 and 20 s supplement the existing 0.5, 5 and 15 s results.')
    fig,axes=plt.subplots(1,2,figsize=(7.2,4.3),layout='constrained',sharey=True)
    for ax,gas in zip(axes,['co','co2']):
        for b,color,shift in zip([30,60,120],['#245a81','#b34c32','#4b7754'],[-.2,0,.2]):
            rr=[next(r for r in stats if r['heat_id']==h and r['relation']==gas+'_cumulative' and r['expression']=='increments' and r['interval_s']==10 and r['transform']=='level' and r['block_seconds_requested']==b) for h in ids]
            for i,r in enumerate(rr):
                x=i+shift;ax.plot(x,r['pearson'],marker='o' if r['pearson_low'] is not None else 'x',color=color,ms=3)
                if r['pearson_low'] is not None:ax.vlines(x,r['pearson_low'],r['pearson_high'],color=color,lw=1)
            ax.plot([],[],color=color,label=str(b)+' s blocks')
        ax.set(title=gas.upper()+' 10 s increment intervals',ylabel='Pearson and conditional 95% CI',ylim=(-1.05,1.05));ax.set_xticks(range(10),ids,rotation=65,ha='right');ax.axhline(0,color='.6',lw=.7);ax.grid(alpha=.15)
    axes[0].legend(fontsize=7)
    save(fig,'block_sensitivity','Paired residual circular-block bootstrap sensitivity for 10 s increments. Crosses indicate insufficient record support for at least eight block equivalents. These are conditional trend-model intervals, not causal tests.')
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.5),layout='constrained')
    for ax,gas in zip(axes,['co','co2']):
        for d in heats:
            k=d['delay_'+gas+'_valid_mask'];c=d['delay_'+gas+'_center_index'][k];delay=d['delay_'+gas+'_observed'][k]
            ax.scatter(d['oxygen_flow'][c],delay,s=24,label=d['heat_id'],alpha=.8)
        ax.set(title=gas.upper()+' accepted window support',xlabel='Reconstructed oxygen flow (m3/s)',ylabel='Candidate lag (s)',ylim=(0,60));ax.grid(alpha=.15)
    axes[1].legend(fontsize=6,ncol=2)
    save(fig,'lag_support','All 24 frozen accepted windows, colored by heat. Points overlap in source data and have unconfirmed physical identities. No fixed, linear or inverse-flow model is fitted.')
    tiles=[]
    for p in pngs:
        im=Image.open(p).convert('RGB');im.thumbnail((800,670));tile=Image.new('RGB',(820,700),'white');tile.paste(im,((820-im.width)//2,10));tiles.append(tile)
    preview=Image.new('RGB',(1640,1400),'#ddd')
    for i,tile in enumerate(tiles):preview.paste(tile,((i%2)*820,(i//2)*700))
    preview.save(out/'layout_preview.png')
    write_csv(out/'figure_captions.csv',captions);write_json(out/'font_validation.json',dict(configuration=fonts,pdf_checks=checks))
