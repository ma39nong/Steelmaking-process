"""Expose unsuccessful combinations and causal routing traces, not only winners."""
import json
import numpy as np
import pandas as pd
from problem3.phase5.src.figures import plt,save,index,F,BASE,RAW,dump
from problem3.continuous.src.data import Data
from problem3.src.io import sha256

def run():
    d=Data();existing=json.loads((F/'audit/figure_index.json').read_text());z=pd.read_csv(BASE/'phase4/results/outer_metrics.csv');z=z[(z.evaluation_label=='y')&(z.horizon_s==0)];names=['global','equal','reliability_1.0','group_soft_2','hybrid_1.0','blend_0.25','algorithm_stack','selected'];rows=[]
    fig,axs=plt.subplots(2,2,figsize=(7.2,6.7),layout='constrained')
    for row,scenario in enumerate(['spectral','fusion']):
        for col,gas in enumerate(['co','co2']):
            ax=axs[row,col];s=z[(z.gas==gas)&z.candidate.str.startswith(scenario+'__')];base=s[s.candidate==scenario+'__global'].set_index('outer').rmse
            for i,name in enumerate(names):
                v=100*(1-s[s.candidate==scenario+'__'+name].set_index('outer').rmse/base);ax.scatter(v,np.full(10,i),s=10,color='#7e9db7',alpha=.65);ax.scatter(v.mean(),i,marker='D',s=25,color='#aa5047')
                for h,g in v.items():rows.append(dict(scenario=scenario,gas=gas,candidate=name,heat=h,gain_percent=g))
            ax.axvline(0,color='#555',lw=.7);ax.set(title=scenario.capitalize()+' / '+gas.upper(),yticks=range(len(names)),yticklabels=names,xlabel='RMSE gain over compatible global (%)');ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    cp=F/'tables/plot_ensemble_gains.csv';pd.DataFrame(rows).to_csv(cp,index=False);save(fig,'09_ensemble_comparison','All ten heat-level gains against C0 with matched input conditions. Red diamond is equal-heat mean. Fixed strategies are descriptive comparisons; selected uses inner-fold choice. Failed equal and group combinations remain visible.',[cp])
    fig,axs=plt.subplots(5,2,figsize=(7.2,9.6),layout='constrained');paths=[];summary=[];cmap=plt.get_cmap('tab10')
    for ax,h in zip(axs.flat,d.heats):
        c=json.loads((BASE/'phase4/results'/f'{h}_fusion_context.json').read_text());a=np.load(BASE/'phase4/results'/f'{h}_fusion_routing.npz');weights=a['hybrid_1.0'];t=d.z[h]['time_axis'][d.z[h]['idx']];v=np.zeros((len(t),10))
        for k,source in enumerate(c['train']):v[:,d.heats.index(source)]=weights[:,k,0]
        ax.stackplot(t,v.T,colors=[cmap(i) for i in range(10)],linewidth=0);ax.set(title=h+' / CO',ylim=(0,1),ylabel='Weight',xlabel='Source time (s)');cp=RAW/(h+'_routing.csv');pd.DataFrame(v,columns=d.heats).assign(source_s=t,ood=a['ood']).to_csv(cp,index=False);paths.append(cp)
        for i,source in enumerate(d.heats):summary.append(dict(test=h,source=source,mean_weight=v[:,i].mean(),sd_weight=v[:,i].std(),ood_fraction=a['ood'].mean()))
    handles=[plt.Line2D([0],[0],color=cmap(i),lw=4,label=str(i+1)) for i in range(10)];fig.legend(handles=handles,loc='outside lower center',ncol=10,title='Source heat index');pd.DataFrame(summary).to_csv(F/'tables/routing_summary.csv',index=False);save(fig,'10_causal_expert_weights','Causal hybrid T1 candidate, fusion input, CO at zero lead, every held-out heat. Current distance and train-only reliability determine weights. This diagnostic candidate was not chosen by the formal inner selector; smooth routing is not evidence of improved prediction. The held-out source has zero weight.',paths+[F/'tables/heat_index.csv'])
    allitems=existing+index;dump(F/'audit/figure_index.json',allitems);(F/'figures/captions.md').write_text('\n\n'.join('**'+r['name']+'**\n\n'+r['caption'] for r in allitems)+'\n');allpaths=sorted(set(p for r in allitems for p in r['data']));dump(F/'audit/plot_data_manifest.json',[dict(path=p,sha256=sha256(p),bytes=__import__('pathlib').Path(p).stat().st_size,external_cache=str(RAW) in p) for p in allpaths]);print('Ensemble figures complete')
if __name__=='__main__':run()
