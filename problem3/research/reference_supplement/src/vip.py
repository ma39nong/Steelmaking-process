"""VIP from frozen SIMPLS projections; no regression fitting or parameter search."""
import itertools,json,csv,time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from problem3.phase2.src.features import regrid
from .common import ROOT,P,CACHE,sha,dump

def vip_from_moments(R,G,c):
    R=np.asarray(R,float);G=np.asarray(G,float);c=np.asarray(c,float)
    if not np.allclose(G,np.diag(np.diag(G)),atol=1e-7,rtol=1e-7):
        raise ValueError('VIP requires orthogonal SIMPLS scores')
    if np.any(np.diag(G)<=0):raise ValueError('nonpositive score variance')
    ssy=c*c/np.diag(G)
    if ssy.sum()<=1e-15:raise ValueError('no explained response variance')
    norm2=(R*R).sum(0)
    if np.any(norm2<=0):raise ValueError('zero projection column')
    vip=np.sqrt(R.shape[0]*((R*R/norm2)@ssy)/ssy.sum())
    return vip,ssy

def intervals(mask,w,min_channels=5):
    hits=np.flatnonzero(mask)
    groups=np.split(hits,np.where(np.diff(hits)>1)[0]+1)
    return [g for g in groups if len(g)>=min_channels]

def run():
    start=time.perf_counter();folder=P/'tables';frozen=ROOT/'problem3/phase2'
    source=np.load(frozen/'results/pls_contributions.npz',allow_pickle=False);w=source['wavelength']
    records=json.loads((ROOT/'problem3/audit/source_audit.json').read_text())['records']
    heats=[r['heat_id'] for r in records];xs={};ys={};means={};squares={};fingerprints={}
    CACHE.mkdir(parents=True,exist_ok=True)
    for record in records:
        h=record['heat_id'];tp=ROOT/f'problem3/research/cache/phase2/{h}_targets.npz';xp=ROOT/f'problem3/research/cache/phase2/{h}_raw_spectrum.npy'
        q1p=ROOT/f'problem1/final/data/{h}_interface.npz';q2p=ROOT/f'problem2/final/data/{h}_q2_processed.npz'
        assert sha(q1p)==record['q1_sha256'] and sha(q2p)==record['q2_sha256']
        target=np.load(tp);idx=target['idx'];q1=np.load(q1p);q2=np.load(q2p)
        x=np.load(xp,mmap_mode='r')
        assert np.array_equal(x,regrid(q1['raw'],q1['wavelength'],w)),h
        y=np.column_stack([q2['co_raw'][idx],q2['co2_raw'][idx]])
        assert np.array_equal(target['y_raw'][:,0,:],y)
        xs[h]=np.asarray(x[idx],float);ys[h]=y
        means[h]=xs[h].mean(0);squares[h]=(xs[h]**2).mean(0)
        fingerprints[str(xp.relative_to(ROOT))]=sha(xp);fingerprints[str(tp.relative_to(ROOT))]=sha(tp)
        fingerprints[str(q1p.relative_to(ROOT))]=sha(q1p);fingerprints[str(q2p.relative_to(ROOT))]=sha(q2p)
    outer=pd.read_csv(frozen/'results/outer_metrics.csv');cv=pd.read_csv(frozen/'results/inner_validation.csv')
    summary=[];rows=[];curves={};betas={};projection_rebuilds=0
    for held in heats:
        train=[h for h in heats if h!=held];selection=json.loads((frozen/f'results/{held}_selection.json').read_text())
        assert selection['training_heats']==train
        mu=np.mean([means[h] for h in train],0)
        sd=np.sqrt(np.maximum(0,np.mean([squares[h] for h in train],0)-mu**2));sd[sd<1e-8]=1
        for g,gas in enumerate(['co','co2']):
            cfg=selection['A']['F3_single_'+gas];A=int(cfg['dim'])
            old=cv[(cv.stage=='A')&(cv.outer_test==held)&(cv.family=='F3_single')&(cv.gas==gas)]
            assert set(old.validation)==set(train) and held not in set(old.validation)
            locked=old.groupby(['dim','alpha']).nrmse.mean()
            chosen=min(locked.index,key=lambda v:(locked[v],v[0],v[1]))
            assert chosen==(A,cfg['alpha'])
            prefix=held+'_'+gas+'_F3_single';R=source[prefix+'_projection'];assert R.shape==(len(w),A)
            ym=float(np.mean([ys[h][:,g].mean() for h in train]));scale=float(np.sqrt(np.mean([(ys[h][:,g]**2).mean() for h in train])-ym**2))
            scores={h:((xs[h]-mu)/sd)@R for h in train}
            G=np.mean([v.T@v/len(v) for v in scores.values()],0)
            c=np.mean([scores[h].T@(ys[h][:,g]-ym)/len(scores[h]) for h in train],0)
            vip,ssy=vip_from_moments(R,G,c)
            rr=outer[(outer.stage=='B')&(outer.outer_test==held)&(outer.family=='F3_single')&(outer.gas==gas)&(outer.horizon_s==0)]
            assert len(rr)==1;alpha=float(rr.iloc[0].alpha)
            beta=R@np.linalg.solve(G+alpha*np.eye(A),c)/scale
            error=float(np.max(abs(beta-source[prefix+'_beta'])))
            assert error<1e-7,(held,gas,error)
            curves[held,gas]=vip;betas[held,gas]=source[prefix+'_beta']
            np.savez_compressed(CACHE/f'{held}_{gas}_vip_moments.npz',R=R,G=G,c=c,SSY=ssy,mu=mu,sd=sd,VIP=vip,training_heats=train)
            summary.append(dict(outer=held,gas=gas,dimensions=A,alpha=alpha,train_heats='|'.join(train),score_orthogonality_error=float(np.max(abs(G-np.eye(A)))),coefficient_max_abs_difference=error,explained_y_fraction=float(ssy.sum()/scale**2),vip_gt1_channels=int((vip>1).sum()),vip_mean_square=float(np.mean(vip**2)),vip_max=float(vip.max()),vip_max_nm=float(w[np.argmax(vip)])))
            rows.extend(dict(outer=held,gas=gas,wavelength_nm=float(lam),vip=float(v),coefficient=float(b)) for lam,v,b in zip(w,vip,source[prefix+'_beta']))
            print('VIP inherited',held,gas,A,'coef delta',f'{error:.2g}',flush=True)
    pd.DataFrame(rows).to_csv(folder/'vip_per_fold.csv',index=False)
    pd.DataFrame(summary).to_csv(folder/'vip_fold_audit.csv',index=False)
    aggregate=[];stable=[];stats={}
    for gas in ['co','co2']:
        V=np.array([curves[h,gas] for h in heats]);B=np.abs(np.array([betas[h,gas] for h in heats]));lo,med,hi=np.quantile(V,[.25,.5,.75],axis=0);freq=(V>1).sum(0)
        pair=[float(spearmanr(V[a],V[b]).statistic) for a,b in itertools.combinations(range(10),2)]
        sets=V>1;jacc=[float(np.sum(sets[a]&sets[b])/np.sum(sets[a]|sets[b])) for a,b in itertools.combinations(range(10),2)]
        groups=intervals((freq>=8)&(med>1),w)
        for k,group in enumerate(groups):stable.append(dict(gas=gas,interval=k+1,start_nm=float(w[group[0]]),end_nm=float(w[group[-1]]),channels=len(group),minimum_fold_count=int(freq[group].min()),median_vip=float(np.median(med[group])),minimum_q25=float(lo[group].min())))
        stats[gas]=dict(pairwise_fold_spearman_median=float(np.median(pair)),pairwise_fold_spearman_range=[min(pair),max(pair)],pairwise_VIPgt1_Jaccard_median=float(np.median(jacc)),stable_intervals=len(groups),stable_channels=sum(map(len,groups)),coefficient_median_spearman=float(spearmanr(med,np.median(B,axis=0)).statistic),fold_unique_high_channels=int(np.sum(freq==1)),median_gt1_channels=int(np.sum(med>1)))
        aggregate.extend(dict(gas=gas,wavelength_nm=float(lam),vip_q25=float(l),vip_median=float(m),vip_q75=float(u),fold_count_gt1=int(f),median_absolute_P206_beta=float(b)) for lam,l,m,u,f,b in zip(w,lo,med,hi,freq,np.median(B,axis=0)))
    a=pd.DataFrame(aggregate);a.to_csv(folder/'vip_summary.csv',index=False)
    pd.DataFrame(stable,columns=['gas','interval','start_nm','end_nm','channels','minimum_fold_count','median_vip','minimum_q25']).to_csv(folder/'vip_stable_intervals.csv',index=False)
    vc=a[a.gas=='co'].vip_median.to_numpy();vd=a[a.gas=='co2'].vip_median.to_numpy();m1=vc>1;m2=vd>1
    cross=dict(median_curve_spearman=float(spearmanr(vc,vd).statistic),median_support_Jaccard=float((m1&m2).sum()/(m1|m2).sum()),co_only_channels=int((m1&~m2).sum()),co2_only_channels=int((m2&~m1).sum()))
    result=dict(status='completed',new_regression_fits=0,reconstructed_fold_moment_sets=len(summary),projection_rebuilds=projection_rebuilds,folds=10,models=20,primary_horizon_s=0,gas_stats=stats,cross_gas=cross,seconds=time.perf_counter()-start,source_sha256=sha(frozen/'results/pls_contributions.npz'),inputs=fingerprints,interpretation='overlapping training-fold stability; no independent-fold p-values or physical line identification')
    dump(P/'audit/vip_result.json',result);return result
if __name__=='__main__':run()
