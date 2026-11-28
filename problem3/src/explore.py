"""Reproducible ten-heat exploration; never trains a prediction model."""
import csv,json
import numpy as np
from scipy.stats import wasserstein_distance
from .io import ROOT,CONFIG,source_rows,load_heat
from .association import lag_corr,transform,band_features,peak_diagnostics

def csv_write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)

def run():
    out=ROOT/'problem3/results';cache=ROOT/'problem3/research/cache';cache.mkdir(exist_ok=True)
    grid=np.arange(*CONFIG['common_wavelength_nm']);lags=np.arange(CONFIG['lag_min_s'],CONFIG['lag_max_s']+1,CONFIG['lag_step_s']);steps=(lags/.5).astype(int)
    stats=[];gasstats=[];peaks=[];curves=[];blocks=[];sensitivity=[];spectra=[];dist=[];heats=[];totals=[];means=[];allmaps=[];qualities=[]
    for row in source_rows():
        heat=row['heat_id'];print('explore',heat,flush=True);a,b=load_heat(heat);x=a['raw'];rec=a['reconstructed'];t=a['time'];w=a['wavelength'];heats.append(heat)
        bands=band_features(x,w,CONFIG['bands_nm']);recs=band_features(rec,w,CONFIG['bands_nm']);total=np.trapezoid(x,w,axis=1)/(w[-1]-w[0]);totals.append(total)
        q=np.quantile(x,[.1,.5,.9],axis=0);mean=x.mean(axis=0);var=x.var(axis=0);means.append(np.interp(grid,w,mean));qualities.append(a['suspected_saturation'].sum(axis=0))
        for j in range(len(w)):
            spectra.append(dict(heat_id=heat,wavelength_nm=w[j],mean=mean[j],variance=var[j],q10=q[0,j],median=q[1,j],q90=q[2,j],minimum=x[:,j].min(),maximum=x[:,j].max(),repair_count=int(a['statistical_repair'][:,j].sum()),saturation_count=int(a['suspected_saturation'][:,j].sum())))
        delta=rec-x
        stats.append(dict(heat_id=heat,n=len(t),duration_s=t[-1],channels=len(w),wavelength_min_nm=w[0],wavelength_max_nm=w[-1],mean_counts=x.mean(),median_counts=np.median(x),p01_counts=np.quantile(x,.01),p99_counts=np.quantile(x,.99),missing=int((~np.isfinite(x)).sum()),negative=int((x<0).sum()),repairs=int(a['statistical_repair'].sum()),changed_points=int((delta!=0).sum()),saturation=int(a['suspected_saturation'].sum()),saturation_fraction=a['suspected_saturation'].mean(),repair_fraction=a['statistical_repair'].mean(),repair_rmse=np.sqrt(np.mean(delta**2)),max_abs_repair=np.max(np.abs(delta)),total_band_mean=total.mean(),total_band_cv=total.std()/total.mean(),oxygen_start=b['oxygen_cumulative_raw'][0],oxygen_end=b['oxygen_cumulative_raw'][-1],oxygen_delta=b['oxygen_cumulative_raw'][-1]-b['oxygen_cumulative_raw'][0],oxygen_flow_mean=b['oxygen_flow'].mean(),oxygen_flow_max=b['oxygen_flow'].max(),oxygen_flow_zero_fraction=(b['oxygen_flow']==0).mean(),oxygen_clean_changed=int((b['oxygen_cumulative_clean']!=b['oxygen_cumulative_raw']).sum())))
        # Descriptive timeseries kept as actual observed time, never normalized by final duration.
        np.savez_compressed(cache/f'{heat}_plot.npz',time=t,wavelength=w,bands=bands,reconstructed_bands=recs,total=total,mean=mean,q10=q[0],q90=q[2],co_raw=b['co_raw'],co_clean=b['co_clean'],co2_raw=b['co2_raw'],co2_clean=b['co2_clean'],oxygen=b['oxygen_cumulative_clean'],flow=b['oxygen_flow'])
        heatmaps=[]
        for gas in ['co','co2']:
            y=b[gas+'_raw'];clean=b[gas+'_clean'];d=clean-y;valid=b[f'delay_{gas}_valid_mask'];obs=b[f'delay_{gas}_observed'][valid]
            gasstats.append(dict(heat_id=heat,gas=gas,unit='m3/s',minimum=y.min(),maximum=y.max(),mean=y.mean(),median=np.median(y),std=y.std(),raw_tv=np.abs(np.diff(y)).sum(),clean_tv=np.abs(np.diff(clean)).sum(),changed=int((d!=0).sum()),clean_rmse=np.sqrt(np.mean(d*d)),max_abs_clean_change=np.max(np.abs(d)),max_abs_step_raw=np.max(np.abs(np.diff(y))),max_abs_step_clean=np.max(np.abs(np.diff(clean))),peak_time_s=float(t[np.argmax(y)]),q2_windows=len(valid),q2_accepted=int(valid.sum()),q2_window_fraction=valid.mean(),q2_observed_point_fraction=b[f'delay_{gas}_observed_mask'].mean(),q2_alignment_fraction=b[f'alignment_valid_mask_{gas}'].mean(),q2_delay_min=float(obs.min()) if len(obs) else np.nan,q2_delay_max=float(obs.max()) if len(obs) else np.nan))
            gasmaps=[]
            for mode in ['raw','detrended','increment']:
                xx=transform(x,mode);yy=transform(y,mode);r=lag_corr(xx,yy,steps,CONFIG['min_overlap'])
                # All native channels analyzed; common grid is only for visualization/equal-heat summaries.
                gr=np.array([np.interp(grid,w,rr) for rr in r]);gasmaps.append(gr)
                np.savez_compressed(cache/f'{heat}_{gas}_{mode}_native.npz',wavelength=w,lag_s=lags,r=r)
                br=lag_corr(transform(bands,mode),yy,steps,CONFIG['min_overlap']);tr=lag_corr(transform(total,mode),yy,steps,CONFIG['min_overlap'])[:,0]
                features=[('full_mean_channel_corr',r.mean(axis=1)),('brightness',tr)]+[(f'{lo}-{hi}nm',br[:,j]) for j,(lo,hi) in enumerate(CONFIG['bands_nm'])]
                for label,c in features:
                    pk=peak_diagnostics(c,lags,CONFIG);peaks.append(dict(heat_id=heat,gas=gas,mode=mode,feature=label,**pk))
                    for k,rr in zip(lags,c):curves.append(dict(heat_id=heat,gas=gas,mode=mode,feature=label,lag_s=k,r=rr))
                for bound in [60,90,120]:
                    mask=np.abs(lags)<=bound;sensitivity.append(dict(heat_id=heat,gas=gas,mode=mode,bound_s=bound,**peak_diagnostics(tr[mask],lags[mask],CONFIG)))
                # Cleanup/label sensitivity using identical support and processing.
                for label,bs,ys in [('raw_input_clean_target',bands,clean),('offline_reconstructed_raw_target',recs,y)]:
                    rb=lag_corr(transform(bs,mode),transform(ys,mode),steps,CONFIG['min_overlap'])
                    for j,(lo,hi) in enumerate(CONFIG['bands_nm']):
                        sensitivity.append(dict(heat_id=heat,gas=gas,mode=mode,bound_s=label+f':{lo}-{hi}nm',**peak_diagnostics(rb[:,j],lags,CONFIG)))
                # Disjoint temporal thirds, +/-30 s. No significance or delay labels inferred.
                if mode!='increment':
                    for j,inds in enumerate(np.array_split(np.arange(len(t)),CONFIG['stability_blocks'])):
                        local_lags=np.arange(-30,31);rr=lag_corr(transform(total[inds],mode),transform(y[inds],mode),local_lags*2,100)[:,0]
                        blocks.append(dict(heat_id=heat,gas=gas,mode=mode,block=j,start_s=t[inds[0]],end_s=t[inds[-1]],**peak_diagnostics(rr,local_lags,CONFIG)))
            heatmaps.append(gasmaps)
            for seconds in [5,15]:
                stride=int(seconds/.5);idx=np.arange(0,len(t),stride);dy=np.diff(y[idx]);dx=np.diff(total[idx]);ls=np.arange(-int(120/seconds),int(120/seconds)+1);rr=lag_corr(dx,dy,ls,10)[:,0]
                sensitivity.append(dict(heat_id=heat,gas=gas,mode=f'increment_{seconds}s',bound_s=120,**peak_diagnostics(rr,ls*seconds,CONFIG)))
        allmaps.append(heatmaps)
    means=np.array(means);norm=means/np.linalg.norm(means,axis=1,keepdims=True);angle=np.degrees(np.arccos(np.clip(norm@norm.T,-1,1)))
    for i,h in enumerate(heats):
        for j,g in enumerate(heats):dist.append(dict(source=h,target=g,mean_spectrum_angle_deg=angle[i,j],brightness_wasserstein_counts=wasserstein_distance(totals[i],totals[j])))
    for name,rows in [('heat_statistics',stats),('gas_statistics',gasstats),('spectral_statistics',spectra),('association_peaks',peaks),('association_curves',curves),('temporal_blocks',blocks),('sensitivity',sensitivity),('distribution_distances',dist)]:csv_write(out/(name+'.csv'),rows)
    # Ten equal-weight heats, retaining signs and disagreement rather than maximizing before aggregation.
    maps=np.array(allmaps);np.savez_compressed(out/'wavelength_lag_summary.npz',heats=heats,wavelength=grid,lag_s=lags,gas=['co','co2'],mode=['raw','detrended','increment'],median_r=np.median(maps,axis=0).astype(np.float32),q25_r=np.quantile(maps,.25,axis=0).astype(np.float32),q75_r=np.quantile(maps,.75,axis=0).astype(np.float32),positive_fraction=(maps>0).mean(axis=0).astype(np.float32),heat_r=maps.astype(np.float32))
    np.savez_compressed(out/'distribution_summary.npz',heats=heats,wavelength=grid,mean_spectra=means,angle_deg=angle)
    (out/'analysis_summary.json').write_text(json.dumps(dict(heats=len(stats),frames=sum(r['n'] for r in stats),repairs=sum(r['repairs'] for r in stats),saturation=sum(r['saturation'] for r in stats),q2_accepted=sum(r['q2_accepted'] for r in gasstats),q2_windows=sum(r['q2_windows'] for r in gasstats),native_wavelengths_per_heat=2047,correlation_definition='corr(x(t), y(t+lag)); overlapping pairs recentered at every lag',lag_grid_s=lags.tolist(),training_performed=False),indent=2)+'\n')

if __name__=='__main__':run()
