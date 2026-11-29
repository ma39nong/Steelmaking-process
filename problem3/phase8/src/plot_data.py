"""Read frozen predictions and observations; prepare display data without fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .collect import ROOT, BASE, P, dump, sha

CACHE = BASE/'research/cache/continuous'
LOCAL = CACHE/'phase8_plot_data'
HEATS = pd.read_csv(BASE/'final/tables/heat_index.csv').heat.tolist()


class PlotData:
    def __init__(self):
        LOCAL.mkdir(exist_ok=True)
        self.sources = {}
        self.curves = {}
        self.selections = []
        self.primary = self.csv('final/results/comparison_per_heat.csv')
        self.macro = self.csv('final/tables/comparison_macro.csv')
        self.paired = self.csv('final/tables/paired_comparisons.csv')
        self.domain = self.csv('phase7/results/A_outer_metrics.csv')
        self.domain = self.domain.query('feature == "hist5" and horizon_s == 0 and evaluation_label == "y"')
        self.transfer = self.csv('phase4/results/transfer.csv').query('scenario == "spectral" and horizon_s == 0')
        self.ensemble = self.csv('final/tables/plot_ensemble_gains.csv')
        self.data_folder = Path(json.loads((CACHE/'data_current.json').read_text())['folder'])

    def source(self, path):
        path = Path(path)
        self.sources[str(path.relative_to(ROOT))] = sha(path)
        return path

    def csv(self, relative):
        return pd.read_csv(self.source(BASE/relative))

    def curve(self, heat, gas, full=False):
        key = (heat, gas, full)
        if key in self.curves:
            return self.curves[key]
        j = ['co', 'co2'].index(gas)
        with np.load(self.source(ROOT/f'problem2/final/data/{heat}_q2_processed.npz')) as z:
            truth = z[gas+'_raw']
        with np.load(self.source(BASE/f'final/predictions/{heat}_loho_predictions.npz')) as z:
            idx = z['source_idx']; time = z['source_time']; final = z['final'][:, j]; pure = z['pure'][:, j]
        with np.load(self.source(BASE/f'phase5/results/{heat}_ablation_predictions.npz')) as z:
            baseline = z['process_lgbm_no_flow'][:, j]
        primary_end = time[-1]
        if full:
            with np.load(self.source(BASE/f'final/predictions/{heat}_replay.npz')) as z:
                idx = z['source_idx']; time = z['source_time']; final = z['final'][:, j]; pure = z['pure'][:, j]
            baseline = np.r_[baseline, np.full(len(idx)-len(baseline), np.nan)]
        out = pd.DataFrame(dict(heat=heat, gas=gas, source_idx=idx, time_s=time,
                                observed=truth[idx], final=final, optical=pure, process_fixed=baseline,
                                primary_support=time <= primary_end))
        out['final_residual'] = out.final-out.observed
        out['process_residual'] = out.process_fixed-out.observed
        if not full:
            metric = self.primary.query('outer == @heat and gas == @gas and candidate == "final" and horizon_s == 0 and evaluation_label == "y"').iloc[0]
            assert np.isclose(np.sqrt(np.mean(out.final_residual**2)), metric.rmse, atol=1e-10)
        out.to_csv(LOCAL/f'{heat}_{gas}_{"full" if full else "primary"}.csv', index=False)
        self.curves[key] = out
        return out

    def representative_cases(self):
        for gas in ['co', 'co2']:
            z = self.primary.query('candidate == "final" and horizon_s == 0 and evaluation_label == "y" and gas == @gas').sort_values(['rmse', 'outer'])
            for role, rank in [('median', 5), ('maximum', 10)]:
                row = z.iloc[rank-1]
                self.selections.append(dict(gas=gas, role=role, heat=row.outer, rank=rank,
                    rmse=row.rmse, selection='ascending final-policy RMSE; lower median rank 5 of 10; heat ID breaks ties'))
        pd.DataFrame(self.selections).to_csv(P/'tables/representative_cases.csv', index=False)
        return self.selections

    def spectral_examples(self):
        # Descriptive illustration only: select by observable state, never by gas.
        states = {}; indices = {}; scale_values = []
        for heat in HEATS:
            with np.load(self.source(self.data_folder/f'{heat}.npz')) as z:
                ids = z['idx']; s = np.column_stack([z['time_axis'][ids]/600, z['oxygen_raw'][ids]/3500])
                states[heat] = s; indices[heat] = ids; scale_values.append(s)
        center = np.mean([s.mean(0) for s in scale_values], axis=0)
        scale = np.sqrt(np.maximum(np.mean([(s*s).mean(0) for s in scale_values], axis=0)-center**2, 1e-10))
        examples = []; grid = np.linspace(340.535, 1023.303, 2047)
        for domain in ['6B', '6C']:
            candidates = []
            for heat in [h for h in HEATS if h.startswith(domain)]:
                distances = np.sum(((states[heat]-center)/scale)**2, axis=1)
                k = int(np.argmin(distances)); candidates.append((float(distances[k]), heat, k))
            distance, heat, k = min(candidates)
            index = int(indices[heat][k])
            with np.load(self.source(ROOT/f'problem1/final/data/{heat}_interface.npz')) as z:
                wave = z['wavelength']; raw = z['raw'][index].astype(float)
            aligned = np.interp(grid, wave, raw); brightness = np.trapezoid(aligned, grid)/(grid[-1]-grid[0])
            state = states[heat][k]
            meta = dict(domain=domain, heat=heat, frame=index, time_s=float(state[0]*600),
                        oxygen_m3=float(state[1]*3500), brightness=float(brightness),
                        first_nm=float(wave[0]), last_nm=float(wave[-1]), state_distance=distance,
                        selection='one same-frame example per domain nearest heat-equal pooled time/oxygen center; no gas labels')
            examples.append(dict(meta=meta, wavelength=wave, raw=raw, grid=grid,
                                 aligned=aligned, shape=aligned/max(brightness, 1)))
            # Exact plotting values remain local; raw observations are never added to Git.
            pd.DataFrame(dict(wavelength_nm=wave, intensity=raw)).to_csv(LOCAL/f'{heat}_example_raw.csv', index=False)
            pd.DataFrame(dict(wavelength_nm=grid, intensity=aligned, shape=examples[-1]['shape'])).to_csv(LOCAL/f'{heat}_example_aligned.csv', index=False)
        dump(P/'audit/spectral_example_selection.json', dict(center_scaled=center.tolist(),
             scale_scaled=scale.tolist(), examples=[e['meta'] for e in examples],
             role='descriptive input illustration; not feature or model selection'))
        return examples

    def finish(self):
        dump(P/'audit/figure_data_manifest.json', dict(
            original_observations_uploaded=False, new_fits=0,
            sources=[dict(path=p, sha256=v) for p, v in sorted(self.sources.items())],
            local_plot_data=[dict(path=str(p.relative_to(ROOT)), sha256=sha(p))
                             for p in sorted(LOCAL.glob('*.csv'))],
            representative_rule='Rank 5 and rank 10 of final-policy primary-support RMSE, separately per gas',
            spectral_rule='Nearest observable time/oxygen state to heat-equal pooled center; no gas used',
            uncertainty='2000 heat bootstrap samples; pointwise residual quantiles are descriptive only'))
