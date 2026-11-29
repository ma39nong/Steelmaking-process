"""Read-only problem/implementation/evidence review. No training or plotting."""
import ast
import json
import subprocess
import numpy as np
import pandas as pd
from .collect import ROOT, BASE, P, dump, sha


def run():
    sources = {}
    counts = {}

    def source(path):
        sources[str(path.relative_to(ROOT))] = sha(path)
        return path

    def check(ok, name):
        if not bool(ok):
            raise AssertionError(name)
        counts[name] = counts.get(name, 0) + 1

    code_paths = ['continuous/src/data.py', 'phase2/src/data.py', 'phase2/src/experiment.py',
        'phase2/configs/protocol.json', 'phase3/src/legacy.py', 'phase3/src/assemble.py',
        'phase5/src/select.py', 'phase5/src/runtime.py', 'phase4/src/ensembles.py']
    for name in code_paths:
        source(BASE/name)
    source(ROOT/'2026 APMCM Problem B.pdf')
    cache = BASE/'research/cache/continuous'
    metadata = json.loads(source(cache/'data_current.json').read_text())
    heats = [r['heat'] for r in metadata['heats']]
    horizons = [0, 15, 30]
    gases = ['co', 'co2']
    q2 = {}
    delay_rows = []
    for heat in heats:
        with np.load(source(ROOT/f'problem2/final/data/{heat}_q2_processed.npz')) as a:
            q2[heat] = {key: a[key] for key in ['time', 'co_raw', 'co2_raw', 'co_clean', 'co2_clean']+
                [f'delay_{g}_{suffix}' for g in gases for suffix in ['observed', 'valid_mask', 'window_time']]}
        for gas in gases:
            z = q2[heat]; valid = z[f'delay_{gas}_valid_mask']
            for t, delay in zip(z[f'delay_{gas}_window_time'][valid], z[f'delay_{gas}_observed'][valid]):
                delay_rows.append(dict(heat=heat, gas=gas, window_center_s=float(t), delay_s=float(delay),
                    evidence='accepted Q2 local statistical response window; not an independent physical event'))
    pd.DataFrame(delay_rows).to_csv(P/'tables/review_q2_delay_support.csv', index=False)

    time_rows = []; checked_raw = 0; checked_clean = 0
    for heat in heats:
        with np.load(source(__import__('pathlib').Path(metadata['folder'])/f'{heat}.npz')) as a:
            idx = a['idx']; raw = a['y']; clean = a['clean']; time = a['time_axis']
        check(np.array_equal(time, q2[heat]['time']), 'same_source_observation_clock')
        for k, horizon in enumerate(horizons):
            target_idx = idx + 2*horizon
            check(np.array_equal(time[target_idx]-time[idx], np.full(len(idx), horizon)), 'target_time_offset')
            for g, gas in enumerate(gases):
                j = 2*k+g
                check(np.array_equal(raw[:, j], q2[heat][gas+'_raw'][target_idx]), 'unshifted_raw_target')
                check(np.array_equal(clean[:, j], q2[heat][gas+'_clean'][target_idx]), 'unshifted_clean_target')
                checked_raw += len(idx); checked_clean += len(idx)
                source_index = 200  # t=100 s, supported by every heat and registered lead.
                check(source_index in idx, 'example_source_supported')
                time_rows.append(dict(heat=heat, gas=gas, horizon_s=horizon,
                    source_index=source_index, source_s=float(time[source_index]),
                    target_index=source_index+2*horizon, target_s=float(time[source_index+2*horizon]),
                    valid_samples=len(idx), q2_delay_shift_applied=False,
                    target='original observation at source time plus fixed prediction lead'))
    pd.DataFrame(time_rows).to_csv(P/'tables/review_target_time_mapping.csv', index=False)

    # Trace the actual Q2 use, separately from the final prediction target mapping.
    cfg = json.loads((BASE/'phase2/configs/protocol.json').read_text())
    prior_rows = []
    for outer in heats:
        selected = json.loads(source(BASE/f'phase2/results/{outer}_selection.json').read_text())
        training = [h for h in heats if h != outer]
        check(set(selected['training_heats']) == set(training), 'Q2_reference_excludes_outer')
        for gas in gases:
            values = np.concatenate([q2[h][f'delay_{gas}_observed'][q2[h][f'delay_{gas}_valid_mask']] for h in training])
            median = float(np.median(values)) if len(values) >= 3 else None
            proposed = min(cfg['horizons_s'], key=lambda h: (abs(h-median), h)) if median is not None else None
            ref = selected['q2_reference'][gas]
            median_matches = ref['median_observed_s'] is None if median is None else np.isclose(ref['median_observed_s'], median)
            check(ref['training_windows'] == len(values) and median_matches
                  and ref['proposed_horizon_s'] == proposed, 'Q2_prior_reconstructed')
            prior_rows.append(dict(outer=outer, gas=gas, accepted_training_windows=len(values),
                training_median_delay_s=median, proposed_lead_s=proposed,
                stage='Phase2 Q2_prior contrast', used_in_Final_target_shift=False))
    pd.DataFrame(prior_rows).to_csv(P/'tables/review_q2_prior_choices.csv', index=False)
    prior_macro = pd.read_csv(source(BASE/'phase2/results/macro_metrics.csv'))
    prior_macro = prior_macro[prior_macro.stage.eq('Q2_prior')]

    choices = pd.read_csv(source(BASE/'phase5/results/choices.csv'))
    p3 = pd.read_csv(source(BASE/'phase3/results/choices.csv'))
    p4 = pd.read_csv(source(BASE/'phase4/results/choices.csv'))
    final = choices[choices.task.eq('final')].copy()
    identities = []; deltas = []
    for outer in heats:
        with np.load(source(BASE/f'final/predictions/{outer}_loho_predictions.npz')) as z:
            predictions = {key: z[key] for key in ['final', 'global_best', 'source_idx']}
        with np.load(source(BASE/f'phase3/results/{outer}_all_predictions.npz')) as z:
            global_predictions = z['policy_best']
        with np.load(source(BASE/f'phase4/results/{outer}_fusion_predictions.npz')) as z:
            ensemble_predictions = z['selected']
        plan = json.loads(source(BASE/f'final/models/{outer}_loho_plan.json').read_text())
        check(outer not in plan['train'] and len(plan['train']) == 9, 'Final_outer_heat_excluded')
        check(plan['horizons_s'] == horizons, 'Final_fixed_prediction_leads')
        for row in final[final.outer.eq(outer)].itertuples():
            j = int(row.column)
            gr = p3[p3.outer.eq(outer)&p3.group.eq('best')&p3.column.eq(j)].iloc[0]
            er = p4[p4.outer.eq(outer)&p4.scenario.eq('fusion')&p4.column.eq(j)].iloc[0]
            ensemble = bool(er.inner_score < gr.inner_score)
            chosen = 'ensemble:'+er.chosen if ensemble else 'global:'+gr.chosen
            check(chosen == row.chosen, 'Final_training_only_branch_selection')
            expected = ensemble_predictions[:, j] if ensemble else global_predictions[:, j]
            check(np.array_equal(predictions['final'][:, j], expected), 'Final_saved_prediction_identity')
            identities.append(dict(outer=outer, gas=row.gas, horizon_s=row.horizon_s,
                chosen=row.chosen, uses_ensemble=ensemble,
                input_role='global-local/algorithm expert strategy' if ensemble else
                           'process only' if gr.chosen in ['Process_MLP', 'L_P'] else 'optical plus process',
                q2_delay_input=False, target_time='t+h in the original observation clock'))
            gas = row.gas; horizon = row.horizon_s
            target = q2[outer][gas+'_raw'][predictions['source_idx']+2*horizon]
            f = predictions['final'][:, j]; g = predictions['global_best'][:, j]
            fr = float(np.sqrt(np.mean((f-target)**2))); br = float(np.sqrt(np.mean((g-target)**2)))
            deltas.append(dict(outer=outer, gas=gas, horizon_s=horizon,
                final_rmse=fr, global_branch_rmse=br, rmse_change=fr-br,
                gain_percent=100*(1-fr/br), predictions_identical=bool(np.array_equal(f, g)),
                branch=row.chosen))
    pd.DataFrame(identities).to_csv(P/'tables/review_final_strategy_identity.csv', index=False)
    pd.DataFrame(deltas).to_csv(P/'tables/review_final_global_branch_delta.csv', index=False)

    per = pd.read_csv(source(BASE/'final/results/comparison_per_heat.csv'))
    per = per[per.evaluation_label.eq('y')]
    candidates = ['global_best', 'fusion_global_compatible', 'fusion_group', 'fusion_adaptive',
                  'fusion_ensemble_selected', 'final']
    strategy_rows = []
    for horizon in horizons:
        for gas in gases:
            z = per[per.horizon_s.eq(horizon)&per.gas.eq(gas)]
            for baseline in ['global_best', 'fusion_global_compatible']:
                b = z[z.candidate.eq(baseline)].set_index('outer').loc[heats]
                for candidate in candidates:
                    a = z[z.candidate.eq(candidate)].set_index('outer').loc[heats]
                    check(len(a) == len(b) == 10 and a.n.equals(b.n), 'matched_strategy_support')
                    gain = 100*(1-a.rmse/b.rmse)
                    strategy_rows.append(dict(horizon_s=horizon, gas=gas, candidate=candidate, baseline=baseline,
                        macro_rmse=a.rmse.mean(), macro_mae=a.mae.mean(),
                        mean_paired_gain_percent=gain.mean(), macro_ratio_gain_percent=100*(1-a.rmse.mean()/b.rmse.mean()),
                        improved_heats=int((gain>0).sum()), unchanged_heats=int((gain==0).sum())))
    pd.DataFrame(strategy_rows).to_csv(P/'tables/review_strategy_comparisons.csv', index=False)

    # Nothing in this review is allowed to regenerate, restyle or refit the evidence.
    registry = pd.read_csv(P/'tables/figure_registry.csv')
    for row in registry.itertuples():
        check(sha(P/row.png) == row.image_sha256, 'existing_figures_unchanged')
    for row in json.loads((P/'audit/frozen_before_phase8.json').read_text())['files']:
        check(sha(ROOT/row['path']) == row['sha256'], 'frozen_prior_results_unchanged')
    contexts = {'cpu':4822, 'nn':1513, 'phase7/linear':3414,
                'phase7/A_contexts':110, 'phase7/B_contexts':55}
    check(all(len(list((cache/name).glob('*/meta.json')))==n for name,n in contexts.items()), 'existing_fit_counts')
    for path in (P/'src').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                check(node.func.attr not in ['fit','fit_transform','backward','step'], 'no_training_calls')
    manifest = dict(passed=True, reviewed_commit=subprocess.check_output(['git','rev-parse','ae542aa'],cwd=ROOT,text=True).strip(),
        raw_target_elements_checked=checked_raw, clean_target_elements_checked=checked_clean,
        delay_windows={gas:sum(r['gas']==gas for r in delay_rows) for gas in gases},
        Q2_prior_results=prior_macro[['gas','macro_rmse','macro_gain_percent']].to_dict('records'),
        final_zero_lead_branch_counts=final[final.horizon_s.eq(0)].groupby(['gas','chosen']).size().rename('folds').reset_index().to_dict('records'),
        final_zero_lead_same_global_predictions=int(pd.DataFrame(deltas).query('horizon_s==0').predictions_identical.sum()),
        source_time_mapping='target_index = source_index + 2*h; no Q2 alignment shift',
        new_model_fits=0, new_figures=0, checks_by_category=counts,
        sources=[dict(path=path,sha256=value) for path,value in sorted(sources.items())])
    dump(P/'audit/problem_evidence_review.json', manifest)
    print('Problem/implementation/evidence review passed; no plotting or training')


if __name__ == '__main__':
    run()
