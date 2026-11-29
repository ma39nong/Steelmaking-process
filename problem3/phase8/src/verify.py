"""Check manuscript bindings, frozen evidence, figure fonts and local fit counts."""
import ast
import json
import re
import subprocess
import numpy as np
import pandas as pd
from .collect import ROOT, BASE, P, sha, dump


def run():
    counts = {}

    def check(condition, category):
        if not condition:
            raise AssertionError(category)
        counts[category] = counts.get(category, 0) + 1

    before = json.loads((P/'audit/frozen_before_phase8.json').read_text())
    for row in before['files']:
        check(sha(ROOT/row['path']) == row['sha256'], 'frozen_tracked_files')
    current_frozen=json.loads((P/'audit/revision_frozen_sources.json').read_text())
    for row in current_frozen['files']:
        check(sha(ROOT/row['path']) == row['sha256'], 'revision_frozen_scientific_evidence')
    for row in json.loads((P/'audit/source_manifest.json').read_text()):
        check(sha(ROOT/row['path']) == row['sha256'], 'result_source_hashes')
    from problem3.continuous.src.common import fingerprint_sources
    inputs = fingerprint_sources()
    check(len(inputs) == 30, 'raw_and_Q1_Q2_input_fingerprints')

    registry = pd.read_csv(P/'tables/results_registry.csv')
    checks = pd.read_csv(P/'audit/macro_reconciliation.csv')
    check(len(registry) == len(checks) == 2358, 'registered_macro_rows')
    check(checks.heats.eq(10).all() and checks.checked_metrics.sum() == 20830,
          'ten_heat_metric_reconciliation')
    check(registry.protocol_id.nunique() == 9, 'separate_protocols')
    # Independently verify each registry row against its original macro row.
    sources = {name: pd.read_csv(BASE/name) for name in registry.source_table.unique()}
    for row in registry.to_dict('records'):
        original = sources[row['source_table']].iloc[int(row['source_row'])]
        for key in original.index:
            if key.startswith('macro_'):
                check(np.isclose(row[key], original[key], equal_nan=True), 'registry_metric_bindings')

    paper = P/'paper/第三问论文正文.md'
    text = paper.read_text()
    check(re.findall(r'^## (3\.[1-4]) ', text, re.M)==['3.1','3.2','3.3','3.4'], 'four_paper_subsections')
    check(len(re.findall(r'^\*\*Table \d\.', text, re.M)) == 4, 'four_main_manuscript_tables')
    check(len(re.findall(r'!\[', text)) == 13, 'five_main_six_appendix_two_inherited_figures')
    check(re.findall(r'^\*Figure ([1-5])\.',text,re.M)==list('12345'), 'main_figure_order')
    check(text.count(r'\[') == text.count(r'\]'), 'display_math_delimiters')
    # Review the saved selection logic, rather than selecting a new outer winner.
    policy_groups=json.loads((BASE/'phase3/configs/policy_groups.json').read_text())
    check(set(policy_groups['fusion']) < set(policy_groups['best']), 'fusion_is_a_proper_subset_of_global_candidates')
    key_columns=['outer','gas','horizon_s']
    p3_choices=pd.read_csv(BASE/'phase3/results/choices.csv')
    p4_choices=pd.read_csv(BASE/'phase4/results/choices.csv')
    g_rows=p3_choices.query('group == "best"').set_index(key_columns).sort_index()
    f_rows=p3_choices.query('group == "fusion"').set_index(key_columns).reindex(g_rows.index)
    e_rows=p4_choices.query('scenario == "fusion"').set_index(key_columns).reindex(g_rows.index)
    selected=pd.read_csv(BASE/'phase5/results/choices.csv').query('task == "final"').set_index(key_columns).reindex(g_rows.index)
    check(len(g_rows)==60 and not selected.inner_score.isna().any(), 'sixty_original_policy_decisions')
    selection_review=[]
    for key in g_rows.index:
        g,f,e,s=(frame.loc[key] for frame in [g_rows,f_rows,e_rows,selected])
        check(np.isclose(s.global_inner,g.inner_score,rtol=0,atol=1e-12) and
              np.isclose(s.ensemble_inner,e.inner_score,rtol=0,atol=1e-12), 'G_E_scores_match_original_selection')
        check(g.inner_score<=f.inner_score+1e-12, 'global_inner_score_not_above_fusion_subset')
        check(np.isclose(s.inner_score,min(g.inner_score,e.inner_score),rtol=0,atol=1e-12), 'Final_compares_the_two_saved_inner_scores')
        check(bool(s.uses_ensemble)==bool(e.inner_score<g.inner_score), 'Final_strict_comparison_and_global_tie_rule')
        selection_review.append(dict(outer=key[0],gas=key[1],horizon_s=int(key[2]),
            global_candidate=g.chosen,fusion_candidate=f.chosen,context_candidate=e.chosen,
            J_global=float(g.inner_score),J_fusion=float(f.inner_score),J_context=float(e.inner_score),
            J_selected=float(s.inner_score),uses_context=bool(s.uses_ensemble)))
    check(all(phrase in text for phrase in ['融合子集','外层均值不参与重新指定输出','未来总量']),
          'manuscript_explains_selection_role_and_Q2_information_boundary')
    check(r'\widehat y^{\mathrm{expert}}' in text and r'\xi_{-1}=0' in text,
          'expert_candidate_notation_and_finite_GRU_window')
    from problem3.src.io import frozen_path
    review_sources=[BASE/r for r in ['phase3/configs/policy_groups.json','phase3/results/choices.csv',
        'phase4/results/choices.csv','phase5/results/choices.csv','phase5/src/select.py',
        'phase3/src/networks.py','continuous/src/data.py','src/io.py']]
    review_sources += [frozen_path('q2','problem2/final/reports/'+name) for name in
        ['问题二_中文论文_正式章节版.md','数据交接与第三问使用说明.md','数据字典与接口说明.md']]
    dump(P/'audit/policy_selection_review.json',dict(passed=True,tasks=60,
        fusion_proper_subset=True,all_inner_score_relations_hold=True,
        scope='read-only review of saved decisions and Q2 handoff; no new fitting or outer-result selection',
        sources=[dict(path=str(path),sha256=sha(path)) for path in review_sources],records=selection_review))
    for md in P.rglob('*.md'):
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', md.read_text()):
            if not target.startswith(('https://', 'http://', '#')):
                check((md.parent/target.split('#')[0]).exists(), 'local_markdown_links')
    for table in json.loads((P/'audit/manuscript_table_bindings.json').read_text()):
        block = re.search(rf'\*\*Table {table["table"]}\. [^\n]+\*\*\n\n((?:\|[^\n]*\n)+)', text)[1]
        rows = [[c.strip() for c in line.strip().strip('|').split('|')]
                for line in block.strip().splitlines()]
        check(rows[0] == table['headers'] and rows[2:] == table['rows'], 'numeric_markdown_table_rows')

    for table in json.loads((P/'audit/supplement_table_bindings.json').read_text()):
        block=re.search(r'<!-- '+table['slot']+r' -->\n(.*?)\n<!-- END_'+table['slot']+r' -->',text,re.S)[1]
        rows=[[c.strip() for c in line.strip().strip('|').split('|')] for line in block.strip().splitlines()]
        check(rows[0]==table['headers'] and rows[2:]==table['rows'], 'supplement_tables_bound_to_existing_results')
    check('placeholder' not in text and 'Phase 4 Fusion-Context Selected Candidate' in text, 'complete_manuscript_and_E_identity')
    dim=pd.read_csv(P/'tables/review_history_dimensions.csv')
    check(len(dim)==60 and dim.history_feature_dim.value_counts().to_dict()=={112:33,32:24,64:3}, 'H60_actual_feature_dimensions')
    check(dim.history_frames.eq(60).all() and dim.span_s.eq(29.5).all(), 'H60_input_is_distinct_from_common_support')
    model_bindings=json.loads((P/'audit/revision_model_bindings.json').read_text())
    for row in model_bindings['sources']:
        check(sha(ROOT/row['path'])==row['sha256'], 'formula_code_and_result_sources')
    choices=pd.read_csv(BASE/'phase3/results/choices.csv')
    check(choices[choices.chosen.eq('Phase2_H60')].groupby('group').size().to_dict()=={'traditional':27}, 'H60_selection_roles')
    # Independently recompute distances and current weights from saved inputs/contexts.
    # No Context object or fitting entry point is invoked here.
    from scipy.special import softmax
    from pathlib import Path
    datafolder=Path(json.loads((BASE/'research/cache/continuous/data_current.json').read_text())['folder'])
    routing_errors=[]
    for heat in pd.read_csv(BASE/'final/tables/heat_index.csv').heat:
        context=json.loads((BASE/f'phase4/results/{heat}_fusion_context.json').read_text())
        check(heat not in context['train'] and len(context['train'])==9, 'routing_uses_training_only_context')
        with np.load(datafolder/f'{heat}.npz') as d:
            state=(d['fusion'][d['idx']]-np.array(context['mu']))/np.array(context['sd'])
        anchors=np.array(context['anchors']);E=np.array(context['errors'])
        D=np.min(np.mean((state[:,None,None,:]-anchors[None,:,:,:])**2,axis=-1),axis=2)
        with np.load(BASE/f'phase4/results/{heat}_fusion_routing.npz') as saved:
            check(np.allclose(D,saved['distance'],rtol=1e-6,atol=1e-6), 'candidate_distance_formula_matches_saved_routing')
            for temperature in [.3,1.,3.]:
                w=softmax(-(D[:,:,None]+E[None,:,:])/temperature,axis=1)
                delta=float(np.max(np.abs(w-saved['hybrid_'+str(temperature)])))
                routing_errors.append(delta)
                check(delta<1e-6, 'candidate_dynamic_weight_formula_matches_saved_routing')
                check((w>=0).all() and np.allclose(w.sum(1),1), 'expert_simplex_constraints')
    # Diagram wording and dependencies are reviewed alongside the actual source bindings.
    first=(P/'figures/01_temporal_mapping.svg').read_text()
    second=(P/'figures/02_combination_solver.svg').read_text()
    check(all(v in first for v in ['Spectral history','Process state','Input cutoff','Gas-flow targets']), 'temporal_figure_input_identities')
    check(not any(v in first for v in ['Phase2_H60','264-D','32 / 64 / 112']), 'temporal_figure_avoids_experiment_parameters')
    check(all(v in second for v in ['Learn from nine training heats','Predict an unseen heat','G: global selection','E: fusion-context selection','Selected predictor','Inner validation']), 'solver_training_prediction_relationships')
    check(not any(v in second for v in ['State distances','Current weights','softmax','Expert predictions']), 'candidate_routing_not_the_Final_main_diagram')
    figures = pd.read_csv(P/'tables/figure_registry.csv')
    check(len(figures)==11 and figures.placement.eq('正文').sum()==5, 'figure_registry_roles')
    for row in figures.itertuples():
        check(sha(P/row.png) == row.image_sha256, 'figure_hashes')
        check(sha(BASE/row.data_source) == row.data_sha256, 'plot_source_hashes')
    plot_manifest=json.loads((P/'audit/figure_data_manifest.json').read_text())
    for row in plot_manifest['sources']+plot_manifest['local_plot_data']:
        check(sha(ROOT/row['path'])==row['sha256'], 'frozen_figure_data_sources')
    check(plot_manifest['original_observations_uploaded'] is False and plot_manifest['new_fits']==0, 'plot_only_scope')
    cases=pd.read_csv(P/'tables/representative_cases.csv')
    per_heat=pd.read_csv(BASE/'final/results/comparison_per_heat.csv')
    for gas in ['co','co2']:
        ordered=per_heat.query('gas == @gas and candidate == "final" and horizon_s == 0 and evaluation_label == "y"').sort_values(['rmse','outer'])
        for role,rank in [('median',5),('maximum',10)]:
            case=cases[cases.gas.eq(gas)&cases.role.eq(role)].iloc[0]
            check(case.heat==ordered.iloc[rank-1].outer and case['rank']==rank, 'objective_case_selection')
    from .plot_data import HEATS, LOCAL
    check(sum(h.startswith('6B') for h in HEATS)==4 and all(h.startswith('6C') for h in HEATS[4:]), 'grid_boundary_identity')
    for gas in ['co','co2']:
        for heat in HEATS:
            curve=pd.read_csv(LOCAL/f'{heat}_{gas}_primary.csv')
            row=per_heat.query('outer == @heat and gas == @gas and candidate == "final" and horizon_s == 0 and evaluation_label == "y"').iloc[0]
            check(np.isclose(np.sqrt(np.mean((curve.final-curve.observed)**2)),row.rmse,atol=1e-10), 'unsmoothed_primary_curve_metrics')
            with np.load(BASE/f'phase5/results/{heat}_ablation_predictions.npz') as z:
                check(np.allclose(curve.process_fixed,z['process_lgbm_no_flow'][:,['co','co2'].index(gas)],atol=1e-10), 'fixed_baseline_curve_identity')
            full=pd.read_csv(LOCAL/f'{heat}_{gas}_full.csv')
            check(full.loc[~full.primary_support,'process_fixed'].isna().all(), 'fixed_baseline_support')
    role_table=pd.read_csv(P/'tables/plot_final_input_roles.csv')
    identities=pd.read_csv(P/'tables/review_final_strategy_identity.csv').query('horizon_s == 0')
    raw_choices=pd.read_csv(BASE/'phase5/results/choices.csv').query('task == "final" and horizon_s == 0')
    feature_configs={**json.loads((BASE/'phase2b/configs/candidates.json').read_text()),
                     **json.loads((BASE/'phase3/configs/cpu_candidates.json').read_text()),
                     **json.loads((BASE/'phase3/configs/neural_candidates.json').read_text())}
    check(len(role_table)==20 and role_table.tag.value_counts().to_dict()=={'F':11,'P':7,'E':2}, 'all_twenty_curve_input_roles')
    palette=json.loads((P/'audit/figure_fonts.json').read_text())['input_role_colors']
    for row in role_table.itertuples():
        original=raw_choices[(raw_choices.outer==row.heat)&(raw_choices.gas==row.gas)].iloc[0]
        if original.uses_ensemble: expected_role='E'
        else:
            cfg=feature_configs[original.chosen.split(':',1)[1]]
            if cfg['feature'] in ['time','oxygen','time_oxygen','process']:expected_role='P'
            elif cfg['feature'] in ['fusion','fusion_hist'] or cfg.get('fusion'):expected_role='F'
            else:raise AssertionError('Unrepresented optical-only Final input role')
        check(row.tag==expected_role and row.chosen==original.chosen and row.color==palette[row.tag], 'curve_tag_from_original_Final_decision')
        svg=(P/f'figures/0{3+["co","co2"].index(row.gas)}_all_heat_{row.gas}.svg').read_text()
        check(f'{row.heat}  [{row.tag}]' in svg, 'curve_panel_identity_label')
    overview=pd.read_csv(P/'tables/plot_information_sources.csv')
    expected_keys={'time','pure','process','global_fusion','final'}
    check(len(overview)==100 and set(overview.candidate)==expected_keys, 'five_information_source_policies_all_heats')
    for row in overview.itertuples():
        old=per_heat.query('outer == @row.heat and gas == @row.gas and candidate == @row.candidate and horizon_s == 0 and evaluation_label == "y"').iloc[0]
        check(np.isclose(row.rmse,old.rmse,rtol=0,atol=1e-12), 'information_source_plot_retains_original_errors')
    original_macro=pd.read_csv(BASE/'final/tables/comparison_macro.csv')
    for (gas,key),rows in overview.groupby(['gas','candidate']):
        value=original_macro.query('gas == @gas and candidate == @key and horizon_s == 0 and evaluation_label == "y"').macro_rmse.iloc[0]
        check(np.isclose(rows.macro_rmse,value,rtol=0,atol=1e-12).all(), 'information_source_means_match_frozen_macro_table')
    contexts=pd.read_csv(P/'tables/plot_context_comparison.csv')
    check(len(contexts)==120 and contexts.groupby(['gas','candidate']).size().eq(10).all(), 'context_comparison_retained_in_appendix')
    for row in contexts.itertuples():
        old=per_heat.query('outer == @row.outer and gas == @row.gas and candidate == @row.candidate and horizon_s == 0 and evaluation_label == "y"').iloc[0]
        check(np.isclose(row.rmse,old.rmse,rtol=0,atol=1e-12), 'appendix_context_errors_unchanged')
    check(not (P/'figures/05_combination_comparison.png').exists() and not (P/'tables/plot_main_combinations.csv').exists(), 'superseded_main_comparison_removed')
    rapid=pd.read_csv(P/'tables/plot_rapid_intervals.csv')
    for row in rapid.itertuples():
        ref=per_heat.query('outer == @row.heat and gas == @row.gas and candidate == "final" and horizon_s == 0 and evaluation_label == "y"').iloc[0]
        check(np.isclose(row.rapid_rmse,ref.rapid_rmse) and row.rapid_n==ref.rapid_n, 'rapid_interval_metrics_unchanged')
    fonts = json.loads((P/'audit/figure_fonts.json').read_text())
    for f in fonts['shared_config']['fonts']:
        check(f['family'] == 'Times New Roman' and sha(f['file']) == f['sha256'], 'true_Times_New_Roman')
    for fig in fonts['new_figures']:
        output = subprocess.check_output(['pdffonts', str(P/'figures'/(fig['name']+'.pdf'))], text=True)
        lines = output.splitlines()[2:]
        check(bool(lines) and all('TimesNewRoman' in line and ' yes ' in line for line in lines), 'embedded_PDF_fonts')
        from PIL import Image
        name=fig['name']
        check(Image.open(P/'figures'/(name+'.png')).size==(round(fig['width_inches']*300),round(fig['height_inches']*300)), '300_dpi_paper_width')
        check((P/'figures/previews'/(name+'.png')).exists(), 'one_current_PDF_preview')
    check(len(list((P/'figures/previews').glob('*.png')))==11 and len(list((P/'figures').glob('*.png')))==11, 'no_superseded_figure_outputs')

    primary = pd.read_csv(P/'tables/01_primary_policy.csv')
    claims = []
    for gas, strings in [('co', ['6.5995', '5.022', '0.832', '0.360']),
                         ('co2', ['2.3240', '1.910', '0.507', '0.470'])]:
        r = primary[primary.candidate.eq('final') & primary.gas.eq(gas)].iloc[0]
        for metric, digits, printed in zip(['rmse', 'mae', 'r2', 'nrmse'], [4, 3, 3, 3], strings):
            check(f'{r["macro_"+metric]:.{digits}f}' == printed and printed in text, 'primary_prose_metrics')
            claims.append(dict(gas=gas, metric=metric, value=r['macro_'+metric], printed=printed,
                               source='final/tables/comparison_macro.csv'))
        time_rmse = primary[primary.candidate.eq('time') & primary.gas.eq(gas)].macro_rmse.iloc[0]
        gain = 100*(1-r.macro_rmse/time_rmse)
        check(f'{gain:.2f}%' in text, 'ratio_and_paired_gains_distinguished')
    domain = pd.read_csv(P/'tables/03_domain_mapping.csv')
    co = domain[domain.gas.eq('co')].set_index('candidate').macro_rmse
    check(np.isclose(100*(1-co.policy_A2/co.policy_A0), 3.144564617611978), 'A2_macro_gain')
    gf = pd.read_csv(P/'tables/global_fusion_identity.csv')
    check(gf.groupby(['gas', 'chosen']).size().to_dict() ==
          {('co', 'ET_F'): 3, ('co', 'XGB_F'): 7, ('co2', 'ET_F'): 1, ('co2', 'XGB_F'): 9},
          'Global_Fusion_policy_identity')
    pd.DataFrame(claims).to_csv(P/'audit/primary_prose_metrics.csv', index=False)

    # Existing local artifacts are counted, never loaded for fitting.
    cache = BASE/'research/cache/continuous'
    expected = {'cpu': 4822, 'nn': 1513, 'phase7/linear': 3414,
                'phase7/A_contexts': 110, 'phase7/B_contexts': 55}
    actual = {name: len(list((cache/name).glob('*/meta.json'))) for name in expected}
    check(actual == expected, 'existing_training_artifact_counts')
    for script in (P/'src').glob('*.py'):
        tree = ast.parse(script.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                check(node.func.attr not in {'fit', 'fit_transform', 'backward', 'step'}, 'no_training_calls')
    check(not (P/'tables/plot_main_expert_forest.csv').exists(), 'superseded_mixed_plot_table_removed')
    check(not list(P.rglob('*.docx')), 'Markdown_only_document_format')
    test_log = __import__('pathlib').Path('/tmp/apmcm-phase8-pytest.log')
    if test_log.exists():
        match = re.search(r'(\d+) passed.* in ([\d.]+)s', test_log.read_text())
        check(match is not None and int(match[1]) == 108, 'problem3_regression_tests')
        tests = dict(passed=int(match[1]), seconds=float(match[2]), command='python -m pytest problem3 -q')
    else:
        tests = dict(status='not run in this environment')
    dump(P/'audit/validation.json', dict(passed=True, checks_by_category=counts,
          frozen_files=len(before['files']), frozen_input_files=len(inputs),
          macro_rows=len(registry), metric_equalities=20830, existing_training_units=actual,
          new_model_fits=0, protected_revision_files=len(current_frozen['files']), routing_weight_max_abs_difference=max(routing_errors), main_figures=5, appendix_figures=6, inherited_appendix_figures=2, tables=4,
          chinese_characters=sum('\u4e00' <= c <= '\u9fff' for c in text), regression_tests=tests))
    print('Phase8 manuscript, provenance, fonts and frozen-evidence checks passed')


if __name__ == '__main__':
    run()
