"""Editorial acceptance: independent old-table checks and protected-result hashes."""
from pathlib import Path
import csv,hashlib,json,re,subprocess
import numpy as np
import pandas as pd
from .delay_audit import write_csv,write_json

FINAL_TEXT_BASE='032c3e4'  # Approved chapter before the final event-evidence update
ROOT=Path(__file__).resolve().parents[2];BASE='8c8cea5';EDITORIAL_BASE='94cb15f';OUT=ROOT/'problem2/final/relationships';REPORTS=ROOT/'problem2/final/reports'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def original(path):return subprocess.check_output(['git','show',BASE+':'+str(path.relative_to(ROOT))],cwd=ROOT)


def tables(body,prefix=''):
    lines=body.splitlines();found={}
    for i,line in enumerate(lines):
        match=re.match(r'^表('+prefix+r'\d+) ',line)
        if not match:continue
        j=i+1
        while j<len(lines) and not lines[j].startswith('|'):j+=1
        cells=[]
        while j<len(lines) and lines[j].startswith('|'):
            r=[v.strip() for v in lines[j].strip('|').split('|')]
            if not all(set(v)<=set('-: ') for v in r):cells.append(r)
            j+=1
        found[match[1]]=cells
    return found


def run():
    chapter=REPORTS/'问题二_中文论文_正式章节版.md';supp=REPORTS/'问题二_补充统计与验证.md'
    body=chapter.read_text();extra=supp.read_text();prior=tables(original(chapter).decode());current=tables(body);appendix=tables(extra,'S')
    assert list(current)==list('123456') and list(appendix)==['S1','S2','S3','S4','S5','S6']
    assert re.findall(r'^## (6\.\d+) ',body,re.M)==['6.1','6.2','6.3','6.4']
    assert not any(word in body for word in ['SHA256','用户确认','Release','NPZ','冻结','Git','V2','复现命令','暂停新增','提交'])
    before=subprocess.check_output(['git','show',EDITORIAL_BASE+':'+str(chapter.relative_to(ROOT))],cwd=ROOT,text=True)
    assert current==tables(before), 'academic expression changed a table'
    formulas=re.findall(r'\\\[(.*?)\\\]',body,re.S)
    assert len(formulas)==8 and formulas==re.findall(r'\\\[(.*?)\\\]',before,re.S), 'academic expression changed a model formula'
    approved=subprocess.check_output(['git','show',FINAL_TEXT_BASE+':'+str(chapter.relative_to(ROOT))],cwd=ROOT,text=True)
    outside=lambda text:text.split('## 6.4 ')[0]
    assert outside(body)==outside(approved), 'changes outside authorized section 6.4'
    checked=[dict(item='existing_models_and_main_tables',pass_check=True,evidence='All six main tables and eight displayed model formulas match 94cb15f'),
             dict(item='authorized_event_evidence_update',pass_check=True,evidence='Only section 6.4 changed relative to 032c3e4; sections 6.1 through 6.3 and all supplement tables preserved')]
    def compare(label,a,b):
        assert a==b,label
        checked.append(dict(item=label,pass_check=True,evidence=f'{len(a)-1} rows; every displayed cell matches pre-edit source'))
    for new,old in [('1','1'),('3','2'),('4','4'),('5','6')]:compare('main_table_'+new,current[new],prior[old])
    compare('main_table_6',current['6'],[r[:-1] for r in prior['8']])
    for new,old in [('S1','3'),('S2','5'),('S3','7')]:compare('supplement_table_'+new,appendix[new],prior[old])
    source=pd.read_csv(ROOT/'problem2/research/signal_fidelity/results/source_fidelity.csv')
    controls=pd.read_csv(ROOT/'problem2/research/signal_fidelity/results/negative_controls.csv')
    for i,method in enumerate(['formal','SG11'],1):
        peak=source.query('domain=="raw_background" and duration_s==4 and acquisition=="grid_0.01" and method==@method').peak_ratio.median()
        ripple=controls.query('signal=="oxygen" and acquisition=="empirical_hold" and method==@method').constant_flow_ripple_cv.median()
        assert current['2'][i][1:]==[f'{100*peak:.1f}',f'{100*ripple:.1f}']
    checked.append(dict(item='main_table_2',pass_check=True,evidence='Two metrics recomputed from separate explicitly defined controlled conditions'))
    chain=pd.read_csv(ROOT/'problem2/research/measurement_chain/results/background_trials.csv')
    chain=chain.query('scenario=="known_addition" and duration_s==4')
    keys=['heat_id','gas','seed','center_index','duration_s','truth_s']
    paired=chain.pivot(index=keys,columns='method',values='correct')
    assert len(paired)==1200 and paired.notna().all().all()
    assert int(paired.direct_flow.sum())==1199 and int(paired.raw_counter_chain.sum())==3
    assert '1200组配对受控条件中有1199组正确恢复时滞' in body and '正确恢复数降至3组' in body
    assert '各项均为窗口级候选估计' in body and all(len(r)==7 for r in current['6'])
    checked.append(dict(item='measurement_chain_delay_recovery',pass_check=True,evidence='1200 matched controlled conditions per entry; accepted and error <=1 s: direct flow 1199, cumulative reconstruction 3'))
    bands=pd.read_csv(OUT/'delay_flow_summary.csv')
    for gas,expected in [('co',[27.5,7.5,40.0]),('co2',[7.5,15.0,36.5])]:
        values=[float(bands[(bands.gas==gas)&(bands.flow_band==level)].delay_median_s.iloc[0]) for level in ['low','medium','high']]
        assert values==expected
    accepted=pd.read_csv(ROOT/'problem2/final/delay_audit/accepted_windows.csv')
    threshold=float(bands[bands.flow_band=='high'].flow_min_m3_s.iloc[0])
    high=accepted[(accepted.gas=='co2')&(accepted.flow_m3_s>=threshold)]
    assert len(high)==5 and set(high.heat_id)=={'6C02057'} and int((high.best_delay_s==36.5).sum())==3
    assert '呈先减小后增大的非单调特征' in body and '表现为逐层增大' in body
    checked.append(dict(item='gas_specific_delay_interpretation',pass_check=True,evidence='CO nonmonotone medians; CO2 increasing medians; high-flow CO2 has 5 windows in heat 6C02057, 3 at 36.5 s; checked against existing records'))
    events=ROOT/'problem2/research/real_event_validation/results'
    candidates=pd.read_csv(events/'source_candidates.csv').drop_duplicates(['heat_id','event_id'])
    pairs=pd.read_csv(events/'previous_unique_pairs.csv')
    windows=pd.read_csv(events/'baseline_24_window_review.csv')
    assert len(candidates)==959 and not (candidates.other_sources_within_60s==0).any()
    assert len(windows)==24 and set(windows.physical_event_identity)=={'uncertain'}
    assert len(pairs)==4 and dict(pairs.method.value_counts())=={'v2':3,'events':1}
    assert (pairs.source_polarity==-1).all() and not pairs.validated_physical_match.any()
    assert '959个共享氧枪源候选' in body and '隔离条件的数量为0' in body
    assert '3条来自局部互相关的事件适配' in body and '1条来自直接事件方法' in body
    assert '真实炉次背景上的合成信号注入' in body and '而非真实工艺的物理时滞' in body
    assert '既不确立也不否定' in body and '固定、线性及反比例流量—时滞模型均不进行拟合' in body
    assert '## 6.4 不同氧枪流量下的候选时滞估计与可辨识性' in body
    prior_supp=subprocess.check_output(['git','show',FINAL_TEXT_BASE+':'+str(supp.relative_to(ROOT))],cwd=ROOT)
    assert supp.read_bytes()==prior_supp, 'supplement changed outside final wording update'
    checked.append(dict(item='event_level_identifiability',pass_check=True,evidence='959 deduplicated sources, zero isolated candidates, 24 uncertain windows, four descending candidate pairs (3 adapter + 1 direct), zero confirmed pairs; synthetic injection distinguished from physical delay'))


    trials=pd.read_csv(ROOT/'problem2/research/weak_integral/results/trials.csv')
    q=trials.query('acquisition=="ideal" and gas_input=="raw"')
    counts={k:[int(q.query('kind==@k and method==@m and noise_std==.05').correct.sum()) for m in ['ordinary','weak']] for k in ['matched','short','slow']}
    assert counts=={'matched':[44,60],'short':[30,60],'slow':[48,53]}
    assert appendix['S4'][1][1:3]==['44/60','60/60'] and appendix['S4'][2][1:3]==['30/60','60/60']
    coverage=q.query('kind=="short" and method=="weak" and noise_std==.05 and true_delay_s==15 and true_T_s==8')
    assert int(coverage.ci_covers_true_delay.sum())==5
    real=pd.read_csv(ROOT/'problem2/research/weak_integral/results/real_trials.csv')
    assert not real.query('method=="weak"').accepted_with_interval.any()
    checked.append(dict(item='supplement_table_S4',pass_check=True,evidence='Paired recovery counts, short CI coverage and real-data rejection checked against saved experiment outputs'))
    local=pd.read_csv(ROOT/'problem2/research/reference_relations/results/correlations.csv')
    primary=local[local.block_seconds_requested==60]
    for gas,expected in [('co',[.9731516733407831,.35359542471276034,.17665493138758193,.17870548510028292]),('co2',[.9956703414365458,.3401505037092397,.5648784873471184,.6436469296153149])]:
        rel=gas+'_cumulative'
        cases=[('levels','level',0),('levels','detrended',0),('increments','detrended',10),('increments','detrended',20)]
        for (expression,transform,interval),value in zip(cases,expected):
            q=primary[(primary.relation==rel)&(primary.expression==expression)&(primary['transform']==transform)&(primary.interval_s==interval)]
            assert len(q)==10 and np.isclose(q.pearson.median(),value,atol=1e-12)
            assert f'{value:.3f}' in body
    from .final_text import LABELS
    expected5=[];expected6=[]
    for heat in sorted(primary.heat_id.unique()):
        for relation in ['co_instantaneous','co2_instantaneous','co_cumulative','co2_cumulative']:
            q=primary[(primary.heat_id==heat)&(primary.expression=='levels')&(primary.relation==relation)].set_index('transform')
            a,b=q.loc['level'],q.loc['detrended']
            expected5.append([heat,LABELS[relation],f'{a.pearson:.3f} → {b.pearson:.3f}',f'{a.spearman:.3f} → {b.spearman:.3f}'])
        for gas in ['co','co2']:
            for interval in [10,20]:
                q=primary[(primary.heat_id==heat)&(primary.expression=='increments')&(primary.relation==gas+'_cumulative')&(primary.interval_s==interval)].set_index('transform')
                a,b=q.loc['level'],q.loc['detrended']
                ci=lambda key:f'[{b[key+"_low"]:.3f}, {b[key+"_high"]:.3f}]' if pd.notna(b[key+'_low']) else '时间支持不足'
                expected6.append([heat,gas.upper(),str(interval),f'{a.pearson:.3f} → {b.pearson:.3f}',f'{b.spearman:.3f}',ci('pearson'),ci('spearman')])
    assert appendix['S5'][1:]==expected5 and appendix['S6'][1:]==expected6
    for interval in [10,20]:
        q=primary[(primary.expression=='increments')&(primary['transform']=='detrended')&(primary.interval_s==interval)].pivot(index='heat_id',columns='relation',values='pearson')
        assert (q.co2_cumulative>q.co_cumulative).sum()==9
        assert list(q[q.co2_cumulative<=q.co_cumulative].index)==['6C02057']
    assert '均有9炉' in body and '例外为6C02057' in body
    assert '120 s下十炉均不足' in extra and '区间以拟合趋势及残差近似平稳为条件' in extra
    english=(REPORTS/'problem2_section.tex').read_text()
    assert all(v in english for v in ['0.973','0.354','0.996','0.340','0.177','0.179','0.565','0.644','nine of ten heats','6C02057'])
    checked.append(dict(item='reference_relations_integration',pass_check=True,evidence='Eight median correlations, 40 S5 rows, 40 S6 rows and 9/10 paired heat ordering independently verified; Bootstrap scope and LaTeX summary synchronized'))
    # Input fingerprints make references to new research evidence verifiable.
    for r in csv.DictReader((OUT/'manuscript_evidence.csv').open()):assert sha(ROOT/r['source'])==r['sha256']
    preserved=[]
    for path in OUT.glob('*.csv'):
        if path.name in ['manuscript_evidence.csv','manuscript_review.csv','statement_answer_mapping.csv']:continue
        probe=subprocess.run(['git','cat-file','-e',BASE+':'+str(path.relative_to(ROOT))],cwd=ROOT,capture_output=True)
        if probe.returncode==0:
            assert path.read_bytes()==original(path),path
            preserved.append(str(path.relative_to(ROOT)))
    protected=['problem1','problem2/src/q2_pipeline.py','problem2/src/q2_pipeline_v2.py','problem2/src/delay_v2.py',
               'problem2/research','problem2/final/delay_audit','problem2/configs/final_analysis.json']
    assert not subprocess.check_output(['git','diff',FINAL_TEXT_BASE,'--',*protected],cwd=ROOT)
    summary=pd.read_csv(OUT/'heat_summary.csv')
    assert (summary.co_total_m3>summary.co2_total_m3).all(), 'CO/CO2 total ordering changed'
    for r in summary.to_dict('records'):
        assert sha(ROOT/'problem2/final/data'/(r['heat_id']+'_q2_processed.npz'))==r['npz_sha256']
    figures=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',body);assert len(figures)==6
    assert re.findall(r'^图(\d+) ',body,re.M)==list('123456')
    for name in figures:
        path=(chapter.parent/name).resolve();assert path.is_file()
        for ext in ['.png','.pdf','.svg']:
            actual=path.with_suffix(ext).read_bytes();prior_bytes=original(path.with_suffix(ext))
            if ext=='.svg':
                strip=lambda b:re.sub(rb'<dc:date>.*?</dc:date>',b'',b)
                assert strip(actual)==strip(prior_bytes)
            else:assert actual==prior_bytes
        fonts=subprocess.check_output(['pdffonts',str(path.with_suffix('.pdf'))],text=True);col=fonts.splitlines()[0].index('emb');rows=fonts.splitlines()[2:]
        assert rows and all('TimesNewRoman' in r.replace(' ','') and r[col:col+3]=='yes' for r in rows)
    for path in [chapter,supp,REPORTS/'实验配置与复现说明.md',REPORTS/'完整图表清单.md']:
        link_text=re.sub(r'\\\[.*?\\\]','',path.read_text(),flags=re.S)
        link_text=re.sub(r'\\\(.*?\\\)','',link_text,flags=re.S)
        for link in re.findall(r'\]\(([^)]+)\)',link_text):
            if '://' not in link and not link.startswith('#'):assert (path.parent/link.split('#')[0]).exists(),(path,link)
    write_csv(OUT/'manuscript_review.csv',checked)
    mapping=[dict(requirement=r,location=l,assessment=s) for r,l,s in [
        ('异常处理与连续重构','6.1；表1','给出稳健尺度、PCHIP和短响应保留代价'),
        ('六类连续曲线与总量','6.2；表1、2；图1、2','保留SG31与梯形积分；量化平滑权衡'),
        ('四类耗氧关系','6.3；表3至5；图3至6','相关、增量、阶段和跨炉趋势有对应结果'),
        ('不同流量下烟气时滞','6.4；表6','给出分层候选数值；未建立可靠物理函数'),
        ('补充统计与复现','附录表S1至S6；独立交接和复现文档','移出主文的证据仍可追溯')]]
    write_csv(OUT/'statement_answer_mapping.csv',mapping)
    metadata=dict(review_base_commit=BASE,editorial_base_commit=EDITORIAL_BASE,final_manuscript_base_commit=FINAL_TEXT_BASE,final_manuscript_sha256=sha(chapter),main_sections=4,main_tables=6,supplement_tables=6,embedded_core_figures=6,
                  table_checks=checked,preserved_statistical_csvs=preserved,protected_results_unchanged=True,
                  scientific_status='No validated physical flow-delay function',editorial_status='frozen_after_final_event_review',
                  note='Old numeric verification remains valid for unchanged statistical CSVs. New controlled summaries independently checked; no new model selected.')
    write_json(OUT/'paper_review_checklist.json',metadata)
    report='''# 第二问论文审查

6.3节保留此前吸收的参考方案补充研究；本轮仅更新6.4标题、事件复核说明与时滞结论，并标明合成注入试验性质。正文保持四节、六张主表和六组原有核心图；逐炉去趋势、局部增量和条件区间仍列于表S5、S6，本轮未变。未重新计算实验，未修改正式模型、第一问或第三问接口。

| 核查项 | 结果 |
|---|---|
| 修改范围 | 仅6.4更新事件证据；6.1、6.2、6.3及补充材料与032c3e4逐字节一致 |
| 原模型与数值 | 六张主表及八组显示公式保留；原正式统计CSV和图像未变 |
| 累计趋势对照 | CO的Pearson中位数0.973→0.354，CO₂为0.996→0.340，逐项核对研究CSV |
| 局部增量 | 去趋势后10/20秒CO为0.177/0.179，CO₂为0.565/0.644；逐炉比较均为9/10，例外6C02057 |
| 新增补充表 | 表S5的40行和表S6的40行逐单元格核对原始研究结果；Spearman及条件区间完整保留 |
| 时间相关 | 区块30/60/120秒及至少8个记录区块条件明确；时间支持不足时不报告区间 |
| 结论范围 | 同段关联不当作因果或响应时滞；9/10描述性排序不当作气体差异显著性检验 |
| 事件复核 | 959个共享源候选、0个满足隔离条件、24个原接受窗口及4条下降候选配对均与已有记录核对 |
| 时滞模型 | 未确认独立物理配对，固定、线性及反比例模型停止拟合；候选分层不当作物理规律的支持或反证 |
| 合成对照 | 1199/1200与3/1200数值不变，明确为真实背景上的合成信号处理链恢复试验 |
| 同步与追溯 | Markdown、补充材料、LaTeX摘要、生成脚本、数值来源及冻结清单同步 |

研究代码与实验输出均作为只读证据保留。原值相关、共同趋势检验和局部增量形成递进分析；耗氧进度分层与趋势拟合继续描述整炉排放形态，不将统计进度区间称为外部标注操作阶段。

[正式正文](问题二_中文论文_正式章节版.md) · [补充统计与验证](问题二_补充统计与验证.md) · [逐项核对](../relationships/manuscript_review.csv) · [数值来源](../relationships/manuscript_evidence.csv)
'''
    (REPORTS/'第二问最终论文审查.md').write_text(report)
    # Refresh provenance only for editorially changed outputs; preserve old execution identities.
    path=OUT/'provenance.json';prov=json.loads(path.read_text())
    prov['editorial_revision']=dict(base_commit=FINAL_TEXT_BASE,approved_manuscript_sha256=sha(chapter),source='python -m problem2.src.final_manuscript',review='python -m problem2.src.final_review',scope='Final section 6.4 wording and event-evidence update; sections 6.1-6.3, supplement, models, statistics and figures unchanged')
    for r in prov['outputs']:
        p=ROOT/r['path'];r['sha256']=sha(p)
    prov['sources'].update({str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'problem2/src').glob('final_*.py')})
    included={r['path'] for r in prov['outputs']}
    for p in [supp,OUT/'manuscript_evidence.csv']:
        if str(p.relative_to(ROOT)) not in included:prov['outputs'].append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p)))
    write_json(path,prov)
    manifest=OUT/'paper_freeze_manifest.json';old=json.loads(manifest.read_text())
    files={r['path'] for r in old['files']}
    files.update(str(p.relative_to(ROOT)) for p in [events/'source_candidates.csv',events/'previous_unique_pairs.csv',events/'baseline_24_window_review.csv',ROOT/'problem2/research/reference_relations/results/correlations.csv',ROOT/'problem2/research/reference_relations/config.json',ROOT/'problem2/research/reference_relations/results/protocol_lock.json',supp,OUT/'manuscript_evidence.csv',OUT/'manuscript_review.csv',ROOT/'problem2/src/final_manuscript.py',ROOT/'problem2/src/final_manuscript_review.py'])
    write_json(manifest,dict(status='frozen',additional_algorithm_experiments=False,review_base_commit=BASE,editorial_base_commit=EDITORIAL_BASE,final_manuscript_base_commit=FINAL_TEXT_BASE,final_manuscript_sha256=sha(chapter),execution_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        previous_manifest_sha256=sha(manifest),scope='Final section 6.4 candidate-delay and event-identifiability wording; manuscript frozen with synchronized generator and LaTeX; no new experiments or model changes',
        files=[dict(path=p,sha256=sha(ROOT/p)) for p in sorted(files) if (ROOT/p).is_file()]))
    print(f'Manuscript review passed: 4 sections; 6 main tables; 6 supplement tables; {len(preserved)} statistical CSVs unchanged; 6 figures unchanged.',flush=True)


if __name__=='__main__':run()
