"""Create source/code reading evidence; no external repository is executed."""
from pathlib import Path
import json,subprocess
from .io import ROOT,CACHE,sha256

def run():
    dest=ROOT/'problem3/references';base=CACHE/'problem3';a=json.loads((base/'acquisition.json').read_text())
    statuses=['publisher abstract; fulltext unavailable','fulltext PDF, methods/experiments/conclusions','publisher full HTML, sections 2-4 and validation','publisher abstract/section snippets + official source; fulltext unavailable','author corrected PDF, sections 2-4 + official source','publisher abstract/snippets + official source; fulltext unavailable','full PDF, sections 3-5 and appendix + official source','full PMLR PDF, sections 3-5 + official source','publisher abstract/section snippets; fulltext unavailable']
    for i,r in enumerate(a['papers']):
        r['reading_scope']=statuses[i];r['fetched_fulltext']=False
        candidates=[base/(r['id']+s) for s in ['.pdf','.html']]
        if i in [1,4,6,7] and candidates[0].exists():
            p=candidates[0];r.update(path=str(p),sha256=sha256(p),fetched_fulltext=True)
        elif i==2:r['fetched_fulltext']=True
        r['initial_http_status']=r.pop('status',None)
        r['trained_or_reproduced']=False
        r['primary_url']=r['url']
        if i==1:r['primary_url']='https://mdpi-res.com/d_attachment/applsci/applsci-16-03059/article_deploy/applsci-16-03059.pdf'
        if i==4:r['primary_url']='https://dirge1.github.io/shishun_chen.github.io/papers/Chen2026_AEI_TDPCM.pdf'
    selected={
      'VTR-based-Soft-Sensor':['README.md','Numerical examples/IDE_VTD/fitness.m','Numerical examples/IDE_VTD/IDE.m','Numerical examples/IDE-VBGMR/fitness2.m','Numerical examples/IDE-VBGMR/Main.m'],
      'TDPCM':['README.md','1. case_de/1. causal inference/3. TDPCM (Fig.6 b)/main_PCM_E4.m','1. case_de/1. causal inference/3. TDPCM (Fig.6 b)/CCM.m','1. case_de/2. soft sensor modelling/test_PCM.m'],
      'model_preprocessing_comparison_spectral_analysis':['README.md','LICENSE','requirements.yml','lasso_wavelet_code/iplsForwardModel.m','lasso_wavelet_code/kSelectPLS_MCCV.m','lasso_wavelet_code/plsModel.m','cnn_script.ipynb'],
      'TCN':['README.md','LICENSE','TCN/tcn.py'],
      'MoLE':['README.md','requirements.txt','models/MoLE_RLinear.py','models/MoLE_DLinear.py','models/MoLE_RMLP.py','utils/headdropout.py','layers/Invertible.py']}
    for r in a['repos']:
        p=Path(r['path']);r['inspected_files']=[dict(path=s,sha256=sha256(p/s)) for s in selected[p.name]]
        r['license_result']='MIT' if p.name in ['TCN','model_preprocessing_comparison_spectral_analysis'] else 'No LICENSE found; read-only reference, no source copied'
        r['execution']='static reading only; no model training or performance reproduction'
        r['github_url']='https://github.com/'+r['repo']
    (dest/'evidence.json').write_text(json.dumps(a,indent=2,ensure_ascii=False)+'\n')
    # Fill metadata only from retrieved primary pages / author source, not guesses.
    b=json.loads((dest/'bibliography.json').read_text())
    fill={0:dict(title='Dynamic prediction of flue gas information driven by converter mouth flame spectral information',authors=['Xuesong Gao','Bowen Dong','Yue Wu','Yang Han'],journal=['Ironmaking & Steelmaking'],volume='53',issue='2',page='232-240',published={'date-parts':[[2026,3]]},online_first='2024-08-22',url='https://doi.org/10.1177/03019233241273473',metadata_source='publisher abstract page'),3:dict(title='Refining data-driven soft sensor modeling framework with variable time reconstruction',authors=['Le Yao','Zhiqiang Ge'],journal=['Journal of Process Control'],volume='87',page='91-107',published={'date-parts':[[2020,3]]},url='https://doi.org/10.1016/j.jprocont.2020.01.009',metadata_source='publisher page and author README'),5:dict(title='A comparative analysis of deep learning and chemometric approaches for spectral data modeling',authors=['Rúben Gariso','João P. L. Coutinho','Tiago J. Rato','Marco S. Reis'],journal=['Analytica Chimica Acta'],volume='1347',page='343766',published={'date-parts':[[2025,4,15]]},url='https://doi.org/10.1016/j.aca.2025.343766',metadata_source='publisher/PubMed abstract and official repository'),6:dict(title='An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling',authors=['Shaojie Bai','J. Zico Kolter','Vladlen Koltun'],arxiv='1803.01271',year=2018,url='https://arxiv.org/abs/1803.01271',metadata_source='full arXiv PDF'),7:dict(title='Mixture-of-Linear-Experts for Long-term Time Series Forecasting',authors=['Ronghao Ni','Zinan Lin','Shuaiqi Wang','Giulia Fanti'],journal=['Proceedings of Machine Learning Research'],volume='238',page='4672-4680',year=2024,url='https://proceedings.mlr.press/v238/ni24a.html',metadata_source='official PMLR paper page')}
    for i,v in fill.items():b[i].update(v)
    (dest/'bibliography.json').write_text(json.dumps(b,ensure_ascii=False,indent=2)+'\n')
    text='# 文献索引及阅读覆盖\n\n正式研究笔记见[研究笔记](研究笔记.md)，精确版本与源码文件指纹见[evidence.json](evidence.json)。全文可读5篇；其余4篇为摘要/节选及可获取代码研究，未虚构全文阅读或性能复现。\n\n|编号|论文|实际阅读|代码|\n|---|---|---|---|\n'
    mapping={3:'VTR-based-Soft-Sensor',4:'TDPCM',5:'model_preprocessing_comparison_spectral_analysis',6:'TCN',7:'MoLE'}
    for i,(paper,r) in enumerate(zip(b,a['papers'])):text+=f"|{r['id']}|[{paper['title']}]({paper['url']})|{r['reading_scope']}|{mapping.get(i,'未确认官方公开仓库')}|\n"
    text+='\n## 外部仓库固定版本\n\n'
    for r in a['repos']:text+=f"- [{r['repo']}]({r['github_url']}/tree/{r['commit']})：`{r['commit']}`；{r['license_result']}。本地路径 `{r['path']}`。\n"
    text+='\n## 阅读缺口\n\nR01的FFT轴、网络参数与验证划分，R04完整工业对照，R06完整原文图表，R09贝叶斯权重及更新公式仍需全文。Phase 1方法适用性评价可据公开证据完成，但不能把这四篇标为已完成全文精读。MATLAB/PyTorch仓库均未训练，不提供复现指标。\n'
    (dest/'README.md').write_text(text)

if __name__=='__main__':run()
