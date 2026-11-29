"""Select real Q3 computation modules and give them portable submission imports.

Original research files remain untouched. Only IO/cache wiring and module imports
are adapted; the numerical definitions below are extracted from frozen sources.
"""
from pathlib import Path
import ast
import csv
import hashlib
import io
import json

ROOT=Path(__file__).resolve().parents[2]


def submission_files():
    files={}; provenance=[]
    def add(name, text):
        ast.parse(text,filename=name)
        files['problem3/code/'+name]=text.encode()
    def block(path, names):
        raw=(ROOT/path).read_text();lines=raw.splitlines(True);tree=ast.parse(raw);parts=[]
        for name in names:
            node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
            start=min([node.lineno]+[n.lineno for n in getattr(node,'decorator_list',[])])
            text=''.join(lines[start-1:node.end_lineno])
            provenance.append(dict(module=path,symbol=name,line=start,sha256=hashlib.sha256(text.encode()).hexdigest()))
            parts.append(text)
        return '\n\n'.join(parts)+'\n'
    def whole(path):
        text=(ROOT/path).read_text();provenance.append(dict(module=path,symbol='whole module',sha256=hashlib.sha256(text.encode()).hexdigest()));return text
    feature='"""Original current-frame transforms and strictly left-sided histories."""\nimport numpy as np\nfrom scipy.special import eval_legendre\n\n'
    feature+=block('problem3/phase2/src/features.py',['regrid','band_statistics','history_features','source_indices'])
    feature+=block('problem3/continuous/src/data.py',['causal_process','spectral_features'])
    add('features.py',feature)
    add('common.py',(Path(__file__).parent/'q3_common.txt').read_text())
    dataset=(Path(__file__).parent/'q3_data.txt').read_text()
    add('data.py',dataset)
    cpu='"""Original heat-equal CPU model fitting and prediction."""\nimport json,time,traceback\nfrom pathlib import Path\nimport numpy as np\nimport joblib\nfrom scipy.linalg import eigh\nfrom common import CACHE,key,dump,state\n\n'
    cpu+=block('problem3/continuous/src/cpu.py',['Linear','Fit','Residual','train_one','cpu_job'])
    # Keep the CPU families used by the supplied selected models/ensembles.
    a=cpu.index("        elif alg=='pls':");b=cpu.index("        elif alg=='extra':",a)
    cpu=cpu[:a]+cpu[b:]
    a=cpu.index("        elif alg=='cat':");b=cpu.index("        else:raise ValueError(alg)",a)
    cpu=cpu[:a]+cpu[b:]
    add('cpu_models.py',cpu)
    add('networks.py',whole('problem3/phase3/src/networks.py'))
    neural=whole('problem3/phase3/src/train_nn.py').replace('from .networks import Forecast','from networks import Forecast').replace('from problem3.continuous.src.common import CACHE,dump,key,state','from common import CACHE,dump,key,state')
    add('neural_training.py',neural)
    ensemble=whole('problem3/phase4/src/ensembles.py').replace('from problem3.continuous.src.common import CACHE,key,dump','from common import CACHE,key,dump').replace('from problem3.continuous.src.cpu import cpu_job','from cpu_models import cpu_job')
    add('ensembles.py',ensemble)
    runtime=whole('problem3/phase5/src/runtime.py').replace('from problem3.phase2.src.features import regrid,history_features','from features import regrid,history_features').replace('from problem3.continuous.src.data import spectral_features,causal_process','from features import spectral_features,causal_process').replace('from problem3.phase3.src.networks import Forecast','from networks import Forecast')
    add('predict.py',runtime)
    selection='"""Training-only candidate and global/ensemble decisions."""\nimport numpy as np\n\n'+block('problem3/continuous/src/evaluate.py',['choose'])
    selection+='''
def select_global_or_ensemble(global_inner, ensemble_inner, global_prediction, ensemble_prediction):
    """Same strict comparison as the registered Final rule; ties retain G."""
    g=np.asarray(global_inner,float);e=np.asarray(ensemble_inner,float)
    gp=np.asarray(global_prediction,float);ep=np.asarray(ensemble_prediction,float)
    if g.shape!=(6,) or e.shape!=(6,) or gp.shape!=ep.shape or gp.shape[-1]!=6:
        raise ValueError('expected six output columns in 0/15/30 s CO/CO2 order')
    if not np.isfinite(g).all() or not np.isfinite(e).all():
        raise ValueError('training-only validation scores must be finite')
    use=e<g
    return np.where(use[None,:],ep,gp),use
'''
    add('selection.py',selection)
    add('train_predict.py',(Path(__file__).parent/'q3_cli.txt').read_text())
    candidates={}
    for source in ['problem3/phase2b/configs/candidates.json','problem3/phase3/configs/cpu_candidates.json','problem3/phase3/configs/neural_candidates.json']:
        candidates.update(json.loads((ROOT/source).read_text()))
    selected=['T_a1','L_P','XGB_F','ET_F','Process_MLP','GRU20','FFT_MLP']
    cfg={name:dict(candidates[name]) for name in selected}
    for value in cfg.values():
        if 'kind' in value:value.update(batch=512,lr=.001,max_epochs=80,patience=10,precision='bf16')
    files['problem3/code/candidates.json']=(json.dumps(cfg,indent=2)+'\n').encode()
    files['problem3/code/requirements.txt']=(Path(__file__).parent/'q3_requirements.txt').read_bytes()
    files['problem3/code/SOURCE_INDEX.json']=(json.dumps({'numerical_sources':provenance,'packaging_changes':['portable imports','omitted unused CPU PLS/CatBoost/SVR branches','self-contained NPZ input adapter','local output/cache location','command-line train and predict entry','extracted strict Final comparison']},indent=2)+'\n').encode()
    rows=list(csv.DictReader(io.StringIO((ROOT/'problem3/phase5/results/choices.csv').read_text())))
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(r for r in rows if r['task']=='final')
    files['problem3/tables/Final_strategy_choices.csv']=stream.getvalue().encode('utf-8-sig')
    return files
