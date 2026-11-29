"""Reproduce the diagnostic package; deliberately has no predictor fitting stage."""
import json,subprocess,sys
from .common import *

def run():
    for r in json.loads((P/'audit/frozen_base.json').read_text())['files']:
        if sha256(ROOT/r['path'])!=r['sha256']:raise AssertionError('Frozen changed '+r['path'])
    if sha256(P/'configs/protocol.json')!=json.loads((P/'audit/registration.json').read_text())['protocol_sha256']:raise AssertionError('registered protocol changed')
    for name in ['migration','spectral','relations','flow','domain','validate','figures','reports']:
        subprocess.run([sys.executable,'-m','problem3.phase6.src.'+name],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-m','pytest','problem3/phase6/tests','-q'],cwd=ROOT,check=True)
    print('Phase6 diagnosis complete; zero new predictive fits, no frozen files changed.')
if __name__=='__main__':run()
