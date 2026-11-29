"""Materialize immutable Git snapshots outside the worktree; never switch branches."""
import subprocess,tarfile,io
from .io import ROOT,CACHE,CONFIG

def run():
    for name,key in [('q1','q1_commit'),('q2','q2_commit')]:
        commit=subprocess.check_output(['git','rev-parse',CONFIG[key]+'^{commit}'],cwd=ROOT,text=True).strip()
        dest=CACHE/'frozen'/name;marker=dest/'.source_commit'
        if marker.exists() and marker.read_text().strip()==commit:continue
        dest.mkdir(parents=True,exist_ok=True)
        payload=subprocess.check_output(['git','archive',commit],cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(payload)) as tar:tar.extractall(dest,filter='data')
        marker.write_text(commit+'\n')

if __name__=='__main__':run()
