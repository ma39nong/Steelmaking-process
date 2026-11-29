"""Optional reproducible public-source acquisition, outside the project repository."""
from pathlib import Path
import concurrent.futures,hashlib,json,subprocess
import requests
from bs4 import BeautifulSoup
from .io import ROOT,CACHE,sha256
URLS=[
'https://journals.sagepub.com/doi/abs/10.1177/03019233241273473',
'https://mdpi-res.com/d_attachment/applsci/applsci-16-03059/article_deploy/applsci-16-03059.pdf',
'https://link.springer.com/article/10.1007/s44196-024-00713-3',
'https://www.sciencedirect.com/science/article/pii/S0959152419304913',
'https://dirge1.github.io/shishun_chen.github.io/papers/Chen2026_AEI_TDPCM.pdf',
'https://www.sciencedirect.com/science/article/pii/S0003267025001606',
'https://arxiv.org/pdf/1803.01271',
'https://proceedings.mlr.press/v238/ni24a/ni24a.pdf',
'https://www.sciencedirect.com/science/article/pii/S0009250915002109']

def run():
    base=CACHE/'problem3';base.mkdir(parents=True,exist_ok=True)
    lock=json.loads((ROOT/'problem3/references/evidence.json').read_text())
    def fetch(item):
        i,url=item;id=f'R{i:02d}'
        try:
            r=requests.get(url,timeout=45)
            if r.status_code!=200:return dict(id=id,url=url,status=r.status_code,error='HTTP error; existing readable cache preserved')
            ext='.pdf' if r.content[:4]==b'%PDF' else '.html';p=base/(id+ext);p.write_bytes(r.content)
            if ext=='.pdf':subprocess.run(['pdftotext','-layout',str(p),str(p.with_suffix('.txt'))],check=True)
            else:p.with_suffix('.txt').write_text(BeautifulSoup(r.text,'html.parser').get_text('\n',strip=True))
            return dict(id=id,url=url,status=200,path=str(p),sha256=sha256(p))
        except Exception as e:return dict(id=id,url=url,error=str(e))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:papers=list(pool.map(fetch,enumerate(URLS,1)))
    repos=[]
    for row in lock['repos']:
        p=base/'repos'/row['repo'].split('/')[-1]
        try:
            if not p.exists():
                subprocess.run(['git','clone','--no-checkout',row['github_url']+'.git',str(p)],check=True,capture_output=True)
                subprocess.run(['git','-C',str(p),'checkout','--detach',row['commit']],check=True,capture_output=True)
            got=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
            if got!=row['commit']:raise ValueError('external checkout differs from lock; no automatic reset')
            repos.append(dict(repo=row['repo'],commit=got,path=str(p),licenses=[str(x.relative_to(p)) for x in p.rglob('*') if x.is_file() and x.name.lower().startswith(('license','copying'))]))
        except Exception as e:repos.append(dict(repo=row['repo'],error=str(e)))
    (base/'acquisition_attempt.json').write_text(json.dumps(dict(papers=papers,repos=repos),indent=2)+'\n')
    # Merge only successful fetches into historical acquisition evidence.
    previous=base/'acquisition.json';old=json.loads(previous.read_text()) if previous.exists() else dict(papers=lock['papers'],repos=lock['repos'])
    for i,r in enumerate(papers):
        if r.get('status')==200:old['papers'][i]=r
    if all('commit' in r for r in repos):old['repos']=repos
    previous.write_text(json.dumps(old,indent=2)+'\n')
    print('Source cache refreshed; failures retained in',base/'acquisition_attempt.json')

if __name__=='__main__':run()
