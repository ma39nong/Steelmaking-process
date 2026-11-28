import json,concurrent.futures,time
from problem3.continuous.src.common import BASE,dump
from problem3.continuous.src.data import Data
from problem3.continuous.src.cpu import all_train_sets,init_worker,worker_task
P=BASE/'phase3'
def run():
    data=Data();cfg=json.loads((P/'configs/cpu_candidates.json').read_text());jobs=[(tr,c) for tr in all_train_sets(data.heats) for c in cfg.values()];paths=[];start=time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init_worker) as pool:
        for n,p in enumerate(pool.map(worker_task,jobs,chunksize=1),1):
            paths.append(p)
            if n%32==0:print('Phase3 CPU',n,'/',len(jobs),flush=True)
    dump(P/'audit/cpu_completion.json',dict(complete=True,jobs=len(jobs),seconds=time.perf_counter()-start,paths=paths))
if __name__=='__main__':run()
