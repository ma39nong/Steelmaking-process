"""Sample device-level utilization; includes display load, no other process control."""
import time,json,subprocess,psutil
from problem3.continuous.src.common import CACHE
p=CACHE/'resource_timeline.jsonl';stop=CACHE/'stop_monitor';stop.unlink(missing_ok=True)
while not stop.exists():
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True).strip();m=psutil.virtual_memory();row=dict(unix=time.time(),gpu=gpu,system_used_bytes=m.used,system_available_bytes=m.available,cpu_percent=psutil.cpu_percent())
        with p.open('a') as f:f.write(json.dumps(row)+'\n')
    except Exception:pass
    time.sleep(5)
