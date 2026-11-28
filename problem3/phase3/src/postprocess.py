"""Wait for existing GPU worker, then finish seed checks and stage3 artifacts."""
import time,json
from problem3.continuous.src.common import BASE
P=BASE/'phase3'
def run():
    while not (P/'audit/gpu_run_status.json').exists():time.sleep(5)
    from .verify_seeds import run as seeds
    from .assemble import run as assemble
    from .compile_legacy import run as compile_legacy
    print('GPU family run finished; training-only seed verification',flush=True);seeds();print('Assemble all registered results',flush=True);assemble();print('Compile selected Phase2 inference coefficients',flush=True);compile_legacy();print('Phase3 postprocessing complete',flush=True)
if __name__=='__main__':run()
