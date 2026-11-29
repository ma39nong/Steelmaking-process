"""Create a separate, deterministic code/results archive without raw data/fonts."""
from pathlib import Path
import csv
import hashlib
import io
import json
import subprocess
import zipfile

P = Path(__file__).resolve().parent
ROOT = P.parent


def selected(path):
    s = path.as_posix()
    if not s.startswith(('problem1/', 'problem2/', 'problem3/')):
        return False
    if '/archive/' in s or '/cache/' in s:
        return False
    if path.suffix == '.png' and (s.startswith('problem1/final/figures/publication_v4/appendix/') or (s.startswith('problem3/phase8/figures/A')) or s in ('problem3/research/reference_supplement/figures/vip_wavelength_contribution.png', 'problem3/research/reference_supplement/figures/historical_increment.png')):
        return True
    if s == 'problem1/final/supplement_v1/reports/physical_sources.md':
        return True
    if path.suffix == '.py':
        return True
    if path.name.startswith('requirements') and path.suffix == '.txt':
        return True
    if path.suffix == '.json' and any(x in path.parts for x in ('config', 'configs')):
        return True
    # Frozen tables and interfaces needed to inspect results, not all historical logs.
    result_dirs = ('problem1/final/results/', 'problem1/final/tables_v3/',
                   'problem2/final/relationships/', 'problem3/final/results/',
                   'problem3/final/tables/', 'problem3/phase8/tables/',
                   'problem3/research/reference_supplement/tables/')
    return s.startswith(result_dirs) and path.suffix in ('.csv', '.json')


def main():
    paths = [Path(s) for s in subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines() if selected(Path(s))]
    paths += [f.relative_to(ROOT) for f in sorted((P/'code').glob('*.py'))]
    # Every explicitly referenced support path must be included, even outside the default set.
    import re
    manuscript = (P/'论文正文.md').read_text()
    for s in re.findall(r'`((?:problem[123]/)[^`]+\.(?:csv|json|py))`', manuscript):
        f = ROOT/s
        if f.is_file():
            paths.append(Path(s))
    # Include every figure actually printed in the paper, including the six appendix figures.
    for image in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',manuscript):
        image_path=(P/image).resolve()
        paths.append(image_path.relative_to(ROOT))
    paths += [Path('paper/figures.py'),Path('paper/figure_manifest.json')]
    paths += [f.relative_to(ROOT) for f in sorted((P/'figures').glob('*')) if f.suffix in ('.pdf','.svg')]
    files = {p.as_posix(): (ROOT/p).read_bytes() for p in sorted(set(paths))}
    files['README_SUPPORT.md'] = '''# Supporting materials for APMCM Problem B

This archive is separate from the paper PDF appendix. It contains the original
programs, fixed configurations and selected frozen result tables for Q1-Q3.
No original XLSB data, fonts, personal identity, commitment form or model weights
are included. The exact per-file list is SOURCE_MANIFEST.csv.

## Core programs printed in the PDF

From the extracted archive root, in the original numerical Python environment:

    python paper/code/q1_solver.py
    python paper/code/q2_process.py
    python paper/code/q3_weights.py

The code is identical to the code printed in Appendices A-C. These synthetic
checks run without original data and verify the core calculations only.
They do not reproduce the full ten-heat experiment or the full Final policy.

## Full original programs and inputs

All original Python programs and configuration files of the three questions are
included with their original relative paths, including older modules imported by
the final solver. Q1 uses problem1/requirements.txt; Q3 uses the recorded original
environment in problem3/continuous/requirements-lock.txt. Q2 requires NumPy,
pandas, SciPy and pyxlsb. Install real Times New Roman and Poppler locally only
when regenerating figures. GPU experiments additionally require compatible CUDA.

Obtain the original ten XLSB files separately and place them in Data/. Q1's
frozen pipeline builds problem1/final/data/*_interface.npz. It uses the source
modules in problem1/final/src/ and problem1/v3/src/; its detection, solver and
interpolation locks are included. Q2's core processing entry is:

    python -m problem2.src.q2_pipeline_v2 --data-dir Data --output-dir problem2/final/data --summary-dir problem2/final/results

Q3's complete feature/training/selection stages are problem3/phase2/src/run.py,
problem3/phase3/src/run_cpu.py and run_gpu.py, problem3/phase4/src/run.py, and
problem3/phase5/src/. These stages require the frozen Q1/Q2 interfaces and cached
fits, whose identity is enforced by the original programs. Their cache manifests
and original Git commit references may require an independent reproduction
checkout; the archive is source material, not a bundle of local training caches.
Do not substitute synthetic inputs or result tables for missing observed data.

The source files retain their original module names so the final dependency
chain can be inspected. Historical presentation generators are research records;
re-running them is not the workflow for editing the unified current paper.
'''.encode()
    stream = io.StringIO(); writer = csv.writer(stream)
    writer.writerow(['path', 'bytes', 'sha256'])
    for name, data in sorted(files.items()):
        writer.writerow([name,len(data),hashlib.sha256(data).hexdigest()])
    files['SOURCE_MANIFEST.csv'] = stream.getvalue().encode()
    out=P/'supporting_materials.zip'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,11,29,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o644<<16;archive.writestr(info,data)
    info={'archive':out.name,'files':len(files),'bytes':out.stat().st_size,
          'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
          'excluded':['original data','fonts','credentials','model checkpoints','temporary files'],
          'code_is_identical_to_pdf_appendix':True}
    (P/'support_manifest.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(info,ensure_ascii=False))

if __name__ == '__main__':
    main()
