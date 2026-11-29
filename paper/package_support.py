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
                   'problem2/final/results/', 'problem2/final/delay_audit/',
                   'problem2/final/relationships/', 'problem3/final/results/',
                   'problem3/final/tables/', 'problem3/phase8/tables/',
                   'problem3/research/reference_supplement/tables/')
    return (s == 'problem1/results/final/model_selection.json' or
            (s.startswith(result_dirs) and path.suffix in ('.csv', '.json') and '/baseline/' not in s and not any(word in path.name for word in ('font_validation', 'artifact_manifest'))))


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
    # Include only figures actually printed in the current paper.
    for image in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',manuscript):
        image_path=(P/image).resolve()
        paths.append(image_path.relative_to(ROOT))
    paths += [Path('paper/figures.py'),Path('paper/figure_manifest.json')]
    paths += [f.relative_to(ROOT) for f in sorted((P/'figures').glob('*')) if f.suffix in ('.pdf','.svg')]
    files = {p.as_posix(): (ROOT/p).read_bytes() for p in sorted(set(paths))}
    for name in ['README_SUPPORT.md', 'verify_support.py', 'requirements-core.txt']:
        files[name]=(P/'support'/name).read_bytes()
    # Appendix source must match the paper exactly; preserve all original programs.
    codes=re.findall(r'```python\n(.*?)```',manuscript,re.S)
    assert len(codes)==3
    for path,code in zip(sorted((P/'code').glob('*.py')),codes):
        assert path.read_text()==code, 'Appendix code differs: '+str(path)
    figure_rows=[]
    for match in re.finditer(r'!\[[^\]]*\]\(([^)]+)\)\s+\*\*(Figure ([A-Z0-9]+-\d+) [^\n]+?)\*\*',manuscript):
        image,caption,label=match.groups()
        question=('Problem '+{'A':'1','B':'2','C':'3'}[label[0]]) if label[0] in 'ABC' else ('Shared framework' if label=='1-1' else 'Problem '+('1' if int(label.split('-')[1])<=4 else '2' if int(label.split('-')[1])<=7 else '3'))
        figure_rows.append([question,label,(P/image).resolve().relative_to(ROOT).as_posix(),caption])
    assert len(figure_rows)==24, 'Figure index must cover all 24 current paper figures'
    stream=io.StringIO();writer=csv.writer(stream);writer.writerow(['question','paper_figure','path','caption']);writer.writerows(figure_rows)
    files['FIGURE_INDEX.csv']=stream.getvalue().encode('utf-8-sig')
    stream=io.StringIO();writer=csv.writer(stream);writer.writerow(['question','path','records','columns'])
    for name,data in sorted(files.items()):
        if not name.endswith('.csv') or not name.startswith(('problem1/','problem2/','problem3/')):continue
        rows=list(csv.reader(io.StringIO(data.decode('utf-8-sig'))))
        writer.writerow(['Problem '+name[7],name,max(0,len(rows)-1),' | '.join(rows[0]) if rows else ''])
    files['RESULT_INDEX.csv']=stream.getvalue().encode('utf-8-sig')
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
          'paper_figures':len(figure_rows),'appendix_programs':len(codes),
          'source_programs':sum(name.endswith('.py') for name in files),
          'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
          'excluded':['original data','fonts','credentials','model checkpoints','temporary files'],
          'code_is_identical_to_pdf_appendix':True}
    (P/'support_manifest.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(info,ensure_ascii=False))

if __name__ == '__main__':
    main()
