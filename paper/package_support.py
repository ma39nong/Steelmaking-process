"""Package the three appendix programs and the figures/tables used in the paper."""
from pathlib import Path
import csv
import hashlib
import io
import json
import re
import zipfile

P = Path(__file__).resolve().parent


def csv_bytes(rows):
    stream = io.StringIO()
    csv.writer(stream).writerows(rows)
    return stream.getvalue().encode('utf-8-sig')


def question(label):
    prefix, number = label.split('-')
    if prefix in 'ABC':
        return {'A': 1, 'B': 2, 'C': 3}[prefix]
    if prefix == '5':
        # The current paper has three Q1 tables / four Q1 figures.
        raise ValueError('Use a figure/table-specific boundary for chapter 5')
    return None


def main():
    manuscript = (P/'论文正文.md').read_text()
    files = {}
    codes = re.findall(r'```python\n(.*?)```', manuscript, re.S)
    programs = sorted((P/'code').glob('*.py'))
    assert len(codes) == len(programs) == 3
    for path, code in zip(programs, codes):
        assert path.read_text() == code, f'Appendix code differs: {path}'
        files['paper/code/'+path.name] = path.read_bytes()
    for name in ['README_SUPPORT.md', 'verify_support.py', 'requirements-core.txt']:
        files[name] = (P/'support'/name).read_bytes()

    figure_rows = [['question', 'paper_figure', 'path', 'caption']]
    pattern = r'!\[[^\]]*\]\(([^)]+)\)\s+\*\*(Figure ([A-Z0-9]+-\d+) [^\n]+?)\*\*'
    for match in re.finditer(pattern, manuscript):
        source, caption, label = match.groups()
        q = (1 if int(label[2:]) <= 4 else 2 if int(label[2:]) <= 7 else 3) if label.startswith('5-') else question(label)
        name = f'paper/figures/Figure_{label}.png'
        files[name] = (P/source).read_bytes()
        figure_rows.append([f'Problem {q}' if q else 'Shared', label, name, caption])
        if label == '1-1':
            files['paper/figures/Figure_1-1.pdf'] = (P/source).with_suffix('.pdf').read_bytes()
    assert len(figure_rows)-1 == 24
    files['FIGURE_INDEX.csv'] = csv_bytes(figure_rows)

    table_rows = [['question', 'paper_table', 'path', 'records', 'caption']]
    pattern = r'^\*\*(Table ([A-Z0-9]+-\d+) [^\n]+?)\*\*\s*\n((?:\|[^\n]*\n?)+)'
    for match in re.finditer(pattern, manuscript, re.M):
        caption, label, block = match.groups()
        if label == 'D-1':
            continue  # The archive's own file list is SOURCE_MANIFEST.csv.
        q = (1 if int(label[2:]) <= 3 else 2 if int(label[2:]) <= 6 else 3) if label.startswith('5-') else question(label)
        folder = f'problem{q}/tables' if q else 'paper/tables'
        name = f'{folder}/Table_{label}.csv'
        rows = [[cell.strip().replace('**', '') for cell in line.strip().strip('|').split('|')] for line in block.strip().splitlines()]
        assert len(rows) >= 3 and all(re.fullmatch(r':?-+:?', cell) for cell in rows[1])
        rows = [rows[0]] + rows[2:]
        assert all(len(row) == len(rows[0]) for row in rows), label
        files[name] = csv_bytes(rows)
        table_rows.append([f'Problem {q}' if q else 'Shared', label, name, len(rows)-1, caption])
    assert len(table_rows)-1 == 32
    files['RESULT_INDEX.csv'] = csv_bytes(table_rows)
    from support.q3_sources import submission_files
    files.update(submission_files())

    rows = [['path', 'bytes', 'sha256']]
    for name, data in sorted(files.items()):
        rows.append([name, len(data), hashlib.sha256(data).hexdigest()])
    files['SOURCE_MANIFEST.csv'] = csv_bytes(rows).decode('utf-8-sig').encode('utf-8')
    out = P/'supporting_materials.zip'
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            item = zipfile.ZipInfo(name, date_time=(2026, 11, 30, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o644 << 16
            archive.writestr(item, data)
    info = {
        'archive': out.name, 'files': len(files), 'bytes': out.stat().st_size,
        'paper_figures': len(figure_rows)-1, 'paper_tables': len(table_rows)-1,
        'appendix_programs': len(codes),
        'source_programs': sum(name.endswith('.py') and name!='verify_support.py' for name in files),
        'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
        'scope': 'Appendix core programs, selected original Q3 features/training/prediction/ensemble implementations, paper tables and figures',
        'excluded': ['development tests', 'unused methods', 'historical stage directories',
                     'raw data', 'fonts', 'credentials', 'model checkpoints', 'temporary files'],
        'code_is_identical_to_pdf_appendix': True,
        'full_experiment_reproduction_bundle': False,
    }
    (P/'support_manifest.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
