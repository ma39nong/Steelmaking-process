"""Verify the extracted submission package and optionally run Appendix A-C code."""
from pathlib import Path, PurePosixPath
import argparse
import csv
import hashlib
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-core', action='store_true', help='Run the three appendix examples with the current Python interpreter')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    with (root/'SOURCE_MANIFEST.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    names = [row['path'] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate path in manifest')
    for row in rows:
        relative = PurePosixPath(row['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe path in manifest')
        path = root/relative
        data = path.read_bytes()
        if len(data) != int(row['bytes']) or hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError(f'Checksum mismatch: {relative}')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and not p.relative_to(root).as_posix().startswith('problem3/output/') and not any(part in ('__pycache__', '.venv', 'venv', '.git') for part in p.relative_to(root).parts) and p.name != 'SOURCE_MANIFEST.csv'}
    if actual != set(names):
        raise ValueError(f'Unexpected or missing files: {sorted(actual ^ set(names))}')
    print(f'PASS: {len(rows)} files match the complete SHA256 inventory.')
    if args.run_core:
        for name in ['q1_solver.py', 'q2_process.py', 'q3_weights.py']:
            subprocess.run([sys.executable, str(root/'paper'/'code'/name)], cwd=root, check=True, timeout=90)
        print('PASS: all three Appendix A-C examples ran from this extracted package.')


if __name__ == '__main__':
    main()
