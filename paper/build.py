"""Build the APMCM template manuscript, or import its Overleaf-compiled PDF.

The canonical source is 论文正文.md. Requires pypandoc_binary, Pillow and
XeLaTeX/latexmk or Tectonic for local builds. Fonts are never distributed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
import pymupdf as fitz

P=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--template',type=Path,help='User-supplied APMCM template ZIP')
    parser.add_argument('--compiled-pdf',type=Path,help='Import the PDF compiled from main.tex in Overleaf')
    args=parser.parse_args()
    if args.template:
        subprocess.run([sys.executable,str(P/'overleaf_bundle.py'),'--template',str(args.template)],check=True)
    if args.compiled_pdf:
        output=args.compiled_pdf
        compiler='Overleaf XeLaTeX'
    else:
        archive=P/'APMCM_B_Chinese.zip'
        if not archive.exists():parser.error('Export first with --template <APMCM ZIP>')
        with tempfile.TemporaryDirectory(prefix='apmcm-tex-') as temp:
            with zipfile.ZipFile(archive) as z:z.extractall(temp)
            if shutil.which('latexmk'):
                command=['latexmk','-xelatex','-interaction=nonstopmode','-halt-on-error','main.tex']
            elif shutil.which('tectonic'):
                command=['tectonic','-X','compile','main.tex','--keep-logs']
            else:parser.error('No TeX compiler. Compile main.tex with XeLaTeX in Overleaf and use --compiled-pdf <download>')
            subprocess.run(command,cwd=temp,check=True)
            log=(Path(temp)/'main.log').read_text(errors='replace')
            if r'Overfull \vbox' in log:raise ValueError('A TeX page is vertically overfull')
            if 'Missing character:' in log:raise ValueError('TeX reported a missing glyph; inspect the compiler log')
            accept_pdf(Path(temp)/'main.pdf', 'Local XeLaTeX-compatible engine')
        return
    accept_pdf(output,compiler)


def accept_pdf(output,compiler):
    pdf=fitz.open(output)
    text='\n'.join(p.get_text() for p in pdf)
    for required in ['Team Number:', 'Problem Chosen:', 'APMCM summary sheet','6.5995','2.3240']:
        if required not in text:raise ValueError(f'Not the compiled APMCM manuscript: missing {required}')
    if 'TimesNewRoman' not in ' '.join(f[3] for p in pdf for f in p.get_fonts()):
        raise ValueError('Genuine Times New Roman missing')
    data=output.read_bytes()
    (P/'论文.pdf').write_bytes(data)
    manifest=json.loads((P/'overleaf_manifest.json').read_text())
    manifest.update(compilation='success',compiled_with=compiler,pdf_pages=len(pdf),pdf_sha256=hashlib.sha256(data).hexdigest(),source_sha256=hashlib.sha256((P/'main.tex').read_bytes()).hexdigest())
    (P/'overleaf_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(f'APMCM template PDF: {len(pdf)} pages')

if __name__=='__main__':main()
