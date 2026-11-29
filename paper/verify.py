"""Audit consolidation, frozen numbers, code/archive identity and PDF layout."""
from pathlib import Path
from collections import Counter
import ast
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import zipfile
import pymupdf as fitz
from PIL import Image, ImageDraw

P=Path(__file__).resolve().parent
ROOT=P.parent


def decimals(text):
    # Remove editorial numbering, captions and links before comparing scientific quantities.
    text=re.sub(r'^#+.*$|^\*?\*?(?:图|表|Figure|Table).*$', '', text, flags=re.M)
    text=re.sub(r'\[[^\]]*\]\([^)]*\)', '', text)
    text=re.sub(r'(?:第|Section )\d\.\d|(?<=—)\d\.\d|\d\.\d(?=节)', '', text)
    return Counter(re.findall(r'(?<![\dA-Za-z])\d+\.\d+(?:[eE][+-]?\d+)?', text))


def table_numbers(text):
    tables=re.findall(r'(?:^\|.*\n)+', text, re.M)
    result=[]
    for table in tables:
        rows=table.splitlines()[2:]
        result.append([re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',row) for row in rows])
    return result


def main():
    text=(P/'论文正文.md').read_text()
    report={'frozen_sources':[], 'main_results':[], 'appendix_code':[]}
    sources=json.loads((P/'sources.json').read_text())['frozen_sources']
    for question,source in enumerate(sources,1):
        chapter=source['chapter']
        f=ROOT/source['path']
        frozen=subprocess.check_output(['git','show',source['commit']+':'+source['path']],cwd=ROOT)
        assert frozen==f.read_bytes(), f'Frozen source changed: {f}'
        report['frozen_sources'].append({'path':source['path'],'sha256':hashlib.sha256(frozen).hexdigest()})
        original=f.read_text().split('## 附录A')[0]
        merged=text.split(f'# {chapter} 问题',1)[1].split(f'# {chapter+1} ',1)[0]
        assert decimals(original)==decimals(merged), f'Scientific decimals changed in Q{question}'
        assert table_numbers(original)==table_numbers(merged), f'Numeric table changed in Q{question}'
        original_math=re.findall(r'\$\$(.*?)\$\$|\\\[(.*?)\\\]',original,re.S)
        merged_math=re.findall(r'\$\$(.*?)\$\$',merged,re.S)
        assert len(original_math)==len(merged_math), f'Display equation missing in Q{question}'
        # Formula contents must agree, except displayed equation numbering.
        def normalize_math(m):
            return re.sub(r'\s+','',re.sub(r'\\tag\{[^}]*\}','',m))
        for a,b in zip(original_math,merged_math):
            assert normalize_math(''.join(a))==normalize_math(b), f'Formula changed in Q{question}'
        def inline_math(value):
            value=value.replace('\\(','$').replace('\\)','$').replace('\\[','$$').replace('\\]','$$')
            value=re.sub(r'\$\$.*?\$\$','',value,flags=re.S)
            return [re.sub(r'\s+','',m) for m in re.findall(r'(?<!\$)\$(?!\$)(.*?)\$',value,re.S)]
        assert inline_math(original)==inline_math(merged), f'Inline formula changed in Q{question}'
        report['main_results'].append({'question':question,'decimal_values':sum(decimals(original).values()),'tables':len(table_numbers(original)),'display_equations':len(original_math),'unchanged':True})
    report['equation_numbering']={}
    for chapter in [entry['chapter'] for entry in sources]:
        section=text.split(f'# {chapter} 问题',1)[1].split(f'# {chapter+1} ',1)[0]
        blocks=re.findall(r'\$\$(.*?)\$\$',section,re.S)
        labels=[re.findall(r'\\tag\{([^}]+)\}',block) for block in blocks]
        assert labels==[[f'{chapter}-{i}'] for i in range(1,len(blocks)+1)], f'Missing, duplicate or nonsequential equation number in Chapter {chapter}'
        report['equation_numbering'][str(chapter)]=len(blocks)
    for block in re.findall(r'\$\$(.*?)\$\$',text,re.S):
        assert len(re.findall(r'\\tag\{[^}]+\}',block))==1, 'Display equation must have exactly one number'
    image_paths=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',text)
    assert len(image_paths)==18
    assert all((P/x).is_file() for x in image_paths)
    link_text=re.sub(r'\$\$.*?\$\$|(?<!\$)\$(?!\$).*?(?<!\$)\$(?!\$)','',text,flags=re.S)
    for path in re.findall(r'(?<!!)\[[^\]]*\]\((?!https?://)([^)]+)\)',link_text):
        assert (P/path).exists(), f'Broken manuscript link: {path}'
    body=text.split('# 参考文献')[0]
    body=re.sub(r'\$\$.*?\$\$|(?<!\$)\$(?!\$).*?(?<!\$)\$(?!\$)','',body,flags=re.S)
    first=[]
    for chunk in re.findall(r'\[([\d–—,-]+)\]',body):
        ids=[]
        if re.fullmatch(r'\d+[–—-]\d+',chunk):
            lo,hi=map(int,re.split('[–—-]',chunk));ids=list(range(lo,hi+1))
        elif chunk.isdigit():
            ids=[int(chunk)]
        for n in ids:
            if n not in first:first.append(n)
    assert first==list(range(1,15)),f'Citation order: {first}'
    bibliography=text.split('# 参考文献')[1].split('# 附录A')[0]
    assert list(map(int,re.findall(r'^\[(\d+)\]',bibliography,re.M)))==list(range(1,15))
    assert text.index('# 参考文献')<text.index('# 附录A')<text.index('# 附录B')<text.index('# 附录C')<text.index('# 附录D')
    assert not any(re.search('[\u4e00-\u9fff]',line) for line in text.splitlines() if line.startswith('|'))
    codes=re.findall(r'```python\n(.*?)```',text,re.S)
    assert len(codes)==3
    for file,code in zip(sorted((P/'code').glob('*.py')),codes):
        assert file.read_text()==code, f'Appendix code mismatch: {file}'
        ast.parse(code)
        report['appendix_code'].append({'path':file.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
    with zipfile.ZipFile(P/'supporting_materials.zip') as archive:
        assert not archive.testzip()
        records=list(csv.DictReader(io.StringIO(archive.read('SOURCE_MANIFEST.csv').decode())))
        for row in records:
            data=archive.read(row['path'])
            assert len(data)==int(row['bytes']) and hashlib.sha256(data).hexdigest()==row['sha256']
        assert not any(Path(f).suffix.lower() in ('.xlsb','.ttf','.otf','.npz','.pt','.pkl') for f in archive.namelist())
        for file in sorted((P/'code').glob('*.py')):
            assert archive.read(file.relative_to(ROOT).as_posix())==file.read_bytes()
        # Run from the extracted package to detect missing local module/config dependencies.
        interpreter=Path.home()/'.cache/apmcm-b/venv-q3/bin/python'
        if not interpreter.exists():interpreter=Path(sys.executable)
        with tempfile.TemporaryDirectory(prefix='apmcm-support-') as temp:
            archive.extractall(temp)
            for file in sorted((P/'code').glob('*.py')):
                result=subprocess.run([str(interpreter),str(Path(temp)/'paper/code'/file.name)],cwd=temp,text=True,capture_output=True,check=True,timeout=60)
                report['appendix_code'][len(report.get('code_checks',[]))]['executed_from_archive']=True
                report.setdefault('code_checks',[]).append(result.stdout.strip())
    report['support_archive']=json.loads((P/'support_manifest.json').read_text())
    pdf=fitz.open(P/'论文.pdf')
    alltext='\n'.join(page.get_text() for page in pdf)
    reference_index=next(i for i,page in enumerate(pdf) if '参考文献\n[1]' in page.get_text())
    printed_reference_page=re.search(r'Page (\d+) of',pdf[reference_index].get_text())[1]
    contents='\n'.join(p.get_text() for p in list(pdf)[1:3])
    assert re.search(r'参考文献[^\n]*[\s.]*'+printed_reference_page+r'\b',contents), 'Incorrect contents reference page'
    compact=re.sub(r'\s+','',alltext)
    for label in re.findall(r'\\tag\{([^}]+)\}',text):
        assert '('+label+')' in compact, f'Compiled equation number missing: {label}'
    tex=(P/'main.tex').read_text()
    assert r'\documentclass{apmcmthesis}' in tex and 'includepdf' not in tex
    assert tex.count(r'\begin{figure}')==18
    assert re.findall(r'\\tag\{([^}]+)\}',tex)==re.findall(r'\\tag\{([^}]+)\}',text)
    assert 'Team Number:' in pdf[0].get_text() and 'APMCM summary sheet' in pdf[0].get_text()
    assert '\ufffd' not in alltext
    for needle in ['1,043','63.76%','6.5995','2.3240','Table 5-5','Table 6-6','Table 7-1','参考文献','附录D']:
        assert needle in alltext, f'PDF content missing: {needle}'
    # A text-span audit confirms ordinary English/numbers use actual TNR, including math tokens.
    fonts=Counter();overflow=[]
    for i,page in enumerate(pdf):
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    if any(c.isascii() and c.isalnum() for c in span['text']):
                        fonts[span['font']]+=len(span['text'])
                    x0,y0,x1,y1=span['bbox']
                    if x0<35 or x1>page.rect.width-35 or y0<5 or y1>page.rect.height-5:
                        overflow.append({'page':i+1,'text':span['text'][:70]})
    symbol_fonts={'CMSY10','CMSY7','MSBM10','CMEX10'}
    assert all('TimesNewRoman' in f or f in symbol_fonts for f in fonts),f'Unexpected ordinary-text font: {fonts}'
    for page in pdf:
        for font in page.get_fonts():
            assert pdf.extract_font(font[0])[3], f'Unembedded font: {font[3]}'
    assert not overflow,f'Page overflow: {overflow}'
    report['framework_status']='Reserved figure; Our Work to be aligned after final body review'
    report['notation_status']='Chapter 4 reserved until symbols are unified after body review'
    report['pdf']={'pages':len(pdf),'figures':len(image_paths),'references':14,'ascii_span_fonts':dict(fonts),'special_math_fonts':sorted(symbol_fonts),'typesetting':'User-provided APMCM template / XeLaTeX','overflow':overflow}
    # One current preview: six selected full-width pages from the final PDF.
    picks=[next(i for i,p in enumerate(pdf) if 'V. 问题一' in p.get_text())]
    for needle in ['Figure 5-7.','Figure 6-1.','Figure 7-3.','参考文献\n[1]','Table C-1.']:
        picks.append(next(i for i,p in enumerate(pdf) if needle in p.get_text()))
    preview=Image.new('RGB',(1200,870*3),'#e3e3e3')
    for j,i in enumerate(picks):
        pix=pdf[i].get_pixmap(matrix=fitz.Matrix(1,1));im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples);im.thumbnail((580,830))
        x=(j%2)*600+10;y=(j//2)*870+25;preview.paste(im,(x,y));ImageDraw.Draw(preview).text((x,y-18),f'Page {i+1}',fill='#222')
    preview.save(P/'版式预览.png')
    report['preview_pages']=[i+1 for i in picks]
    (P/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'passed':True,'pages':len(pdf),'main_questions':report['main_results'],'archive_files':report['support_archive']['files']},ensure_ascii=False))

if __name__=='__main__':
    main()
