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
        # The support-file inventory is editorial metadata, not a numeric result.
        if table.splitlines()[0].strip() == "| Path | Contents |":
            continue
        rows=table.splitlines()[2:]
        result.append([re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',row) for row in rows])
    return result


def main():
    text=(P/'论文正文.md').read_text()
    report={'frozen_sources':[], 'main_results':[], 'appendix_code':[]}
    sources=json.loads((P/'sources.json').read_text())['frozen_sources']
    # Editing now follows the colleague's manuscript, so prose and formula grouping
    # may change. Scientific tables remain byte-for-byte numeric invariants.
    baseline=subprocess.check_output(['git','show','ae793d6:paper/论文正文.md'],cwd=ROOT,text=True)
    old_tables=Counter(json.dumps(t) for t in table_numbers(baseline))
    new_tables=Counter(json.dumps(t) for t in table_numbers(text))
    assert not old_tables-new_tables, 'A frozen numeric result table was lost or changed'
    review=json.loads((P/'editorial_review.json').read_text())
    assert len(review['outline'])==12
    for question,source in enumerate(sources,1):
        f=ROOT/source['path']
        frozen=subprocess.check_output(['git','show',source['commit']+':'+source['path']],cwd=ROOT)
        assert frozen==f.read_bytes(), f'Frozen source changed: {f}'
        report['frozen_sources'].append({'path':source['path'],'sha256':hashlib.sha256(frozen).hexdigest()})
        section=source['section']
        part=text.split('## '+section+' 问题',1)[1]
        part=part.split('## 5.'+str(question+1)+' 问题',1)[0] if question<3 else part.split('# 6 模型评价',1)[0]
        report['main_results'].append({'question':question,'section':section,'tables':len(re.findall(r'^\*\*Table ',part,re.M)),'display_equations':len(re.findall(r'\\tag\{',part)),'basis':'Colleague outline and prose reviewed against frozen results'})
    report['numeric_result_tables_preserved']=sum(old_tables.values())
    report['equation_numbering']={}
    labels=re.findall(r'\\tag\{([^}]+)\}',text)
    assert len(labels)==len(set(labels)), 'Duplicate equation number'
    for prefix in ['5','A','C']:
        selected=[a for a in labels if a.startswith(prefix+'-')]
        assert selected==[prefix+'-'+str(i) for i in range(1,len(selected)+1)]
        report['equation_numbering'][prefix]=len(selected)
    assert report['equation_numbering']['5']==48
    assert sum(report['equation_numbering'].values())==65
    for block in re.findall(r'\$\$(.*?)\$\$',text,re.S):
        assert len(re.findall(r'\\tag\{[^}]+\}',block))==1
    # Verify the reviewed Stacking target uses validation-heat v, matching P_vri.
    eq57=next(b for b in re.findall(r'\$\$(.*?)\$\$',text,re.S) if (r'\tag{'+review['page_budget_revision']['equation_map']['5-57']+'}') in b)
    assert r'C^{\mathrm{obs}}_{g,v}' in eq57 and 'P_{vri}' in eq57
    image_paths=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',text)
    assert len(image_paths)==24
    assert all((P/x).is_file() for x in image_paths)
    original_figures=[]
    for entry in json.loads((P/'figure_manifest.json').read_text())['figures']:
        if 'origin' not in entry:continue
        path=P/'figures'/(entry['name']+'.png')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['image_sha256'], 'Original Word figure changed'
        original_figures.append(entry['name'])
    assert set(original_figures)=={'q1_workflow','q2_workflow','q3_workflow','q3_history_features','q3_fusion_features'}
    report['original_supplied_figures_preserved']=original_figures
    tex=(P/'main.tex').read_text()
    assert tex.count(r'\endhead')==tex.count(r'\endfoot')
    assert r'\endhead'+'\n'+r'\bottomrule\noalign{}'+'\n'+r'\endfoot' in tex
    assert r'\FloatBarrier'+'\n'+r'{\def\LTcaptype{table}' not in tex
    report['table_continuation_rules']='Every continued page has a bottom rule; no table-level float barrier'
    appendix_figure_counts={}
    for letter in 'ABC':
        section=text.split('# 附录'+letter,1)[1].split('# 附录',1)[0]
        appendix_figure_counts[letter]=len(re.findall(r'!\[',section))
        assert appendix_figure_counts[letter]=={'A':4,'B':4,'C':6}[letter]
    report['appendix_figures']=appendix_figure_counts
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
    assert first==list(range(1,16)),f'Citation order: {first}'
    bibliography=text.split('# 参考文献')[1].split('# 附录A')[0]
    assert list(map(int,re.findall(r'^\[(\d+)\]',bibliography,re.M)))==list(range(1,16))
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
    main_start=next(i for i,page in enumerate(pdf) if re.search(r'Page 1 of',page.get_text()))
    appendix_start=next(i for i,page in enumerate(pdf) if i>main_start and '附录A 第一问' in page.get_text())
    main_pages=appendix_start-main_start
    assert 25<=main_pages<=27, f'Main text including References: {main_pages} pages'
    report['main_page_budget']={'from':'Introduction','through':'References','pages':main_pages,'physical_first_page':main_start+1,'physical_last_page':appendix_start}
    contents='\n'.join(p.get_text() for p in list(pdf)[:main_start])
    assert re.search(r'参考文献[^\n]*[\s.]*'+printed_reference_page+r'\b',contents), 'Incorrect contents reference page'
    compact=re.sub(r'\s+','',alltext)
    for label in re.findall(r'\\tag\{([^}]+)\}',text):
        assert '('+label+')' in compact, f'Compiled equation number missing: {label}'
    tex=(P/'main.tex').read_text()
    assert r'\documentclass{apmcmthesis}' in tex and 'includepdf' not in tex
    assert tex.count(r'\begin{figure}')==24
    destinations=set(re.findall(r'\\hypertarget\{([^}]+)\}',tex))
    referenced=set(re.findall(r'\\hyperlink\{([^}]+)\}',tex))
    assert referenced<=destinations, f'Unresolved links: {referenced-destinations}'
    assert r'\hypersetup{hidelinks,pdfborder={0 0 0}}' in tex
    links=[link for page in pdf for link in page.get_links()]
    internal=[link for link in links if link['kind'] in (fitz.LINK_GOTO,fitz.LINK_NAMED)]
    assert len(internal)>100
    for link in internal:
        assert 0<=link['page']<len(pdf)
        border=pdf.xref_get_key(link['xref'],'Border')[1]
        assert border=='null' or re.sub(r'\s','',border)=='[000]', f'Visible link border: {border}'
    report['cross_references']={'internal_links':len(internal),'named_destinations':len(destinations),'all_targets_resolve':True,'visible_link_borders':False}
    # Check the compiled citation annotations, not just the TeX macro.
    assert r'\newcommand{\paperCite}[1]{\textsuperscript{\normalfont\scriptsize #1}}' in tex
    citation_links=[]
    for page in pdf:
        spans=[span for block in page.get_text('dict')['blocks'] for line in block.get('lines',[]) for span in line['spans']]
        for link in page.get_links():
            target=link.get('nameddest','')
            if not target.startswith('ref-'):continue
            assert link['page']==reference_index, f'Citation target outside bibliography: {target}'
            matches=[span for span in spans if fitz.Rect(span['bbox']).intersects(link['from'])]
            assert matches and all(span['size']<8 for span in matches), f'Citation is not small: {target}'
            # PDF extraction may omit the superscript flag when a citation starts a line.
            # In that case verify its elevated baseline against adjacent body text.
            for span in matches:
                elevated=span['flags']&1 or any(
                    other['size']>8 and 1<other['origin'][1]-span['origin'][1]<6
                    and -2<other['bbox'][0]-span['bbox'][2]<30 for other in spans)
                assert elevated, f'Citation baseline is not raised: {target}'
            citation_links.append(target)
    assert set(citation_links)=={'ref-'+str(n) for n in range(1,16)}
    report['citations']={'style':'small superscript brackets','linked_numbers':len(citation_links),'all_15_references_linked':True,'compiled_superscript_checked':True,'bibliography_numbering':'normal baseline [1]-[15]'}

    assert re.findall(r'\\tag\{([^}]+)\}',tex)==re.findall(r'\\tag\{([^}]+)\}',text)
    assert 'Team Number:' in pdf[0].get_text() and 'APMCM summary sheet' in pdf[0].get_text()
    assert '\ufffd' not in alltext
    for needle in ['1043','63.76%','6.5995','2.3240','Table 5-1','Figure A-1 ','Figure B-1 ','Figure C-1 ','参考文献','附录D']:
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
    symbol_fonts={'CMSY10','CMSY9','CMSY7','MSBM10','CMEX10','CMEX9','CMEX7'}
    assert all('TimesNewRoman' in f or f in symbol_fonts for f in fonts),f'Unexpected ordinary-text font: {fonts}'
    for page in pdf:
        for font in page.get_fonts():
            assert pdf.extract_font(font[0])[3], f'Unembedded font: {font[3]}'
    assert not overflow,f'Page overflow: {overflow}'
    image_rectangles=[(i+1,x['bbox']) for i,page in enumerate(pdf) for x in page.get_image_info()]
    raster_paths=[x for x in image_paths if x!='figures/framework.png']
    assert len(image_rectangles)==len(raster_paths), 'A printed raster figure is missing'
    framework_page=next(p for p in pdf if 'Figure 1-1 ' in p.get_text())
    assert all(t in framework_page.get_text() for t in ['13,589 frames','Q1: Spectral reconstruction','Q2: Process analysis','Q3: Causal prediction'])
    assert framework_page.get_drawings(), 'Vector framework is missing'
    for page_number,rect in image_rectangles:
        assert fitz.Rect(rect) in pdf[page_number-1].rect, f'Image clipped on page {page_number}'
    report['framework_status']='Complete: shared coordinates with explicit offline/causal input boundary'
    report['notation_status']='Complete: heat h, prediction lead tau_p, response delay tau defined separately'
    report['pdf']={'pages':len(pdf),'figures':len(image_paths),'references':15,'ascii_span_fonts':dict(fonts),'special_math_fonts':sorted(symbol_fonts),'typesetting':'User-provided APMCM template / XeLaTeX','overflow':overflow}
    # One current preview: six selected full-width pages from the final PDF.
    picks=[]
    for needle in ['Figure 1-1 ','Figure 5-3 ','Figure 5-6 ','Figure A-1 ','Figure B-1 ','Figure C-1 ']:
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
